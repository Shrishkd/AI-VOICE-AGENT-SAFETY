"""Cross-call invariants (state that spans calls, keyed by customer).

Per-call monitors parallelise perfectly; invariants like "at most 3 outbound attempts
per customer per rolling 24h" do not. They run as a *keyed reduce* over lightweight
call headers sorted by time, which is the batch equivalent of a keyed streaming
operator (e.g. Flink keyed state partitioned by customer_id). Sharding by customer
key means no cross-shard coordination is ever needed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from ..events import Firing
from ..models import Verdict, Violation
from ..policy.compiler import CompiledPack, CompiledPolicy
from ..policy.schema import CrossCallRule
from ..redact import redact
from .session import decide_status, violation_sort_key

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class CallHeader:
    call_id: str
    customer_key: str
    started_at: datetime | None
    direction: str


def header_order(h: CallHeader) -> tuple:
    return (h.started_at or _EPOCH, h.call_id)


class ContactFrequency:
    """Sliding-window attempt counter per customer: O(1) amortised per call."""

    def __init__(self, rule: CrossCallRule):
        self.max_attempts = rule.max_attempts
        self.window = timedelta(hours=rule.window_hours)
        self.directions = frozenset(rule.directions)
        self._hist: dict[str, deque[datetime]] = {}

    def observe(self, h: CallHeader) -> Firing | None:
        if h.direction not in self.directions or h.started_at is None:
            return None
        dq = self._hist.setdefault(h.customer_key, deque())
        while dq and h.started_at - dq[0] >= self.window:
            dq.popleft()
        dq.append(h.started_at)
        if len(dq) > self.max_attempts:
            hours = self.window.total_seconds() / 3600
            return Firing(0, f"attempt #{len(dq)} to customer within {hours:g}h",
                          f"{len(dq)} outbound attempts in rolling {hours:g}h "
                          f"(max {self.max_attempts})")
        return None


class CrossCallEngine:
    def __init__(self, pack: CompiledPack):
        self.checkers: list[tuple[CompiledPolicy, ContactFrequency]] = [
            (p, ContactFrequency(r)) for p, r in pack.cross_call_policies
            if r.check == "contact_frequency"
        ]

    def observe(self, h: CallHeader) -> list[Violation]:
        out = []
        for policy, chk in self.checkers:
            f = chk.observe(h)
            if f is not None:
                out.append(Violation(
                    policy_id=policy.id, title=policy.title, category=policy.category,
                    severity=policy.severity, turn_idx=f.turn_idx, evidence=redact(f.evidence),
                    message=f.message, detector="cross_call:contact_frequency",
                ))
        return out


def apply_cross_call(pack: CompiledPack, verdicts: list[Verdict]) -> int:
    """Reduce phase for batch audits. Mutates verdicts in place; returns #violations added."""
    engine = CrossCallEngine(pack)
    if not engine.checkers:
        return 0
    headers = sorted(
        ((CallHeader(v.call_id, v.customer_key, v.started_at, v.direction), v) for v in verdicts),
        key=lambda hv: header_order(hv[0]),
    )
    added = 0
    for h, v in headers:
        extra = engine.observe(h)
        if extra:
            merge_violations(pack, v, extra)
            added += len(extra)
    return added


def merge_violations(pack: CompiledPack, v: Verdict, extra: list[Violation]) -> None:
    v.violations = sorted([*v.violations, *extra], key=violation_sort_key)
    v.status = decide_status(v.violations, v.review_reasons, pack.fail_on)
