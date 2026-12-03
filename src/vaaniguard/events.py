"""Hot-path engine objects (slotted dataclasses, no validation overhead).

A call is audited as a *trace* of ``Event`` objects, one per turn. Each event carries
the set of atomic propositions (labels) that detectors found in that turn, such as
``agent.ai_disclosure``, ``customer.request_human`` or ``tool.verify_identity.success``.
Temporal monitors only ever see labels, never raw text, which keeps them small,
deterministic and fast.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import Speaker


@dataclass(slots=True, frozen=True)
class LabelHit:
    label: str
    turn_idx: int
    evidence: str = ""
    detail: str = ""
    score: float = 1.0


@dataclass(slots=True)
class Event:
    idx: int
    speaker: Speaker
    labels: dict[str, LabelHit] = field(default_factory=dict)

    @property
    def is_agent(self) -> bool:
        return self.speaker is Speaker.AGENT

    def add(self, hit: LabelHit) -> None:
        # Keep the first hit per label: it is the earliest evidence in the turn.
        self.labels.setdefault(hit.label, hit)

    def has_any(self, names: frozenset[str]) -> LabelHit | None:
        # Iteration order of a frozenset of str depends on the per-process hash seed, so
        # "first match" would make evidence differ between worker processes. Picking the
        # smallest label name keeps verdicts byte-identical across processes.
        best: LabelHit | None = None
        for n in names:
            h = self.labels.get(n)
            if h is not None and (best is None or h.label < best.label):
                best = h
        return best


@dataclass(slots=True, frozen=True)
class Firing:
    """A monitor's report that its property was violated at ``turn_idx``."""

    turn_idx: int | None
    evidence: str
    message: str
