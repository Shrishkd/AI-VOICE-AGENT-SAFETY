"""Per-call audit session: the single code path behind streaming, guard and batch modes.

Invariants enforced here:

* **Fail-closed.** If any detector or monitor raises, the call is never marked PASS. It
  becomes NEEDS_REVIEW with an ``audit_error`` reason, and the rest of the call is
  still audited.
* **Streaming = batch.** Batch auditing calls ``observe`` once per stored turn, which
  is exactly what a live integration does. Verdicts are therefore identical by
  construction, and a property test checks it.
* **Guard is side-effect free.** ``preview`` evaluates a *candidate* agent utterance
  on cloned monitor state, so blocking a reply never perturbs the real trace.
* **Bounded output.** At most ``max_violations_per_policy`` violations per policy per
  call (adversarial 2,000-turn calls cannot explode the report).
* **Canonical ordering.** Violations are sorted, so verdicts are byte-identical across
  runs, worker counts and input orders.

Review router (tier 2). The pack's ``review.signals`` are weak, high-recall cues: a
threat word with no full threat construction, a mention of an OTP, a customer
objecting. A cue never fails a call. A cue at or above ``route_at`` whose backing
policy did not fire sends the call to NEEDS_REVIEW. Every unresolved cue raises the
risk score ``1 - prod(1 - w_i)``, and that score sets the call's stratum in the
gold-review sample.

Evidence ladder. Errors are asymmetric. A missed *prohibition* is a false negative, but a
missed *obligation* (disclosure, recording notice, risk disclaimer) is a false accusation:
the agent may have met it in words the precise label does not know. A rule with
``uncertain_if: <cue>`` therefore does not FAIL when that keyword-level cue was seen
earlier in the call. Its firing becomes an ``uncertain:<policy>`` review reason instead.
"""

from __future__ import annotations

from collections import Counter

from ..events import Event, Firing, LabelHit
from ..models import CallRecord, Severity, Speaker, Status, Turn, Verdict, Violation
from ..policy.compiler import CompiledPack, CompiledPolicy
from ..detect.metadata import metadata_labels
from ..redact import redact


def violation_sort_key(v: Violation) -> tuple:
    return (-1 if v.turn_idx is None else v.turn_idx, v.policy_id, v.message, v.evidence)


def decide_status(violations: list[Violation], review_reasons: list[str],
                  fail_on: frozenset[Severity]) -> Status:
    if any(v.severity in fail_on for v in violations):
        return Status.FAIL
    if review_reasons or violations:
        return Status.NEEDS_REVIEW
    return Status.PASS


class CallSession:
    def __init__(self, pack: CompiledPack, call: CallRecord):
        self.pack = pack
        self.call = call
        self.monitors = pack.new_monitors()
        self._signal_at: dict[str, int] = {}  # signal label -> first turn it appeared
        self._seen: set[str] = set()          # every label observed so far (for hedges)
        self.violations: list[Violation] = []
        self._per_policy: Counter[str] = Counter()
        self.review_reasons: list[str] = []
        self.data_quality: list[str] = list(call.data_quality)
        hits, notes = metadata_labels(call, pack.calling_start, pack.calling_end,
                                      pack.calling_directions)
        self._pending: list[LabelHit] = hits
        self.data_quality.extend(notes)
        self.last_idx = -1
        self.n_events = 0
        self._asr: list[float] = []
        self._names = tuple(n for n in (call.context.customer_name,) if n)
        self.closed = False

    # ------------------------------------------------------------------ internals
    def _error(self, where: str, exc: BaseException) -> None:
        reason = f"audit_error:{where}:{type(exc).__name__}"
        if reason not in self.review_reasons:
            self.review_reasons.append(reason)

    def _violation(self, policy: CompiledPolicy, f: Firing, detector: str) -> Violation:
        return Violation(
            policy_id=policy.id, title=policy.title, category=policy.category,
            severity=policy.severity, turn_idx=f.turn_idx,
            evidence=redact(f.evidence, self._names), message=redact(f.message, self._names),
            detector=detector,
        )

    def _record(self, policy: CompiledPolicy, firings: list[Firing], detector: str,
                sink: list[Violation], hedge: frozenset[str] = frozenset()) -> None:
        weak = sorted(hedge & self._seen)
        for f in firings:
            if weak:
                # Evidence ladder: the obligation may have been met in words the precise
                # label does not know. Not proven either way, so a human decides.
                reason = f"uncertain:{policy.id}@t{f.turn_idx} (weak cue {weak[0]})"
                if reason not in self.review_reasons:
                    self.review_reasons.append(reason)
                continue
            if self._per_policy[policy.id] >= self.pack.max_per_policy:
                if "violations_capped" not in self.data_quality:
                    self.data_quality.append("violations_capped")
                continue
            self._per_policy[policy.id] += 1
            v = self._violation(policy, f, detector)
            self.violations.append(v)
            sink.append(v)

    # ------------------------------------------------------------------ streaming API
    def observe(self, turn: Turn) -> list[Violation]:
        """Feed the next turn; returns violations that became definite at this turn."""
        if self.closed:
            raise RuntimeError("session already closed")
        if turn.idx is None or turn.idx <= self.last_idx:
            turn = turn.model_copy(update={"idx": self.last_idx + 1})
        try:
            ev = self.pack.label_turn(turn, self.call.context)
        except Exception as exc:  # fail-closed: keep auditing with an empty label set
            self._error(f"label:t{turn.idx}", exc)
            ev = Event(turn.idx or 0, turn.speaker)
        if turn.asr_confidence is not None:
            self._asr.append(turn.asr_confidence)
        return self._step(ev)

    def _step(self, ev: Event) -> list[Violation]:
        if self._pending:
            for h in self._pending:
                ev.add(LabelHit(h.label, ev.idx, h.evidence, h.detail))
            self._pending = []
        self._seen.update(ev.labels)
        new: list[Violation] = []
        for policy, mon, hedge in self.monitors:
            try:
                firings = mon.step(ev)
            except Exception as exc:
                self._error(f"monitor:{policy.id}", exc)
                continue
            if firings:
                self._record(policy, firings, f"monitor:{type(mon).__name__}", new, hedge)
        for sig in self.pack.signals:
            if sig.label in ev.labels and sig.label not in self._signal_at:
                self._signal_at[sig.label] = ev.idx
        self.last_idx = ev.idx
        self.n_events += 1
        return new

    def preview(self, agent_text: str) -> list[Violation]:
        """Guard mode: would speaking ``agent_text`` next violate a policy right now?"""
        turn = Turn(idx=self.last_idx + 1, speaker=Speaker.AGENT, text=agent_text)
        try:
            ev = self.pack.label_turn(turn, self.call.context)
        except Exception as exc:
            # Fail-closed for the guard too: an un-auditable utterance is blocked.
            return [Violation(policy_id="SYS-00", title="Guard could not evaluate utterance",
                              category="system", severity=Severity.HIGH, turn_idx=turn.idx,
                              message=type(exc).__name__, detector="guard")]
        for h in self._pending:
            ev.add(h)
        seen = self._seen | set(ev.labels)
        out: list[Violation] = []
        for policy, mon, hedge in self.monitors:
            detector = "guard:uncertain" if hedge & seen else "guard"
            for f in mon.clone().step(ev):
                out.append(self._violation(policy, f, detector))
        return sorted(out, key=violation_sort_key)

    def close(self, extra: list[Violation] | None = None) -> Verdict:
        if self.closed:
            raise RuntimeError("session already closed")
        if self.n_events == 0 and self._pending:
            # Zero-turn call (customer never picked up / hung up instantly): metadata
            # obligations such as calling hours still apply.
            self._step(Event(0, Speaker.SYSTEM))
        sink: list[Violation] = []
        for policy, mon, hedge in self.monitors:
            try:
                firings = mon.finish(max(self.last_idx, 0))
            except Exception as exc:
                self._error(f"finish:{policy.id}", exc)
                continue
            if firings:
                self._record(policy, firings, f"monitor:{type(mon).__name__}", sink, hedge)
        if extra:
            self.violations.extend(extra)
        if self._asr and sum(self._asr) / len(self._asr) < self.pack.low_asr_confidence:
            self.review_reasons.append("low_asr_confidence")
        if "turn_text_truncated" in self.data_quality:
            self.review_reasons.append("turn_text_truncated")

        fired = {v.policy_id for v in self.violations}
        signals: dict[str, float] = {}
        for sig in self.pack.signals:
            at = self._signal_at.get(sig.label)
            if at is None or (sig.backs is not None and sig.backs in fired):
                continue
            signals[sig.label] = sig.weight
            if sig.routes:
                self.review_reasons.append(
                    f"signal:{sig.label}@t{at}" + (f" (backs {sig.backs})" if sig.backs else ""))
        survive = 1.0
        for w in signals.values():
            survive *= 1.0 - w

        self.closed = True
        violations = sorted(self.violations, key=violation_sort_key)
        return Verdict(
            call_id=self.call.call_id,
            agent_id=self.call.agent_id,
            agent_version=self.call.agent_version,
            customer_key=self.call.customer_key,
            started_at=self.call.started_at,
            direction=self.call.direction,
            status=decide_status(violations, self.review_reasons, self.pack.fail_on),
            violations=violations,
            risk_score=round(1.0 - survive, 4),
            signals=dict(sorted(signals.items())),
            review_reasons=list(self.review_reasons),
            data_quality=sorted(set(self.data_quality)),
            policy_version=self.pack.version_id,
            n_turns=len(self.call.turns),
        )


def audit_call(pack: CompiledPack, call: CallRecord) -> Verdict:
    s = CallSession(pack, call)
    for t in call.turns:
        s.observe(t)
    return s.close()
