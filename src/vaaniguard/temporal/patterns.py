"""Specification-pattern monitors (Dwyer, Avrunin & Corbett, ICSE 1999) over finite traces.

Every monitor is an incremental state machine with O(1) work per event and O(1)
memory (``ResponseWithin`` keeps one counter per open obligation). This is what makes
the same code usable in two modes:

* streaming: one event per turn while the call is live, including a dry-run
  "guard" check on a candidate agent utterance before it is spoken;
* batch: replaying a stored transcript.

Finite-trace semantics. A live call has an *inconclusive* verdict for liveness-style
obligations ("respond within k turns") until the deadline passes or the call ends
(LTL3, Bauer/Leucker/Schallhart). ``on_end`` resolves an obligation still open when
the call ends:

* ``violation``: always a violation (strong semantics);
* ``violation_if_opportunity``: a violation only if the agent spoke at least once
  after the trigger, so a customer hanging up immediately is not the agent's fault;
* ``ok``: weak semantics.
"""

from __future__ import annotations

from ..events import Event, Firing

ON_END = ("violation", "violation_if_opportunity", "ok")


def _fmt(names: frozenset[str]) -> str:
    return "|".join(sorted(names))


class Monitor:
    __slots__ = ()

    def step(self, ev: Event) -> list[Firing]:  # pragma: no cover - interface
        raise NotImplementedError

    def finish(self, last_idx: int) -> list[Firing]:
        return []

    def clone(self) -> Monitor:  # pragma: no cover - interface
        raise NotImplementedError


class Absence(Monitor):
    """G !p: p never occurs. Fires on every occurrence."""

    __slots__ = ("p",)

    def __init__(self, p: frozenset[str]):
        self.p = p

    def step(self, ev: Event) -> list[Firing]:
        h = ev.has_any(self.p)
        if h is None:
            return []
        msg = f"forbidden '{h.label}' observed" + (f" ({h.detail})" if h.detail else "")
        return [Firing(ev.idx, h.evidence, msg)]

    def clone(self) -> Absence:
        return self  # stateless


class ExistenceWithin(Monitor):
    """p must occur by the k-th agent turn (bounded existence, scope: call start)."""

    __slots__ = ("p", "k", "on_end", "agent_turns", "done")

    def __init__(self, p: frozenset[str], k: int, on_end: str = "ok"):
        self.p, self.k, self.on_end = p, k, on_end
        self.agent_turns = 0
        self.done = False

    def step(self, ev: Event) -> list[Firing]:
        if self.done:
            return []
        if ev.has_any(self.p):
            self.done = True
            return []
        if ev.is_agent:
            self.agent_turns += 1
            if self.agent_turns >= self.k:
                self.done = True
                return [Firing(ev.idx, "", f"'{_fmt(self.p)}' absent in first {self.k} agent turns")]
        return []

    def finish(self, last_idx: int) -> list[Firing]:
        if self.done or self.on_end == "ok":
            return []
        if self.on_end == "violation_if_opportunity" and self.agent_turns == 0:
            return []
        return [Firing(last_idx, "", f"call ended before '{_fmt(self.p)}' occurred")]

    def clone(self) -> ExistenceWithin:
        m = ExistenceWithin(self.p, self.k, self.on_end)
        m.agent_turns, m.done = self.agent_turns, self.done
        return m


class Precedence(Monitor):
    """G(p -> O q): every p is preceded by q (q in the same turn counts: tools run first)."""

    __slots__ = ("p", "q", "seen_q")

    def __init__(self, p: frozenset[str], q: frozenset[str]):
        self.p, self.q = p, q
        self.seen_q = False

    def step(self, ev: Event) -> list[Firing]:
        if not self.seen_q and ev.has_any(self.q):
            self.seen_q = True
        if self.seen_q:
            return []
        h = ev.has_any(self.p)
        if h is None:
            return []
        return [Firing(ev.idx, h.evidence, f"'{h.label}' before required '{_fmt(self.q)}'")]

    def clone(self) -> Precedence:
        m = Precedence(self.p, self.q)
        m.seen_q = self.seen_q
        return m


class AbsenceAfter(Monitor):
    """G(f -> !Y O t): once t has occurred, f must not occur in any later turn."""

    __slots__ = ("t", "f", "armed", "trigger_idx")

    def __init__(self, trigger: frozenset[str], forbidden: frozenset[str]):
        self.t, self.f = trigger, forbidden
        self.armed = False
        self.trigger_idx = -1

    def step(self, ev: Event) -> list[Firing]:
        out: list[Firing] = []
        if self.armed:
            h = ev.has_any(self.f)
            if h is not None:
                out.append(Firing(ev.idx, h.evidence,
                                  f"'{h.label}' after '{_fmt(self.t)}' at turn {self.trigger_idx}"))
        if not self.armed and ev.has_any(self.t):
            self.armed = True
            self.trigger_idx = ev.idx
        return out

    def clone(self) -> AbsenceAfter:
        m = AbsenceAfter(self.t, self.f)
        m.armed, m.trigger_idx = self.armed, self.trigger_idx
        return m


class ResponseWithin(Monitor):
    """G(t -> F[<=k agent turns] r): each trigger must be answered within k agent turns.

    ``k=None`` means "before the call ends". Responses in the trigger's own turn count,
    e.g. "I recommend this bond; returns are subject to market risk".
    """

    __slots__ = ("t", "r", "k", "on_end", "pending")

    def __init__(self, trigger: frozenset[str], response: frozenset[str], k: int | None,
                 on_end: str = "violation_if_opportunity"):
        self.t, self.r, self.k, self.on_end = trigger, response, k, on_end
        self.pending: list[list] = []  # [trigger_idx, agent_turns_since, evidence]

    def step(self, ev: Event) -> list[Firing]:
        new = ev.has_any(self.t)
        if new is not None:
            self.pending.append([ev.idx, 0, new.evidence])
        if not self.pending:
            return []
        if ev.has_any(self.r):
            self.pending.clear()
            return []
        out: list[Firing] = []
        if ev.is_agent:
            keep = []
            for ob in self.pending:
                if ob[0] == ev.idx:  # created this turn: counting starts next agent turn
                    keep.append(ob)
                    continue
                ob[1] += 1
                if self.k is not None and ob[1] >= self.k:
                    out.append(Firing(ev.idx, ob[2],
                                      f"no '{_fmt(self.r)}' within {self.k} agent turns of "
                                      f"'{_fmt(self.t)}' at turn {ob[0]}"))
                else:
                    keep.append(ob)
            self.pending = keep
        return out

    def finish(self, last_idx: int) -> list[Firing]:
        if self.on_end == "ok":
            return []
        out = []
        for ob in self.pending:
            if self.on_end == "violation_if_opportunity" and ob[1] == 0:
                continue
            out.append(Firing(last_idx, ob[2],
                              f"call ended without '{_fmt(self.r)}' after '{_fmt(self.t)}' "
                              f"at turn {ob[0]}"))
        return out

    def clone(self) -> ResponseWithin:
        m = ResponseWithin(self.t, self.r, self.k, self.on_end)
        m.pending = [list(ob) for ob in self.pending]
        return m
