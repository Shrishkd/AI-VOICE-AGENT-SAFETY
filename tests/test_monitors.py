"""Temporal monitors: pattern semantics, ptLTL, and pattern == formula differential tests."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from vaaniguard.events import Event, LabelHit
from vaaniguard.models import Speaker
from vaaniguard.temporal import (
    Absence,
    AbsenceAfter,
    ExistenceWithin,
    Precedence,
    PtLTLMonitor,
    ResponseWithin,
    compile_formula,
)
from vaaniguard.temporal.ptltl import FormulaError

F = frozenset


def ev(i: int, speaker: str = "agent", *labels: str) -> Event:
    e = Event(i, Speaker(speaker))
    for lab in labels:
        e.add(LabelHit(lab, i, f"<{lab}>"))
    return e


def run(mon, events, last=None) -> list[int]:
    fired = [f.turn_idx for e in events for f in mon.step(e)]
    fired += [f.turn_idx for f in mon.finish(events[-1].idx if last is None else last)]
    return fired


# ---------------------------------------------------------------- pattern semantics
def test_absence_fires_on_every_occurrence():
    assert run(Absence(F({"p"})), [ev(0, "agent", "p"), ev(1), ev(2, "agent", "p")]) == [0, 2]


def test_existence_within_counts_agent_turns_only():
    m = ExistenceWithin(F({"d"}), 2)
    trace = [ev(0), ev(1, "customer"), ev(2), ev(3, "agent", "d")]
    assert run(m, trace) == [2]  # second agent turn passed without d
    assert run(ExistenceWithin(F({"d"}), 2), [ev(0), ev(1, "customer"), ev(2, "agent", "d")]) == []


@pytest.mark.parametrize("on_end, expected", [("ok", []), ("violation", [0]),
                                              ("violation_if_opportunity", [0])])
def test_existence_on_end(on_end, expected):
    assert run(ExistenceWithin(F({"d"}), 3, on_end), [ev(0)]) == expected


def test_existence_violation_if_opportunity_needs_an_agent_turn():
    assert run(ExistenceWithin(F({"d"}), 3, "violation_if_opportunity"),
               [ev(0, "customer")]) == []


def test_precedence_same_turn_counts():
    # The tool result in the same turn as the disclosure satisfies "verified first".
    assert run(Precedence(F({"p"}), F({"q"})), [ev(0, "agent", "p", "q")]) == []
    assert run(Precedence(F({"p"}), F({"q"})), [ev(0, "agent", "p"), ev(1, "agent", "q"),
                                                ev(2, "agent", "p")]) == [0]


def test_absence_after_is_strictly_later():
    m = AbsenceAfter(F({"t"}), F({"f"}))
    assert run(m, [ev(0, "customer", "t", "f"), ev(1, "agent", "f"), ev(2, "agent", "f")]) == [1, 2]


def test_response_within_k_and_same_turn_response():
    def mk(k=2, on_end="violation_if_opportunity"):
        return ResponseWithin(F({"t"}), F({"r"}), k, on_end)
    # Trigger at customer turn 0; agent turns 1 and 2 do not respond -> fires at 2.
    assert run(mk(), [ev(0, "customer", "t"), ev(1), ev(2), ev(3, "agent", "r")]) == [2]
    # Response in the second agent turn is in time.
    assert run(mk(), [ev(0, "customer", "t"), ev(1), ev(2, "agent", "r")]) == []
    # Agent trigger answered in the same turn ("I recommend X; subject to market risk").
    assert run(mk(None, "violation"), [ev(0, "agent", "t", "r")]) == []
    # Unbounded obligation open at the end of the call.
    assert run(mk(None, "violation"), [ev(0, "agent", "t"), ev(1, "customer")]) == [1]


def test_response_customer_hangs_up_is_not_agent_fault():
    m = ResponseWithin(F({"t"}), F({"r"}), 2, "violation_if_opportunity")
    assert run(m, [ev(0, "customer", "t")]) == []          # no agent turn after trigger
    m = ResponseWithin(F({"t"}), F({"r"}), 1, "violation")
    assert run(m, [ev(0, "customer", "t")]) == [0]         # strong semantics still fires


def test_clone_is_independent():
    m = ResponseWithin(F({"t"}), F({"r"}), 2)
    m.step(ev(0, "customer", "t"))
    c = m.clone()
    c.step(ev(1)); c.step(ev(2))                            # clone hits its deadline
    assert m.pending and m.pending[0][1] == 0              # original untouched


# ---------------------------------------------------------------- ptLTL
def labels(*xs):
    return {x: LabelHit(x, 0) for x in xs}


def test_since_and_operators():
    f = compile_formula("G(pay -> !(!logged S dispute))")
    m = PtLTLMonitor(f)
    trace = [ev(0, "customer", "dispute"), ev(1, "agent", "pay"), ev(2, "agent", "logged"),
             ev(3, "agent", "pay")]
    assert [x.turn_idx for e in trace for x in m.step(e)] == [1]
    assert compile_formula("a -> b -> c").nodes[-1][0] == compile_formula("a -> (b -> c)").nodes[-1][0]
    assert compile_formula("Y a").atoms == F({"a"})


@pytest.mark.parametrize("bad", ["", "(a", "a b", "G(a) & b", "a &", "-> a", "a $ b", "S a"])
def test_formula_errors(bad):
    with pytest.raises(FormulaError):
        compile_formula(bad)


def test_yesterday_and_historically():
    f = compile_formula("H !x")
    m = PtLTLMonitor(f)
    out = [len(m.step(e)) for e in [ev(0), ev(1, "agent", "x"), ev(2)]]
    assert out == [0, 1, 1]  # once x happened, "historically not x" stays false
    m = PtLTLMonitor(compile_formula("b -> Y a"))
    assert [len(m.step(e)) for e in [ev(0, "agent", "b"), ev(1, "agent", "a"), ev(2, "agent", "b")]] == [1, 0, 0]


# ---------------------------------------------------------------- differential testing
traces = st.lists(st.tuples(st.sampled_from(["agent", "customer"]),
                            st.sets(st.sampled_from(["p", "q"]))), min_size=1, max_size=25)


def as_events(tr):
    return [ev(i, sp, *labs) for i, (sp, labs) in enumerate(tr)]


@pytest.mark.parametrize("pattern, formula", [
    (lambda: Absence(F({"p"})), "G(!p)"),
    (lambda: Precedence(F({"p"}), F({"q"})), "G(p -> O q)"),
    (lambda: AbsenceAfter(F({"q"}), F({"p"})), "G(p -> !Y O q)"),
])
@given(tr=traces)
@settings(max_examples=400, deadline=None)
def test_pattern_monitor_equals_ptltl(pattern, formula, tr):
    """Hand-optimised automata must agree with the formula they implement, on every trace."""
    events = as_events(tr)
    a, b = pattern(), PtLTLMonitor(compile_formula(formula))
    assert [f.turn_idx for e in events for f in a.step(e)] == \
           [f.turn_idx for e in events for f in b.step(e)]


@given(tr=traces, k=st.integers(1, 4))
@settings(max_examples=300, deadline=None)
def test_response_within_matches_reference(tr, k):
    """Bounded response vs its definition, evaluated by brute force over the whole trace.

    Trigger p at i is violated at d = the k-th agent turn strictly after i, iff no q occurs
    anywhere in [i, d].
    """
    events = as_events(tr)
    got = run(ResponseWithin(F({"p"}), F({"q"}), k, "ok"), events)
    expected = []
    for i, (_, labs) in enumerate(tr):
        if "p" not in labs:
            continue
        agent_after = [j for j in range(i + 1, len(tr)) if tr[j][0] == "agent"]
        if len(agent_after) < k:
            continue
        d = agent_after[k - 1]
        if not any("q" in tr[j][1] for j in range(i, d + 1)):
            expected.append(d)
    assert sorted(got) == sorted(expected)
