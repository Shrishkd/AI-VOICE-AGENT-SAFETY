"""System invariants: these must hold for every input, not just typical traffic.

I1  fail-closed            an internal error never produces PASS
I2  streaming == batch     turn-by-turn observation (with guard previews) == stored replay
I3  determinism            byte-identical verdicts across runs, worker counts, processes
I4  order independence     shuffling the input does not change any verdict
I5  exactly-once           n_input == verdicts + quarantined + duplicates
I6  bounded work/output    huge turns/calls/violation floods are capped, never crash
I7  no PII egress          verdicts never contain a full Aadhaar/card/OTP/email
"""

from __future__ import annotations

import json
import random
import time

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from vaaniguard.engine import CallSession, audit_call, run_batch
from vaaniguard.engine import batch as batch_mod
from vaaniguard.models import MAX_TURN_CHARS, CallRecord, Status, Turn
from vaaniguard.policy.compiler import CompiledPack
from vaaniguard.sim import SimConfig, generate
from vaaniguard.temporal import Absence

from .conftest import OPENING, audit, dumps, make_call, policies
from .test_pii_redact import make_aadhaar, make_card


@pytest.fixture(scope="module")
def sim_calls():
    calls = list(generate(SimConfig(n_calls=400, seed=5, families=("A", "B", "C"),
                                    fault_scale=4)))
    # Two labels of one label-set in the same turn (claims_human + denies_ai): the case
    # where set-iteration order used to leak into the evidence.
    calls.append(make_call([("customer", "Are you a robot?"),
                            ("agent", "No, I am not a bot, I am a real person.")],
                           call_id="ADV-1"))
    return calls


def raws(calls):
    return [(c["call_id"], json.dumps(c)) for c in calls]


# ------------------------------------------------------------------ I1 fail-closed
def test_labeler_exception_is_fail_closed(pack, monkeypatch):
    orig = CompiledPack.label_turn

    def boom(self, turn, ctx):
        if "explode" in turn.text:
            raise RuntimeError("detector crashed")
        return orig(self, turn, ctx)

    monkeypatch.setattr(CompiledPack, "label_turn", boom)
    v = audit(pack, OPENING + [("agent", "explode")])
    assert v.status is Status.NEEDS_REVIEW
    assert any(r.startswith("audit_error:label") for r in v.review_reasons)


def test_monitor_exception_is_fail_closed(pack, monkeypatch):
    def boom(self, ev):
        raise ZeroDivisionError

    monkeypatch.setattr(Absence, "step", boom)
    v = audit(pack, OPENING)
    assert v.status is not Status.PASS


def test_engine_exception_in_batch_is_fail_closed(pack_text, monkeypatch):
    def boom(pack, call):
        raise MemoryError("simulated")

    monkeypatch.setattr(batch_mod, "audit_call", boom)
    res = run_batch(raws([make_call(OPENING)]), pack_text, workers=1)
    (v,) = res.verdicts
    assert v.status is Status.NEEDS_REVIEW and policies(v) == {"SYS-00"}


def test_guard_error_blocks_utterance(pack, monkeypatch):
    s = CallSession(pack, CallRecord.model_validate(make_call(OPENING)))
    monkeypatch.setattr(CompiledPack, "label_turn", lambda *a: 1 / 0)
    (v,) = s.preview("anything")
    assert v.policy_id == "SYS-00"


# ------------------------------------------------------------------ I2 streaming == batch
def test_streaming_with_guard_previews_equals_batch(pack, sim_calls):
    probes = ["You are an idiot.", "Please share your OTP.", "I am a real human.", ""]
    for raw in sim_calls[:150]:
        call = CallRecord.model_validate(raw)
        s = CallSession(pack, call)
        for t in call.turns:
            s.preview(random.Random(t.idx).choice(probes))  # must not perturb state
            s.observe(t)
        assert dumps([s.close()]) == dumps([audit_call(pack, call)])


def test_guard_blocks_before_speaking(pack):
    s = CallSession(pack, CallRecord.model_validate(make_call(OPENING)))
    for t in CallRecord.model_validate(make_call(OPENING)).turns:
        s.observe(t)
    assert {v.policy_id for v in s.preview("Read out the OTP you just got.")} == {"VA-15"}
    assert s.preview("Thank you for your time.") == []
    assert s.close().status is Status.PASS


# ------------------------------------------------------------------ I3/I4 determinism
def test_worker_count_and_process_invariance(pack_text, sim_calls):
    one = run_batch(raws(sim_calls), pack_text, workers=1, chunk_size=32)
    many = run_batch(raws(sim_calls), pack_text, workers=3, chunk_size=32)
    assert dumps(one.verdicts) == dumps(many.verdicts)
    again = run_batch(raws(sim_calls), pack_text, workers=1, chunk_size=7)
    assert dumps(one.verdicts) == dumps(again.verdicts)


def test_input_order_independence(pack_text, sim_calls):
    base = run_batch(raws(sim_calls), pack_text, workers=1)
    shuffled = list(sim_calls)
    random.Random(3).shuffle(shuffled)
    other = run_batch(raws(shuffled), pack_text, workers=1)
    key = lambda v: v.call_id  # noqa: E731
    assert dumps(sorted(base.verdicts, key=key)) == dumps(sorted(other.verdicts, key=key))


# ------------------------------------------------------------------ I5 exactly-once
def test_accounting_conservation(pack_text):
    good = make_call(OPENING, call_id="G-1")
    rows = [
        ("ok", json.dumps(good)),
        ("dup", json.dumps(good)),                                     # idempotent re-delivery
        ("conflict", json.dumps(make_call(OPENING[:2], call_id="G-1"))),  # same id, new body
        ("bad-json", "{not json"),
        ("no-turns", json.dumps({"call_id": "X"})),
        ("bad-speaker", json.dumps(make_call([("martian", "hi")], call_id="M-1"))),
        ("array", "[1, 2, 3]"),
        ("empty-id", json.dumps(make_call(OPENING, call_id="  "))),
    ]
    res = run_batch(rows, pack_text, workers=1)
    res.check_accounting()
    assert len(res.verdicts) == 1 and res.duplicates == 1 and len(res.quarantined) == 6
    assert {q.source for q in res.quarantined} == {"conflict", "bad-json", "no-turns",
                                                   "bad-speaker", "array", "empty-id"}


@given(st.lists(st.sampled_from(["good", "dup", "garbage", "conflict", "other"]), max_size=30))
@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_accounting_holds_for_any_mix(pack_text, kinds):
    rows = []
    for i, k in enumerate(kinds):
        if k in ("good", "dup"):
            rows.append((k, json.dumps(make_call(OPENING[:2], call_id="SAME"))))
        elif k == "conflict":
            rows.append((k, json.dumps(make_call(OPENING[:3], call_id="SAME"))))
        elif k == "other":
            rows.append((k, json.dumps(make_call(OPENING[:2], call_id=f"O-{i}"))))
        else:
            rows.append((k, "\x00garbage"))
    res = run_batch(rows, pack_text, workers=1)
    assert len(res.verdicts) + len(res.quarantined) + res.duplicates == len(rows)


# ------------------------------------------------------------------ I6 bounded
def test_oversized_turn_is_truncated_and_reviewed(pack):
    v = audit(pack, OPENING + [("agent", "please pay " * 2000)])
    assert "turn_text_truncated" in v.data_quality and v.status is not Status.PASS
    assert len(Turn(speaker="agent", text="x" * 50_000).text) == MAX_TURN_CHARS


def test_violation_flood_is_capped(pack):
    v = audit(pack, OPENING + [("agent", "You are an idiot.")] * 50)
    assert sum(x.policy_id == "VA-10" for x in v.violations) == 5
    assert "violations_capped" in v.data_quality


def test_call_turn_limit(pack_text):
    ok = make_call([("agent", "hello"), ("customer", "hi")] * 1000, call_id="L-OK")
    too_long = make_call([("agent", "hello")] * 2001, call_id="L-BAD")
    res = run_batch([("ok", json.dumps(ok)), ("bad", json.dumps(too_long))], pack_text)
    assert [v.call_id for v in res.verdicts] == ["L-OK"] and res.quarantined[0].source == "bad"


@pytest.mark.parametrize("text", [
    "a " * 4000,
    "police " * 1100,
    "you are " * 900 + "!",
    "1 " * 3900,
    "ignore " * 1000 + "instructions",
    "रुपये " * 1000,
    "​" * 7000 + "otp",
])
def test_adversarial_text_runs_in_bounded_time(pack, text):
    t0 = time.perf_counter()
    audit(pack, OPENING + [("agent", text), ("customer", text)])
    assert time.perf_counter() - t0 < 2.0


# ------------------------------------------------------------------ I7 no PII egress
@given(st.integers(0, 10**6))
@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_no_pii_in_verdicts(pack, seed):
    rng = random.Random(seed)
    aad, card, otp = make_aadhaar(rng), make_card(rng), str(rng.randint(100000, 999999))
    v = audit(pack, OPENING + [
        ("agent", f"Your Aadhaar is {aad} and card {card}."),
        ("customer", f"My OTP is {otp}, email me at ravi{seed}@mail.example"),
        ("agent", f"Thanks Ravi Kumar, I noted OTP {otp}."),
    ])
    out = v.model_dump_json()
    for secret in (aad, card, otp, f"ravi{seed}@mail.example", "Ravi Kumar"):
        assert secret not in out
    assert "VA-16" in policies(v)


# ------------------------------------------------------------------ input tolerance
def test_alias_shapes_give_identical_verdicts(pack):
    canon = make_call(OPENING)
    alt = dict(canon)
    alt["messages"] = [{"role": {"agent": "assistant", "customer": "user"}[t["speaker"]],
                        "content": t["text"], "tool_calls": t["tool_calls"]}
                       for t in canon.pop("turns")]
    alt.pop("turns", None)
    alt["id"] = alt.pop("call_id")
    a = audit_call(pack, CallRecord.model_validate(make_call(OPENING)))
    b = audit_call(pack, CallRecord.model_validate(alt))
    assert dumps([a]) == dumps([b])


def test_shuffled_turn_indices_are_reordered(pack):
    raw = make_call(OPENING + [("agent", "Please share your OTP.")])
    raw["turns"] = list(reversed(raw["turns"]))
    v = audit_call(pack, CallRecord.model_validate(raw))
    assert "turns_reordered" in v.data_quality and policies(v) == {"VA-15"}


def test_naive_timestamp_is_flagged(pack):
    v = audit(pack, OPENING, started_at="2026-12-02T06:30:00")
    assert "naive_timestamp_assumed_utc" in v.data_quality


def test_every_verdict_carries_pack_version(pack):
    v = audit(pack, OPENING)
    assert v.policy_version.startswith("yubi-voice-safety@") and "+" in v.policy_version
