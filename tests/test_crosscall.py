"""VA-08: rolling contact-frequency cap as a keyed reduce across calls."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from vaaniguard.engine import run_batch

from .conftest import OPENING, make_call

T0 = datetime(2026, 12, 2, 4, 0, tzinfo=UTC)  # 09:30 IST


def calls_at(offsets_h, customer="C-9", direction="outbound"):
    return [make_call(OPENING[:2], call_id=f"X-{customer}-{i}", customer_id=customer,
                      direction=direction,
                      started_at=(T0 + timedelta(hours=h)).isoformat())
            for i, h in enumerate(offsets_h)]


def va08(pack_text, calls):
    res = run_batch([(c["call_id"], json.dumps(c)) for c in calls], pack_text)
    return sorted(v.call_id for v in res.verdicts if "VA-08" in v.violated_policies)


def test_fourth_attempt_in_24h_is_flagged(pack_text):
    assert va08(pack_text, calls_at([0, 1, 2, 3])) == ["X-C-9-3"]


def test_window_is_half_open(pack_text):
    # Attempt at exactly +24h no longer counts the first one: [t-24h, t) semantics.
    assert va08(pack_text, calls_at([0, 1, 2, 24])) == []
    assert va08(pack_text, calls_at([0, 1, 2, 23.99])) == ["X-C-9-3"]


def test_customers_and_directions_are_independent(pack_text):
    mixed = calls_at([0, 1], "A") + calls_at([0.5, 1.5], "B") + calls_at([2, 3], "A", "inbound")
    assert va08(pack_text, mixed) == []


@given(st.lists(st.floats(0, 72, allow_nan=False), min_size=1, max_size=12))
@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_matches_brute_force(pack_text, offsets):
    """Sliding deque == brute force count of attempts in (t-24h, t]."""
    calls = calls_at(offsets)
    times = {c["call_id"]: datetime.fromisoformat(c["started_at"]) for c in calls}
    order = sorted(times, key=lambda k: (times[k], k))
    expected = []
    for i, k in enumerate(order):
        n = sum(1 for j in order[: i + 1] if times[k] - times[j] < timedelta(hours=24))
        if n > 3:
            expected.append(k)
    assert va08(pack_text, calls) == sorted(expected)
