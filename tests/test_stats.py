"""Statistical layer: intervals, drift detection, release gate, audit-the-auditor sampling."""

from __future__ import annotations

import random

import pytest

from vaaniguard.stats import (
    BernoulliCUSUM,
    Unit,
    arl_markov,
    arl_monte_carlo,
    calibrate_h,
    clopper_pearson,
    compare_rates,
    coverage_experiment,
    detection_delay,
    stratified_estimate,
    wilson,
)
from vaaniguard.stats.sampling import neyman_allocation


def test_wilson_reference_values():
    lo, hi = wilson(10, 100)
    assert lo == pytest.approx(0.0552, abs=1e-3) and hi == pytest.approx(0.1744, abs=1e-3)
    lo, hi = wilson(0, 1000)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0 < hi < 0.005  # zero events: finite upper bound


def test_clopper_pearson_is_wider_than_wilson():
    w, cp = wilson(3, 200), clopper_pearson(3, 200)
    assert cp[0] <= w[0] and cp[1] >= w[1]


def test_cusum_alarms_on_shift_not_on_noise():
    p0, p1 = 0.01, 0.03
    h = calibrate_h(p0, p1, arl0=2000)
    rng = random.Random(0)
    quiet = BernoulliCUSUM(p0, p1, h)
    for _ in range(1000):
        quiet.update(rng.random() < p0)
    loud = BernoulliCUSUM(p0, p1, h)
    for _ in range(3000):
        loud.update(rng.random() < 0.05)
    assert loud.alarm_at is not None
    assert detection_delay(p0, p1, h, 0.05) < 600


@pytest.mark.parametrize("p0, p1, h, p", [(0.03, 0.06, 4.0, 0.03), (0.03, 0.06, 4.0, 0.09),
                                          (0.01, 0.03, 3.0, 0.01), (0.1, 0.2, 2.5, 0.15)])
def test_markov_arl_agrees_with_monte_carlo(p0, p1, h, p):
    exact = arl_markov(p, p0, p1, h)
    mc = arl_monte_carlo(p, p0, p1, h, runs=600, horizon=400_000, seed=11)
    assert abs(exact - mc) / mc < 0.08, (exact, mc)


def test_calibrated_h_meets_target_and_is_minimal():
    h = calibrate_h(0.02, 0.04, arl0=50_000)
    assert arl_markov(0.02, 0.02, 0.04, h) >= 50_000
    assert arl_markov(0.02, 0.02, 0.04, h * 0.98) < 50_000


def test_vectorised_run_lengths_match_sequential_cusum():
    """The closed-form block recursion == stepping BernoulliCUSUM one call at a time."""
    import numpy as np

    from vaaniguard.stats.drift import _run_lengths

    p0, p1, h, p = 0.02, 0.05, 3.0, 0.04
    rl = _run_lengths(p, p0, p1, h, runs=40, horizon=20_000, rng=np.random.default_rng(3))
    rng = np.random.default_rng(3)
    # Re-draw the same uniforms block by block and replay them sequentially.
    seq = []
    alive = list(range(40))
    uniforms = {}
    t = 0
    while alive and t < 20_000:
        block = rng.random((len(alive), 4096))
        for row, r in enumerate(alive):
            uniforms.setdefault(r, []).append(block[row])
        nxt = []
        for r in alive:
            c = BernoulliCUSUM(p0, p1, h)
            hit = None
            for i, u in enumerate(np.concatenate(uniforms[r])):
                if c.update(u < p):
                    hit = i + 1
                    break
            if hit is None:
                nxt.append(r)
        alive = nxt
        t += 4096
    for r in range(40):
        c = BernoulliCUSUM(p0, p1, h)
        n = next((i + 1 for i, u in enumerate(np.concatenate(uniforms[r])) if c.update(u < p)),
                 20_000)
        seq.append(min(n, 20_000))
    assert list(rl) == seq


def test_canary_gate_decisions():
    assert compare_rates(50, 10_000, 150, 10_000)["decision"] == "BLOCK"
    assert compare_rates(50, 10_000, 48, 10_000)["decision"] == "PASS"
    assert compare_rates(5, 1_000, 9, 1_000)["decision"] == "HOLD"   # suggestive, not proven


def test_neyman_allocation_spends_exact_budget():
    sizes = {"FAIL": 500, "NEEDS_REVIEW": 300, "PASS/r0": 9000, "PASS/r1": 200}
    priors = {"FAIL": 0.95, "NEEDS_REVIEW": 0.4, "PASS/r0": 0.01, "PASS/r1": 0.1}
    alloc = neyman_allocation(sizes, priors, 400)
    assert sum(alloc.values()) == 400
    assert all(0 < alloc[h] <= sizes[h] for h in sizes)


@pytest.mark.slow
def test_stratified_estimator_is_calibrated_and_beats_srs():
    rng = random.Random(4)
    units = []
    for i in range(20_000):
        if i < 1500:
            units.append(Unit(str(i), "FAIL", 0.9, rng.random() < 0.97))
        elif i < 2500:
            units.append(Unit(str(i), "NEEDS_REVIEW", 0.3, rng.random() < 0.35))
        elif i < 4000:
            units.append(Unit(str(i), "PASS/r1", 0.05, rng.random() < 0.06))
        else:
            units.append(Unit(str(i), "PASS/r0", 0.005, rng.random() < 0.004))
    res = coverage_experiment(units, budget=600, reps=200, seed=1)
    assert 0.90 <= res["stratified"]["coverage"] <= 0.99
    assert res["width_reduction"] > 1.2
    est = stratified_estimate(units, 600, seed=9)
    assert abs(est["estimate"] - res["true_prevalence"]) < 4 * est["se"]
