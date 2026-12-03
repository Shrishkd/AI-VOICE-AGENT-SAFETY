"""Auditing the auditor: unbiased prevalence estimation from a small gold-review budget.

The automated auditor is imperfect: it misses paraphrased violations (false negatives)
and some flags are wrong (false positives). Its own counts are therefore biased
estimates of the true violation rate. The fix is a *stratified random sample* of
calls sent to expert review (gold labels):

* strata: automated status (FAIL / NEEDS_REVIEW / PASS), with PASS further split by
  risk-model score quantile, because misses concentrate where risk is high;
* allocation: Neyman, n_h ∝ N_h·S_h with S_h = sqrt(p_h(1-p_h)) from a prior guess
  of each stratum's violation rate, which puts more reviews where the outcome is
  most uncertain;
* estimator: stratified mean π̂ = Σ W_h p̂_h with the finite-population-corrected
  variance Σ W_h² (1 - n_h/N_h) s_h²/n_h, where W_h = N_h/N.

The estimator is design-unbiased whatever the auditor's errors, because the gold
labels decide. ``coverage_experiment`` checks empirically that the nominal 95% CI
covers the true prevalence about 95% of the time.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Unit:
    call_id: str
    stratum: str
    prior: float  # prior guess of P(truly violating) for allocation only
    truth: bool   # gold label (simulation: generator ground truth; production: reviewer)


def stratify(status: str, risk: float, cuts: tuple[float, ...] = (0.05, 0.2)) -> str:
    if status != "PASS":
        return status
    b = sum(risk >= c for c in cuts)
    return f"PASS/r{b}"


def neyman_allocation(sizes: dict[str, int], priors: dict[str, float], budget: int,
                      min_per_stratum: int = 2) -> dict[str, int]:
    weights = {h: sizes[h] * math.sqrt(max(priors[h] * (1 - priors[h]), 1e-4)) for h in sizes}
    total_w = sum(weights.values()) or 1.0
    alloc = {h: min(sizes[h], max(min(min_per_stratum, sizes[h]),
                                  int(round(budget * weights[h] / total_w))))
             for h in sizes}
    # Trim/extend to the exact budget deterministically (largest weight first).
    order = sorted(sizes, key=lambda h: -weights[h])
    diff = budget - sum(alloc.values())
    i = 0
    while diff != 0 and order and i < 10 * len(order) * (abs(diff) + 1):
        h = order[i % len(order)]
        if diff > 0 and alloc[h] < sizes[h]:
            alloc[h] += 1
            diff -= 1
        elif diff < 0 and alloc[h] > min(min_per_stratum, sizes[h]):
            alloc[h] -= 1
            diff += 1
        i += 1
    return alloc


def stratified_estimate(units: list[Unit], budget: int, seed: int = 0,
                        allocation: str = "neyman") -> dict:
    by: dict[str, list[Unit]] = {}
    for u in units:
        by.setdefault(u.stratum, []).append(u)
    sizes = {h: len(v) for h, v in by.items()}
    priors = {h: sum(u.prior for u in v) / len(v) for h, v in by.items()}
    if allocation == "proportional":
        alloc = {h: max(1, round(budget * sizes[h] / len(units))) for h in sizes}
    else:
        alloc = neyman_allocation(sizes, priors, budget)
    rng = random.Random(seed)
    N = len(units)
    est = 0.0
    var = 0.0
    detail = {}
    for h in sorted(by):
        pop = by[h]
        n_h = min(alloc[h], len(pop))
        sample = rng.sample(pop, n_h) if n_h else []
        k = sum(u.truth for u in sample)
        W = len(pop) / N
        p_hat = k / n_h if n_h else 0.0
        # Variance uses a +0.5 continuity-adjusted proportion so that a stratum with
        # zero sampled violations does not claim zero uncertainty.
        p_adj = (k + 0.5) / (n_h + 1) if n_h else 0.5
        s2 = p_adj * (1 - p_adj) * (n_h / (n_h - 1) if n_h > 1 else 1.0)
        fpc = 1 - n_h / len(pop) if len(pop) else 0.0
        est += W * p_hat
        if n_h:
            var += W * W * fpc * s2 / n_h
        detail[h] = {"N_h": len(pop), "n_h": n_h, "k": k, "p_hat": p_hat}
    se = math.sqrt(var)
    return {"estimate": est, "se": se, "ci95": [max(0.0, est - 1.96 * se), est + 1.96 * se],
            "strata": detail, "budget": sum(d["n_h"] for d in detail.values())}


def srs_estimate(units: list[Unit], budget: int, seed: int = 0) -> dict:
    rng = random.Random(seed)
    s = rng.sample(units, min(budget, len(units)))
    k = sum(u.truth for u in s)
    n = len(s)
    p = k / n
    p_adj = (k + 0.5) / (n + 1)
    se = math.sqrt(p_adj * (1 - p_adj) / n * (1 - n / len(units)))
    return {"estimate": p, "se": se, "ci95": [max(0.0, p - 1.96 * se), p + 1.96 * se]}


def coverage_experiment(units: list[Unit], budget: int, reps: int = 300, seed: int = 0) -> dict:
    truth = sum(u.truth for u in units) / len(units)
    cover_st = cover_srs = 0
    w_st = w_srs = 0.0
    for r in range(reps):
        a = stratified_estimate(units, budget, seed=seed * 100_003 + r)
        b = srs_estimate(units, budget, seed=seed * 100_003 + r)
        cover_st += a["ci95"][0] <= truth <= a["ci95"][1]
        cover_srs += b["ci95"][0] <= truth <= b["ci95"][1]
        w_st += a["ci95"][1] - a["ci95"][0]
        w_srs += b["ci95"][1] - b["ci95"][0]
    return {
        "true_prevalence": truth,
        "budget": budget,
        "reps": reps,
        "stratified": {"coverage": cover_st / reps, "mean_ci_width": w_st / reps},
        "srs": {"coverage": cover_srs / reps, "mean_ci_width": w_srs / reps},
        "width_reduction": (w_srs / w_st) if w_st else None,
    }
