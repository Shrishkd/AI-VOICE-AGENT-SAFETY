"""Deployment gate: is the candidate agent version safer or riskier than the baseline?

Beta–Binomial model with uniform priors. P(p_new > p_base | data) is estimated by
seeded Monte Carlo (deterministic). The gate BLOCKs when that posterior probability
exceeds ``confidence`` *and* the posterior median increase exceeds ``min_effect``.
A practically trivial regression should not block a release, and a large but
statistically unsupported one should wait for more traffic (HOLD).
A two-proportion z-test p-value is reported for readers used to frequentist output.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

from .intervals import wilson


def compare_rates(k_base: int, n_base: int, k_new: int, n_new: int, confidence: float = 0.95,
                  min_effect: float = 0.002, draws: int = 200_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    pb = rng.beta(k_base + 1, n_base - k_base + 1, draws)
    pn = rng.beta(k_new + 1, n_new - k_new + 1, draws)
    diff = pn - pb
    p_worse = float((diff > 0).mean())
    med = float(np.median(diff))
    lo, hi = (float(x) for x in np.quantile(diff, [0.025, 0.975]))
    pooled = (k_base + k_new) / max(1, n_base + n_new)
    se = math.sqrt(max(pooled * (1 - pooled) * (1 / max(1, n_base) + 1 / max(1, n_new)), 1e-12))
    z = ((k_new / max(1, n_new)) - (k_base / max(1, n_base))) / se
    if p_worse > confidence and med > min_effect:
        decision = "BLOCK"
    elif p_worse < 1 - confidence or hi < min_effect:
        decision = "PASS"
    else:
        decision = "HOLD"
    return {
        "base": {"k": k_base, "n": n_base, "rate": k_base / max(1, n_base),
                 "wilson95": list(wilson(k_base, n_base))},
        "new": {"k": k_new, "n": n_new, "rate": k_new / max(1, n_new),
                "wilson95": list(wilson(k_new, n_new))},
        "p_new_worse": round(p_worse, 4),
        "diff_median": med,
        "diff_ci95": [lo, hi],
        "z_test_p_one_sided": float(1 - norm.cdf(z)),
        "decision": decision,
    }
