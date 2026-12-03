"""Binomial confidence intervals for violation rates.

Violation rates are small (often < 1%), so the Wald interval p ± z·sqrt(p(1-p)/n) is
wrong exactly where it matters: it collapses to [0, 0] at zero observed violations.
Wilson's score interval has near-nominal coverage at small p. Clopper–Pearson is
exact (conservative) and is used where a guaranteed bound is wanted, e.g. "≤ 0.3%
CRITICAL rate at 95%".
"""

from __future__ import annotations

import math

from scipy.stats import beta


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return (lo, hi)


def rate_summary(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": (k / n) if n else 0.0, "wilson95": [lo, hi]}
