"""Bernoulli CUSUM for violation-rate drift (Reynolds & Stoumbos, 1999).

Each audited call is a Bernoulli observation x ∈ {0, 1} (violated policy P or not).
For in-control rate p0 and the shift worth detecting p1 > p0, the CUSUM statistic

    S_t = max(0, S_{t-1} + x·ln(p1/p0) + (1-x)·ln((1-p1)/(1-p0)))

alarms when S_t > h. CUSUM is the sequential log-likelihood-ratio test that minimises
worst-case detection delay for a given false-alarm rate (Lorden/Moustakides
optimality). That is the property wanted from "page the on-call when a new agent
prompt starts violating policy". ``h`` is calibrated to a target in-control average run
length (ARL0, i.e. calls between false alarms) with the exact Markov-chain ARL. Monte
Carlo is kept as an independent cross-check.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class BernoulliCUSUM:
    p0: float
    p1: float
    h: float
    s: float = 0.0
    n: int = 0
    alarm_at: int | None = None
    path: list[float] = field(default_factory=list)
    keep_path: bool = False

    def __post_init__(self) -> None:
        if not (0 < self.p0 < self.p1 < 1):
            raise ValueError("require 0 < p0 < p1 < 1")
        self._up = math.log(self.p1 / self.p0)
        self._down = math.log((1 - self.p1) / (1 - self.p0))

    def update(self, x: bool) -> bool:
        self.n += 1
        self.s = max(0.0, self.s + (self._up if x else self._down))
        if self.keep_path:
            self.path.append(self.s)
        if self.s > self.h and self.alarm_at is None:
            self.alarm_at = self.n
            return True
        return False


def _run_lengths(p: float, p0: float, p1: float, h: float, runs: int, horizon: int,
                 rng: np.random.Generator) -> np.ndarray:
    """Monte-Carlo run lengths to the first alarm, vectorised over runs *and* time.

    The CUSUM is a Lindley recursion, so inside a block it has a closed form. With
    W_t = cumulative sum of increments and S_0 the carried-in statistic,
    S_t = W_t - min(-S_0, min_{k<=t} W_k). There is no per-step Python loop.
    """
    up, down = math.log(p1 / p0), math.log((1 - p1) / (1 - p0))
    s0 = np.zeros(runs)
    rl = np.full(runs, horizon, dtype=np.int64)
    alive = np.ones(runs, dtype=bool)
    block = 4096
    t = 0
    while t < horizon and alive.any():
        idx = np.flatnonzero(alive)
        inc = np.where(rng.random((idx.size, block)) < p, up, down)
        w = np.cumsum(inc, axis=1)
        s = w - np.minimum(np.minimum.accumulate(w, axis=1), -s0[idx, None])
        crossed = s > h
        hit = crossed.any(axis=1)
        first = crossed.argmax(axis=1)
        rl[idx[hit]] = t + first[hit] + 1
        alive[idx[hit]] = False
        s0[idx] = s[:, -1]
        t += block
    return np.minimum(rl, horizon)


def arl_monte_carlo(p: float, p0: float, p1: float, h: float, runs: int = 300,
                    horizon: int = 200_000, seed: int = 0) -> float:
    """Average run length by simulation (used to cross-check ``arl_markov``)."""
    rng = np.random.default_rng(seed)
    return float(_run_lengths(p, p0, p1, h, runs, horizon, rng).mean())


def arl_markov(p: float, p0: float, p1: float, h: float, resolution: int = 4) -> float:
    """Average run length to alarm when the true rate is ``p`` (Brook & Evans, 1972).

    The statistic is discretised in units of |down|/resolution. A non-event moves it down
    exactly ``resolution`` units and an event moves it up round(up/unit) units, so the
    CUSUM becomes a Markov chain on {0..H} with H = floor(h/unit). The expected time to
    absorption L solves (I - Q) L = 1, and Q has two non-zeros per row, so a sparse solve
    takes milliseconds even for ARL0 in the millions. Monte Carlo would be both slower
    and noisy.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    up = math.log(p1 / p0)
    down = -math.log((1 - p1) / (1 - p0))
    unit = down / resolution
    k_up = max(1, round(up / unit))
    n = int(math.floor(h / unit)) + 1
    s = np.arange(n)
    nxt_down = np.maximum(0, s - resolution)
    nxt_up = s + k_up
    keep = nxt_up < n  # jumps past H are absorbed (alarm)
    rows = np.concatenate([s, s, s[keep]])
    cols = np.concatenate([s, nxt_down, nxt_up[keep]])
    vals = np.concatenate([np.ones(n), np.full(n, -(1 - p)), np.full(int(keep.sum()), -p)])
    a = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()  # duplicates are summed
    return float(spsolve(a, np.ones(n))[0])


def calibrate_h(p0: float, p1: float, arl0: float, resolution: int = 4) -> float:
    """Smallest threshold h whose in-control ARL is >= arl0 (bisection on the exact ARL)."""
    lo, hi = 0.0, 1.0
    while arl_markov(p0, p0, p1, hi, resolution) < arl0:
        hi *= 2
        if hi > 1e3:
            raise ValueError("arl0 unreachable")
    for _ in range(40):
        mid = (lo + hi) / 2
        if arl_markov(p0, p0, p1, mid, resolution) >= arl0:
            hi = mid
        else:
            lo = mid
    return math.ceil(hi * 1e4) / 1e4  # round *up*: ARL is non-decreasing in h


def detection_delay(p0: float, p1: float, h: float, p_true: float) -> float:
    """Expected number of calls to alarm when the true rate is ``p_true`` (ARL1)."""
    return arl_markov(p_true, p0, p1, h)
