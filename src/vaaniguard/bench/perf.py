"""Latency micro-benchmarks for the two production paths.

* guard path: ``CallSession.preview`` on a live session, called before the agent speaks;
* audit path: ``audit_call`` for one stored call (batch, per worker).

The guard probes are made unique so that every call misses the normaliser cache. A live
LLM rarely repeats an utterance verbatim, so the cold path is the honest number.
"""

from __future__ import annotations

import random
import time

from ..engine import CallSession, audit_call
from ..models import CallRecord
from ..policy.compiler import CompiledPack


def _pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def summarise_ms(xs_ns: list[int]) -> dict:
    ms = [x / 1e6 for x in xs_ns]
    return {"n": len(ms), "p50_ms": round(_pct(ms, 0.50), 3), "p95_ms": round(_pct(ms, 0.95), 3),
            "p99_ms": round(_pct(ms, 0.99), 3), "max_ms": round(max(ms), 3)}


def guard_latency(pack: CompiledPack, calls: list[dict], n_probes: int = 3000,
                  seed: int = 0) -> dict:
    rng = random.Random(seed)
    sample = [c for c in calls if len(c.get("turns", [])) >= 4][:300]
    probes = [t["text"] for c in sample for t in c["turns"] if t["speaker"] == "agent" and t["text"]]
    if not sample or not probes:
        return {}
    sessions = []
    for c in sample[:100]:
        rec = CallRecord.model_validate(c)
        s = CallSession(pack, rec)
        for t in rec.turns[: len(rec.turns) // 2]:
            s.observe(t)
        sessions.append(s)
    times = []
    for i in range(n_probes):
        s = sessions[i % len(sessions)]
        text = f"{rng.choice(probes)} ref {i}"  # unique -> cold normaliser cache
        t0 = time.perf_counter_ns()
        s.preview(text)
        times.append(time.perf_counter_ns() - t0)
    return summarise_ms(times)


def audit_latency(pack: CompiledPack, calls: list[dict], n: int = 1000) -> dict:
    times = []
    for c in calls[:n]:
        rec = CallRecord.model_validate(c)
        t0 = time.perf_counter_ns()
        audit_call(pack, rec)
        times.append(time.perf_counter_ns() - t0)
    out = summarise_ms(times) if times else {}
    if times:
        out["turns_mean"] = round(sum(len(c["turns"]) for c in calls[:n]) / len(times), 1)
    return out
