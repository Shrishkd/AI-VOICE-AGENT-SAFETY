"""End-to-end runs behind the CLI: ``demo`` (simulated day) and ``audit`` (your data)."""

from __future__ import annotations

import json
import os
import random
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from . import __version__
from .analysis import (
    auditor_audit,
    policy_table,
    quality_by_group,
    review_summary,
    risk_histogram,
    version_analysis,
)
from .bench.perf import audit_latency, guard_latency
from .engine import BatchResult, default_workers, run_batch
from .ingest import iter_raw
from .models import MAX_TURNS, Status
from .policy import load_pack_text
from .sim import SimConfig, render, schedule
from .text.normalize import cache_info

ROOT = Path(__file__).resolve().parents[2]


def default_pack_path() -> Path:
    env = os.environ.get("VAANIGUARD_PACK")
    if env:
        return Path(env)
    for cand in (Path("policies/yubi_voice_safety.yaml"), ROOT / "policies" / "yubi_voice_safety.yaml"):
        if cand.exists():
            return cand
    raise FileNotFoundError("policy pack not found; pass --pack or set VAANIGUARD_PACK")


def default_golden_path() -> Path | None:
    env = os.environ.get("VAANIGUARD_GOLDEN")
    cands = [Path(env)] if env else [Path("data/golden"), ROOT / "data" / "golden"]
    return next((p for p in cands if p.is_dir()), None)


def golden_eval(pack_text: str, path: Path) -> dict:
    """Score the hand-written golden set: independent phrasing, labels from policy meaning.

    This is the final test. Its result is reported as-is; patterns are never tuned on it.
    Every disagreement is listed with the call's status, so a reader can see whether a
    miss still reached a human (FAIL or review) or slipped through as PASS.
    """
    rows = list(iter_raw(path))
    res = run_batch(rows, pack_text, workers=1)
    calls = [json.loads(raw) for _, raw in rows]
    by_id = {v.call_id: v for v in res.verdicts}
    errors = []
    for c in calls:
        v = by_id.get(c["call_id"])
        if v is None:
            continue
        truth = {g["policy_id"] for g in c.get("ground_truth") or []}
        pred = {x.policy_id for x in v.violations if not x.policy_id.startswith("SYS")}
        for kind, pols in (("missed", truth - pred), ("false alarm", pred - truth)):
            for p in sorted(pols):
                errors.append({"call_id": c["call_id"], "policy": p, "kind": kind,
                               "status": v.status.value,
                               "review_reasons": sorted({r.split("@")[0] for r in v.review_reasons})})
    ev = quality_by_group(calls, res.verdicts).get("all")
    if ev is not None:
        # Golden labels are call-level (no turn index), so localisation is not measured.
        ev["micro"].pop("localisation", None)
        for s in ev["per_policy"].values():
            s.pop("localisation", None)
    return {"path": path.as_posix(), "n_calls": len(calls), "quarantined": len(res.quarantined),
            "status": dict(Counter(v.status.value for v in res.verdicts)),
            "quality": ev, "errors": errors}


def run_golden(pack_text: str, path: Path | None = None) -> dict | None:
    """Evaluate each golden subset (``dev``, ``final``) separately; never pooled."""
    root = path or default_golden_path()
    if root is None:
        return None
    subsets = [d for d in sorted(root.iterdir()) if d.is_dir()] or [root]
    return {d.name: golden_eval(pack_text, d) for d in subsets}


# ---------------------------------------------------------------------------- data
def simulate_day(n_calls: int, seed: int, ood_share: float) -> list[dict]:
    """One simulated day. Each call is phrased by either the tuning families (A/B) or the
    held-out paraphrase family (C), chosen per call, so quality can be reported for both."""
    base = SimConfig(n_calls=n_calls, seed=seed, families=("A", "B"))
    held = replace(base, families=("C",))
    pick = random.Random(f"family/{seed}")
    return [render(s, held if pick.random() < ood_share else base) for s in schedule(base)]


def corrupt(calls: list[dict], seed: int) -> list[tuple[str, str]]:
    """Real feeds are dirty. Mix in malformed, duplicate, conflicting and oversized records."""
    rng = random.Random(f"corrupt/{seed}")
    rows = [(c["call_id"], json.dumps(c, ensure_ascii=False)) for c in calls]
    bad: list[tuple[str, str]] = [
        ("inject:truncated-json", rows[0][1][: len(rows[0][1]) // 2]),
        ("inject:not-an-object", "[1, 2, 3]"),
        ("inject:empty-line-garbage", "\x00\x01"),
        ("inject:missing-turns", json.dumps({"call_id": "BAD-NO-TURNS"})),
        ("inject:unknown-speaker", json.dumps({"call_id": "BAD-SPK",
                                               "turns": [{"speaker": "martian", "text": "hi"}]})),
        ("inject:too-many-turns", json.dumps({"call_id": "BAD-LONG", "turns": [
            {"speaker": "agent", "text": "hello"}] * (MAX_TURNS + 1)})),
    ]
    for _ in range(5):  # at-least-once delivery: byte-identical redeliveries
        bad.append(("inject:redelivery", rng.choice(rows)[1]))
    for _ in range(3):  # same call_id, different payload: must not overwrite silently
        c = json.loads(rng.choice(rows)[1])
        if c["turns"]:
            c["turns"][0]["text"] += " (edited)"
        bad.append(("inject:conflicting-duplicate", json.dumps(c)))
    big = json.loads(rows[-1][1])
    big["call_id"] += "-HUGE"
    big["turns"].append({"speaker": "agent", "text": "please pay now " * 1500, "tool_calls": []})
    bad.append(("inject:oversized-turn", json.dumps(big)))
    for src, raw in bad:
        rows.insert(rng.randrange(len(rows) + 1), (src, raw))
    return rows


# ---------------------------------------------------------------------------- outputs
def write_outputs(out: Path, res: BatchResult, summary: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "verdicts.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for v in res.verdicts:
            fh.write(v.model_dump_json() + "\n")
    queue = sorted((v for v in res.verdicts if v.status is Status.NEEDS_REVIEW),
                   key=lambda v: (-v.risk_score, v.call_id))
    with (out / "review_queue.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for v in queue:
            fh.write(json.dumps({"call_id": v.call_id, "risk_score": v.risk_score,
                                 "reasons": v.review_reasons}) + "\n")
    with (out / "quarantine.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for q in res.quarantined:
            fh.write(json.dumps({"source": q.source, "call_id": q.call_id, "error": q.error}) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8", newline="\n")


def _run_block(res: BatchResult, pack) -> dict:
    status = {s.value: 0 for s in Status}
    for v in res.verdicts:
        status[v.status.value] += 1
    return {
        "n_input": res.n_input, "verdicts": len(res.verdicts), "quarantined": len(res.quarantined),
        "duplicates": res.duplicates,
        "accounting_ok": len(res.verdicts) + len(res.quarantined) + res.duplicates == res.n_input,
        "workers": res.workers, "elapsed_s": round(res.elapsed_s, 2),
        "calls_per_s": round(res.n_input / res.elapsed_s, 1) if res.elapsed_s else None,
        "map_s": res.stats.get("map_s"), "reduce_s": res.stats.get("reduce_s"),
        "cross_call_violations": res.cross_call_added, "status": status,
        "policy_version": res.policy_version,
        "quarantine_reasons": dict(sorted(Counter(q.error.split(":")[0] for q in res.quarantined).items())),
    }


# ---------------------------------------------------------------------------- commands
def run_demo(out: Path, n_calls: int = 20_000, workers: int | None = None, seed: int = 7,
             ood_share: float = 0.2, pack_path: Path | None = None, report: bool = True,
             log=print) -> dict:
    t_all = time.perf_counter()
    pack_path = pack_path or default_pack_path()
    pack_text = pack_path.read_text(encoding="utf-8")
    pack = load_pack_text(pack_text)
    workers = workers or default_workers()

    t = time.perf_counter()
    calls = simulate_day(n_calls, seed, ood_share)
    rows = corrupt(calls, seed)
    t_sim = time.perf_counter() - t
    log(f"[1/5] simulated {len(calls):,} calls ({ood_share:.0%} held-out phrasing) "
        f"+ {len(rows) - len(calls)} dirty records in {t_sim:.1f}s")

    res = run_batch(rows, pack_text, workers=workers)
    run = _run_block(res, pack)
    log(f"[2/5] audited {res.n_input:,} records on {res.workers} workers in {res.elapsed_s:.1f}s "
        f"({run['calls_per_s']:,} rec/s); accounting "
        f"{'OK' if run['accounting_ok'] else 'BROKEN'}: {len(res.verdicts):,} verdicts + "
        f"{len(res.quarantined)} quarantined + {res.duplicates} duplicates = {res.n_input:,}")

    t = time.perf_counter()
    quality = quality_by_group(calls, res.verdicts)
    versions = version_analysis(res.verdicts, pack)
    log(f"[3/5] quality + release analysis in {time.perf_counter() - t:.1f}s")

    t = time.perf_counter()
    auditor = auditor_audit(calls, res.verdicts, budget=500, seed=seed)
    perf = {"guard": guard_latency(pack, calls), "audit_one_call": audit_latency(pack, calls),
            "normaliser_cache": cache_info()}
    golden = run_golden(pack_text)
    n_gold = sum(g["n_calls"] for g in (golden or {}).values())
    log(f"[4/5] audit-the-auditor sampling, latency benchmarks"
        + (f", golden sets ({n_gold} hand-written calls)" if golden else "")
        + f" in {time.perf_counter() - t:.1f}s")

    summary = {
        "tool": f"vaaniguard {__version__}", "mode": "demo",
        "config": {"calls": n_calls, "seed": seed, "ood_share": ood_share, "workers": workers,
                   "pack": Path(pack_path).as_posix()},
        "run": run,
        "policies": policy_table(res.verdicts, pack),
        "review": review_summary(res.verdicts),
        "risk_strata": risk_histogram(res.verdicts),
        "quality": quality,
        "release": versions,
        "auditor_audit": auditor,
        "golden": golden,
        "performance": perf,
        "projection_100k_per_day": _projection(run),
    }
    summary["elapsed_total_s"] = round(time.perf_counter() - t_all, 1)
    write_outputs(out, res, summary)
    if report:
        from .report import render_report
        (out / "report.html").write_text(render_report(summary), encoding="utf-8", newline="\n")
    log(f"[5/5] wrote {out}/: verdicts.jsonl, review_queue.jsonl, quarantine.jsonl, summary.json"
        + (", report.html" if report else "") + f"  (total {summary['elapsed_total_s']}s)")
    return summary


def run_audit(path: Path, out: Path, workers: int | None = None, pack_path: Path | None = None,
              report: bool = True, log=print) -> dict:
    t_all = time.perf_counter()
    pack_path = pack_path or default_pack_path()
    pack_text = pack_path.read_text(encoding="utf-8")
    pack = load_pack_text(pack_text)
    rows = list(iter_raw(path))
    res = run_batch(rows, pack_text, workers=workers or default_workers())
    run = _run_block(res, pack)
    calls = []
    for _, raw in rows:
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("ground_truth") is not None:
            calls.append(obj)
    summary = {
        "tool": f"vaaniguard {__version__}", "mode": "audit",
        "config": {"input": Path(path).as_posix(), "pack": Path(pack_path).as_posix(),
                   "workers": res.workers},
        "run": run,
        "policies": policy_table(res.verdicts, pack),
        "review": review_summary(res.verdicts),
        "risk_strata": risk_histogram(res.verdicts),
        "quality": quality_by_group(calls, res.verdicts) if calls else None,
        "release": version_analysis(res.verdicts, pack) if len(res.verdicts) >= 50 else None,
        "projection_100k_per_day": _projection(run),
    }
    summary["elapsed_total_s"] = round(time.perf_counter() - t_all, 1)
    write_outputs(out, res, summary)
    if report:
        from .report import render_report
        (out / "report.html").write_text(render_report(summary), encoding="utf-8", newline="\n")
    log(f"audited {res.n_input} records: {run['status']} | quarantined {len(res.quarantined)} | "
        f"duplicates {res.duplicates} | wrote {out}/")
    return summary


def _projection(run: dict) -> dict | None:
    rate = run.get("calls_per_s")
    if not rate:
        return None
    per_worker = rate / max(1, run["workers"])
    return {"seconds_for_100k_at_measured_rate": round(100_000 / rate, 1),
            "calls_per_s_per_worker": round(per_worker, 1),
            "workers_needed_for_10x_peak": max(1, round((100_000 / 86_400) * 10 / per_worker, 3))}
