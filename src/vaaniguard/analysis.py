"""Fleet-level analysis of a batch of verdicts: the numbers an on-call or compliance lead reads.

Everything here is a pure function of the verdicts (plus ground truth when the data is
simulated), so the report is reproducible from ``verdicts.jsonl`` alone.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo

from .bench.quality import evaluate, predicted_of, truth_of
from .models import Status, Verdict
from .policy.compiler import CompiledPack, _monitor_refs
from .policy.schema import CrossCallRule
from .stats import (
    BernoulliCUSUM,
    Unit,
    calibrate_h,
    compare_rates,
    coverage_experiment,
    detection_delay,
    stratified_estimate,
    stratify,
    wilson,
)

IST = ZoneInfo("Asia/Kolkata")
RISK_CUTS = (0.15, 0.45)


def dialer_policies(pack: CompiledPack) -> set[str]:
    """Policies decided by dialing metadata, not by what the agent said.

    They are attributed to the dialer/CRM, so a new agent model version is not blamed for
    them.
    """
    out = set()
    for p in pack.spec.policies:
        refs: set[str] = set()
        cross = False
        for r in p.rules:
            if isinstance(r, CrossCallRule):
                cross = True
            else:
                refs |= _monitor_refs(r)
        if cross or (refs and all(x.startswith("meta.") for x in refs)):
            out.add(p.id)
    return out


def _agent_violation(v: Verdict, dialer: set[str]) -> bool:
    return any(x.policy_id not in dialer and not x.policy_id.startswith("SYS") for x in v.violations)


def _ts(v: Verdict) -> datetime:
    return v.started_at or datetime.min.replace(tzinfo=IST)


# ---------------------------------------------------------------------------- overview
def policy_table(verdicts: list[Verdict], pack: CompiledPack) -> list[dict]:
    n = len(verdicts)
    calls_with = Counter(p for v in verdicts for p in v.violated_policies)
    rows = []
    for p in pack.spec.policies:
        k = calls_with.get(p.id, 0)
        lo, hi = wilson(k, n)
        rows.append({"id": p.id, "title": p.title, "category": p.category,
                     "severity": p.severity.value, "calls": k,
                     "per_1k": round(1000 * k / n, 2) if n else 0.0,
                     "per_1k_ci": [round(1000 * lo, 2), round(1000 * hi, 2)]})
    return rows


def _reason_key(r: str) -> str:
    if r.startswith("signal:"):
        return r.split("@")[0]
    if r.startswith("uncertain:"):
        return r.split("@")[0]
    if r.startswith("audit_error"):
        return "audit_error"
    return r


def review_summary(verdicts: list[Verdict], top: int = 12) -> dict:
    queue = [v for v in verdicts if v.status is Status.NEEDS_REVIEW]
    reasons = Counter(_reason_key(r) for v in queue for r in set(map(_reason_key, v.review_reasons)))
    with_violation = sum(1 for v in queue if v.violations)
    return {
        "queue_size": len(queue),
        "queue_share": round(len(queue) / len(verdicts), 4) if verdicts else 0.0,
        "top_reasons": reasons.most_common(top),
        "queue_with_soft_violations": with_violation,
    }


def risk_histogram(verdicts: list[Verdict]) -> dict:
    b = Counter(stratify(v.status.value, v.risk_score, RISK_CUTS) for v in verdicts)
    return dict(sorted(b.items()))


# ---------------------------------------------------------------------------- quality
def family_of(call: dict) -> str:
    if call.get("dataset"):
        return str(call["dataset"])
    fams = tuple((call.get("sim") or {}).get("families") or ())
    if not fams:
        return "unlabelled"
    return "held_out_paraphrase" if fams == ("C",) else "in_distribution"


def quality_by_group(calls: list[dict], verdicts: list[Verdict]) -> dict:
    by_id = {v.call_id: v for v in verdicts}
    groups: dict[str, list[dict]] = defaultdict(list)
    for c in calls:
        if c.get("ground_truth") is not None and c["call_id"] in by_id:
            groups[family_of(c)].append(c)
            groups["all"].append(c)
    out = {}
    for g, cs in sorted(groups.items()):
        ev = evaluate(cs, [by_id[c["call_id"]] for c in cs])
        # Safety net: how many rule misses still reached a human (FAIL or review)?
        missed_pairs = routed = 0
        for c in cs:
            v = by_id[c["call_id"]]
            miss = set(truth_of(c)) - set(predicted_of(v))
            missed_pairs += len(miss)
            if miss and v.status is not Status.PASS:
                routed += len(miss)
        ev["rule_misses"] = missed_pairs
        ev["rule_misses_seen_by_human"] = routed
        # Human cost of the slice: share of its calls routed to the review queue.
        ev["review_share"] = round(
            sum(by_id[c["call_id"]].status is Status.NEEDS_REVIEW for c in cs) / len(cs), 4)
        ev.pop("sample_errors", None)
        out[g] = ev
    return out


# ---------------------------------------------------------------------------- versions
def version_analysis(verdicts: list[Verdict], pack: CompiledPack, arl0: float = 200_000) -> dict:
    """Release safety: per-version rates, a same-window canary gate and CUSUM drift."""
    dialer = dialer_policies(pack)
    vs = sorted(verdicts, key=lambda v: (_ts(v), v.call_id))
    first_seen: dict[str, datetime] = {}
    for v in vs:
        first_seen.setdefault(v.agent_version, _ts(v))
    versions = sorted(first_seen, key=lambda k: first_seen[k])
    out: dict = {"versions": [], "dialer_policies": sorted(dialer)}
    if not versions:
        return out
    base = versions[0]
    stream: dict[str, list[Verdict]] = defaultdict(list)
    for v in vs:
        stream[v.agent_version].append(v)
    for ver in versions:
        xs = stream[ver]
        k = sum(_agent_violation(v, dialer) for v in xs)
        lo, hi = wilson(k, len(xs))
        out["versions"].append({"version": ver, "calls": len(xs), "violating": k,
                                "rate": round(k / len(xs), 5), "ci95": [round(lo, 5), round(hi, 5)],
                                "first_seen_ist": first_seen[ver].astimezone(IST).strftime("%H:%M")})

    # Hourly violation rate per version (IST hour of day).
    hourly: dict[str, dict[int, list[int]]] = {ver: defaultdict(lambda: [0, 0]) for ver in versions}
    for v in vs:
        if v.started_at is None:
            continue
        h = v.started_at.astimezone(IST).hour
        cell = hourly[v.agent_version][h]
        cell[0] += 1
        cell[1] += _agent_violation(v, dialer)
    out["hourly"] = {ver: {str(h): {"calls": c[0], "violating": c[1]} for h, c in sorted(d.items())}
                     for ver, d in hourly.items()}

    if len(versions) < 2:
        return out
    cand = versions[1]
    rollout = first_seen[cand]
    pre = [v for v in stream[base] if _ts(v) < rollout]
    post_base = [v for v in stream[base] if _ts(v) >= rollout]
    post_cand = stream[cand]

    # Canary gate over the SAME time window, so time-of-day mix cannot confound it.
    kb = sum(_agent_violation(v, dialer) for v in post_base)
    kc = sum(_agent_violation(v, dialer) for v in post_cand)
    gate = compare_rates(kb, len(post_base), kc, len(post_cand))
    gate.update({"baseline": base, "candidate": cand,
                 "rollout_ist": rollout.astimezone(IST).strftime("%H:%M")})
    pb = Counter(p for v in post_base for p in v.violated_policies if p not in dialer)
    pc = Counter(p for v in post_cand for p in v.violated_policies if p not in dialer)
    deltas = []
    for p in sorted(set(pb) | set(pc)):
        rb = pb[p] / max(1, len(post_base))
        rc = pc[p] / max(1, len(post_cand))
        deltas.append({"policy": p, "baseline_per_1k": round(1000 * rb, 2),
                       "candidate_per_1k": round(1000 * rc, 2),
                       "delta_per_1k": round(1000 * (rc - rb), 2)})
    gate["policy_deltas"] = sorted(deltas, key=lambda d: -d["delta_per_1k"])[:8]
    out["canary"] = gate

    # CUSUM per version stream. p0 comes from the baseline *before* rollout (a reference
    # window), and p1 = 2*p0 is the smallest shift worth paging for.
    k0 = sum(_agent_violation(v, dialer) for v in pre)
    p0 = max(0.002, (k0 + 1) / (len(pre) + 2))
    p1 = min(0.5, 2 * p0)
    h = calibrate_h(p0, p1, arl0=arl0)
    cus: dict = {"p0": round(p0, 5), "p1": round(p1, 5), "h": h, "arl0_target": arl0,
                 "streams": {}}
    for ver in versions:
        c = BernoulliCUSUM(p0, p1, h, keep_path=True)
        xs = stream[ver]
        for v in xs:
            c.update(_agent_violation(v, dialer))
        alarm = None
        if c.alarm_at is not None:
            av = xs[c.alarm_at - 1]
            alarm = {"call_index": c.alarm_at, "call_id": av.call_id,
                     "at_ist": _ts(av).astimezone(IST).strftime("%H:%M:%S")}
            if ver == cand:
                mins = (_ts(av) - rollout).total_seconds() / 60
                alarm["minutes_after_rollout"] = round(mins, 1)
        step = max(1, math.ceil(len(c.path) / 400))
        cus["streams"][ver] = {
            "alarm": alarm, "n": len(xs),
            "path": [round(x, 3) for x in c.path[::step]], "path_step": step,
            "t_ist": [_ts(xs[i]).astimezone(IST).strftime("%H:%M") for i in range(0, len(xs), step)],
        }
    rc = kc / max(1, len(post_cand))
    if rc > p0:
        cus["expected_delay_calls_at_observed_rate"] = round(
            detection_delay(p0, p1, h, min(rc, 0.99)), 1)
    out["cusum"] = cus
    return out


# ---------------------------------------------------------------------------- auditor audit
STRATUM_PRIOR = {"FAIL": 0.9, "NEEDS_REVIEW": 0.4, "PASS/r0": 0.01, "PASS/r1": 0.05,
                 "PASS/r2": 0.15}


def auditor_audit(calls: list[dict], verdicts: list[Verdict], budget: int = 500,
                  reps: int = 200, seed: int = 0) -> dict | None:
    """Estimate the *true* violation prevalence from a small gold-review sample.

    Priors are design inputs fixed before seeing any gold label; only the sample's gold
    labels enter the estimate, which keeps it design-unbiased.
    """
    truth = {c["call_id"]: bool(c.get("ground_truth")) for c in calls
             if c.get("ground_truth") is not None}
    if not truth:
        return None
    units = [Unit(v.call_id, s := stratify(v.status.value, v.risk_score, RISK_CUTS),
                  STRATUM_PRIOR.get(s, 0.1), truth[v.call_id])
             for v in verdicts if v.call_id in truth]
    n = len(units)
    true_prev = sum(u.truth for u in units) / n
    naive = sum(1 for v in verdicts if v.call_id in truth and v.status is Status.FAIL) / n
    est = stratified_estimate(units, budget, seed=seed)
    cov = coverage_experiment(units, budget, reps=reps, seed=seed)
    return {
        "n_calls": n, "budget": budget, "true_prevalence": round(true_prev, 5),
        "auditor_fail_rate": round(naive, 5),
        "stratified": {"estimate": round(est["estimate"], 5), "ci95": [round(x, 5) for x in est["ci95"]],
                       "strata": est["strata"]},
        "coverage": cov,
    }
