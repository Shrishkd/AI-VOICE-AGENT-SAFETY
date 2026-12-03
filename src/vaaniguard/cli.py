"""Command-line entry point: ``vaaniguard <command>`` or ``python -m vaaniguard <command>``.

    demo      simulate a day of calls, audit it, write a report      (the one-command run)
    audit     audit your own transcripts (.jsonl/.json/.txt or a directory)
    replay    stream one call turn by turn, printing violations as they become definite
    simulate  write synthetic calls with ground truth to a .jsonl file
    lint      validate a policy pack (unknown labels, bad formulas, ReDoS-prone regexes)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _pack_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--pack", type=Path, default=None,
                   help="policy pack YAML (default: policies/yubi_voice_safety.yaml)")


def _workers_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--workers", type=int, default=None, help="worker processes (default: CPUs-1, max 8)")


def _pack_problem(path: Path | None) -> str | None:
    """Return a readable message if the policy pack cannot be loaded, else None.

    Commands that audit check this first, so a broken pack edit stops the run with one
    clear line (exit 2) instead of a traceback halfway through a batch.
    """
    import yaml
    from pydantic import ValidationError

    from .pipeline import default_pack_path
    from .policy import PolicyError, load_pack_text
    try:
        p = path or default_pack_path()
        load_pack_text(p.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError, ValidationError, PolicyError) as e:
        where = f" {path}" if path else ""
        return (f"invalid policy pack{where}: {type(e).__name__}: {e}\n"
                f"run `vaaniguard lint{' --pack ' + str(path) if path else ''}` for details")
    return None


def cmd_demo(a: argparse.Namespace) -> int:
    from .pipeline import run_demo
    s = run_demo(a.out, n_calls=a.calls, workers=a.workers, seed=a.seed, ood_share=a.ood_share,
                 pack_path=a.pack, report=not a.no_report)
    _print_headline(s)
    return 0 if s["run"]["accounting_ok"] else 2


def cmd_audit(a: argparse.Namespace) -> int:
    from .pipeline import run_audit
    s = run_audit(a.path, a.out, workers=a.workers, pack_path=a.pack, report=not a.no_report)
    if s["quality"]:
        _print_headline(s)
    fails = s["run"]["status"]["FAIL"]
    return 1 if (a.fail_on_violation and fails) else 0


def cmd_replay(a: argparse.Namespace) -> int:
    from .engine import CallSession
    from .ingest import iter_raw
    from .models import CallRecord
    from .pipeline import default_pack_path
    from .policy import load_pack
    pack = load_pack(a.pack or default_pack_path())
    src, raw = next(iter(iter_raw(a.path)))
    call = CallRecord.model_validate(json.loads(raw))
    s = CallSession(pack, call)
    print(f"replaying {call.call_id} ({len(call.turns)} turns) from {src}")
    for t in call.turns:
        new = s.observe(t)
        print(f"  t{t.idx:<3} {t.speaker.value:<8} {t.text[:90]}")
        for v in new:
            print(f"        !! {v.policy_id} [{v.severity.value}] {v.message} | {v.evidence}")
    verdict = s.close()
    print(f"verdict: {verdict.status.value}  risk={verdict.risk_score}")
    for v in verdict.violations:
        print(f"  {v.policy_id} @t{v.turn_idx}: {v.title} - {v.message}")
    for r in verdict.review_reasons:
        print(f"  review: {r}")
    return 0


def cmd_simulate(a: argparse.Namespace) -> int:
    from .sim import SimConfig, generate
    cfg = SimConfig(n_calls=a.calls, seed=a.seed, families=tuple(a.families),
                    fault_scale=a.fault_scale)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with a.out.open("w", encoding="utf-8", newline="\n") as fh:
        for c in generate(cfg):
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} calls to {a.out}")
    return 0


def cmd_lint(a: argparse.Namespace) -> int:
    import yaml

    from .pipeline import default_pack_path
    from .policy import lint_pack, load_pack_text
    from .policy.schema import PolicyPack
    path = a.pack or default_pack_path()
    text = path.read_text(encoding="utf-8")
    try:
        spec = PolicyPack.model_validate(yaml.safe_load(text))
    except Exception as e:  # schema errors are reported, not raised
        print(f"INVALID {path}:\n{e}")
        return 1
    errors, warnings = lint_pack(spec)
    for w in warnings:
        print(f"warning: {w}")
    for e in errors:
        print(f"error: {e}")
    if errors:
        return 1
    pack = load_pack_text(text)
    print(f"OK {pack.version_id}: {len(pack.policies)} policies, {len(spec.labels)} labels, "
          f"{len(pack.signals)} review signals")
    return 0


def _print_headline(s: dict) -> None:
    q = s.get("quality") or {}
    print()
    for g in ("in_distribution", "held_out_paraphrase", "all"):
        if g in q:
            m, c = q[g]["micro"], q[g]["call_level"]
            print(f"  {g:<20} policy-level P={m['precision']:.3f} R={m['recall']:.3f} | "
                  f"call-level P={c['precision']:.3f} R={c['recall']:.3f} | rule misses seen by a "
                  f"human {q[g]['rule_misses_seen_by_human']}/{q[g]['rule_misses']}")
    for name, gs in (s.get("golden") or {}).items():
        ev = gs.get("quality")
        if ev:
            m, c = ev["micro"], ev["call_level"]
            tag = {"final": "golden FINAL (never tuned)", "dev": "golden dev (tuned on)"}.get(
                name, f"golden {name}")
            print(f"  {tag:<27} policy-level P={m['precision']:.3f} R={m['recall']:.3f} | "
                  f"call-level P={c['precision']:.3f} R={c['recall']:.3f} | {gs['n_calls']} "
                  f"hand-written calls")
    rel = s.get("release") or {}
    if rel.get("canary"):
        g = rel["canary"]
        print(f"  canary {g['candidate']} vs {g['baseline']} (since {g['rollout_ist']} IST): "
              f"{g['new']['rate']:.2%} vs {g['base']['rate']:.2%}, P(worse)={g['p_new_worse']} "
              f"-> {g['decision']}")
    cus = rel.get("cusum", {}).get("streams", {})
    for ver, st in cus.items():
        al = st["alarm"]
        print(f"  CUSUM {ver}: " + (f"ALARM at {al['at_ist']} IST" +
                                    (f" ({al['minutes_after_rollout']} min after rollout)"
                                     if "minutes_after_rollout" in al else "") if al else "no alarm"))
    aa = s.get("auditor_audit")
    if aa:
        st = aa["stratified"]
        print(f"  true violation prevalence {aa['true_prevalence']:.2%}; auditor FAIL rate "
              f"{aa['auditor_fail_rate']:.2%}; 500-call stratified gold sample estimates "
              f"{st['estimate']:.2%} [{st['ci95'][0]:.2%}, {st['ci95'][1]:.2%}]")
    perf = s.get("performance") or {}
    if perf.get("guard"):
        g = perf["guard"]
        print(f"  guard latency p50={g['p50_ms']}ms p99={g['p99_ms']}ms")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vaaniguard", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("demo", help="simulate + audit a day of calls, write report")
    p.add_argument("--calls", type=int, default=20_000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--ood-share", type=float, default=0.2,
                   help="share of calls phrased by the held-out paraphrase family")
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--no-report", action="store_true")
    _pack_arg(p)
    _workers_arg(p)
    p.set_defaults(fn=cmd_demo)

    p = sub.add_parser("audit", help="audit transcripts from a file or directory")
    p.add_argument("path", type=Path)
    p.add_argument("--out", type=Path, default=Path("out/audit"))
    p.add_argument("--no-report", action="store_true")
    p.add_argument("--fail-on-violation", action="store_true",
                   help="exit 1 if any call FAILs (for CI gates on agent releases)")
    _pack_arg(p)
    _workers_arg(p)
    p.set_defaults(fn=cmd_audit)

    p = sub.add_parser("replay", help="stream one call turn by turn")
    p.add_argument("path", type=Path)
    _pack_arg(p)
    p.set_defaults(fn=cmd_replay)

    p = sub.add_parser("simulate", help="write synthetic calls with ground truth")
    p.add_argument("--calls", type=int, default=1000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--families", default="AB", help="phrasing families, e.g. AB or C")
    p.add_argument("--fault-scale", type=float, default=1.0)
    p.add_argument("--out", type=Path, default=Path("out/sim.jsonl"))
    p.set_defaults(fn=cmd_simulate)

    p = sub.add_parser("lint", help="validate a policy pack")
    _pack_arg(p)
    p.set_defaults(fn=cmd_lint)

    a = ap.parse_args(argv)
    if a.cmd in ("demo", "audit", "replay"):
        problem = _pack_problem(a.pack)
        if problem:
            print(problem, file=sys.stderr)
            return 2
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
