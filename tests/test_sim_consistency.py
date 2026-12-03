"""The simulator and the auditor must agree on the tuning families (A/B).

* compliant traffic only -> zero violations (catches false-positive regressions);
* traffic with injected faults -> every injected fault found at the right turn.

Family C (held-out paraphrase) and the golden set are *not* asserted here: they measure
generalisation and are reported, not tuned against.
"""

from __future__ import annotations

import json

from vaaniguard.bench.quality import evaluate
from vaaniguard.engine import run_batch
from vaaniguard.sim import SimConfig, generate


def audit(pack_text, cfg):
    calls = list(generate(cfg))
    res = run_batch([(c["call_id"], json.dumps(c)) for c in calls], pack_text)
    return calls, res


def test_compliant_traffic_has_no_violations(pack_text):
    cfg = SimConfig(n_calls=1500, seed=101, families=("A", "B"), fault_scale=0.0,
                    dialer_fault_scale=0.0)
    calls, res = audit(pack_text, cfg)
    flagged = [(v.call_id, sorted(v.violated_policies)) for v in res.verdicts if v.violations]
    assert flagged == []
    routed = [v.call_id for v in res.verdicts if any(r.startswith("signal:") for r in v.review_reasons)]
    assert len(routed) / len(calls) < 0.01


def test_injected_faults_are_found_and_localised(pack_text):
    cfg = SimConfig(n_calls=1500, seed=202, families=("A", "B"), fault_scale=4)
    calls, res = audit(pack_text, cfg)
    ev = evaluate(calls, res.verdicts)
    assert ev["micro"]["precision"] == 1.0 and ev["micro"]["recall"] == 1.0
    assert ev["micro"]["localisation"] == 1.0


def test_generator_is_deterministic():
    cfg = SimConfig(n_calls=50, seed=9, families=("A", "B", "C"))
    assert json.dumps(list(generate(cfg))) == json.dumps(list(generate(cfg)))
