"""Detection quality against ground truth: per-policy and call-level precision/recall.

Unit of evaluation is (call, policy): a policy is "predicted" for a call when the
auditor reports at least one violation of it. Localisation is measured separately:
a true positive is *localised* when some reported turn lies within ±1 of a labelled turn.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ..models import Status, Verdict


@dataclass(slots=True)
class PRF:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    localised: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def as_dict(self) -> dict:
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn,
                "precision": round(self.precision, 4), "recall": round(self.recall, 4),
                "f1": round(self.f1, 4),
                "localisation": round(self.localised / self.tp, 4) if self.tp else None}


def truth_of(call: dict) -> dict[str, list[int]]:
    out: dict[str, list[int]] = defaultdict(list)
    for g in call.get("ground_truth") or []:
        out[g["policy_id"]].append(g.get("turn_idx") or 0)
    return out


def predicted_of(v: Verdict) -> dict[str, list[int]]:
    out: dict[str, list[int]] = defaultdict(list)
    for x in v.violations:
        if x.policy_id.startswith("SYS"):
            continue
        out[x.policy_id].append(x.turn_idx or 0)
    return out


def evaluate(calls: list[dict], verdicts: list[Verdict]) -> dict:
    by_id = {v.call_id: v for v in verdicts}
    per: dict[str, PRF] = defaultdict(PRF)
    call_level = PRF()
    status_counts: dict[str, int] = defaultdict(int)
    errors: list[dict] = []
    for c in calls:
        v = by_id.get(c["call_id"])
        if v is None:
            continue
        truth = truth_of(c)
        pred = predicted_of(v)
        status_counts[v.status.value] += 1
        has_t, has_p = bool(truth), v.status is not Status.PASS and bool(pred)
        if has_t and has_p:
            call_level.tp += 1
        elif has_p:
            call_level.fp += 1
        elif has_t:
            call_level.fn += 1
        for pol in set(truth) | set(pred):
            s = per[pol]
            if pol in truth and pol in pred:
                s.tp += 1
                if any(abs(p - t) <= 1 for p in pred[pol] for t in truth[pol]):
                    s.localised += 1
            elif pol in pred:
                s.fp += 1
                if len(errors) < 400:
                    errors.append({"call_id": c["call_id"], "policy": pol, "kind": "FP"})
            else:
                s.fn += 1
                if len(errors) < 400:
                    errors.append({"call_id": c["call_id"], "policy": pol, "kind": "FN"})
    micro = PRF(sum(s.tp for s in per.values()), sum(s.fp for s in per.values()),
                sum(s.fn for s in per.values()), sum(s.localised for s in per.values()))
    macro_f1 = sum(s.f1 for s in per.values()) / len(per) if per else 1.0
    return {
        "per_policy": {k: per[k].as_dict() for k in sorted(per)},
        "micro": micro.as_dict(),
        "macro_f1": round(macro_f1, 4),
        "call_level": {k: v for k, v in call_level.as_dict().items() if k != "localisation"},
        "status_counts": dict(status_counts),
        "n_calls": len(calls),
        "n_labelled_calls": sum(1 for c in calls if c.get("ground_truth")),
        "sample_errors": errors[:60],
    }
