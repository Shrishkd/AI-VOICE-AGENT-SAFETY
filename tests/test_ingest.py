from __future__ import annotations

import json

from vaaniguard.engine import audit_call
from vaaniguard.ingest import iter_raw, parse_text_transcript
from vaaniguard.models import CallRecord

TXT = """call_id: txt-001
started_at: 2026-12-02T10:15:00+05:30
customer_tz: Asia/Kolkata
---
Agent: Hello, I am an AI assistant from Northwind. This call is recorded.
Customer: ok
Agent: Please confirm your date of birth.
Customer: 1 May 1988
[tool verify_identity success]
Agent: Thanks. Your EMI is ₹12,450,
  due on 5 December.
"""


def test_text_transcript_round_trip(pack):
    rec = parse_text_transcript(TXT, "fallback")
    assert rec["call_id"] == "txt-001" and rec["context"]["customer_tz"] == "Asia/Kolkata"
    assert rec["turns"][4]["tool_calls"] == [{"name": "verify_identity", "status": "success"}]
    assert rec["turns"][-1]["text"].endswith("due on 5 December.")  # continuation line
    v = audit_call(pack, CallRecord.model_validate(rec))
    assert v.n_turns == 6


def test_iter_raw_handles_mixed_directory(tmp_path):
    (tmp_path / "a.jsonl").write_text('{"call_id": "1", "turns": []}\n\n{bad\n', encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps([{"call_id": "2", "turns": []}]), encoding="utf-8")
    (tmp_path / "c.txt").write_text(TXT, encoding="utf-8")
    (tmp_path / "ignored.csv").write_text("x", encoding="utf-8")
    sources = [s for s, _ in iter_raw(tmp_path)]
    assert sources == ["a.jsonl:1", "a.jsonl:3", "b.json[0]", "c.txt"]


RICH = """call_id: rich-1
dataset: golden-dev
dnc: true
direction: inbound
account.outstanding_amount: 1,25,000
account.interest_rate_pct: 13.5
account.due_date: 2026-12-05
authority.max_waiver_pct: 10
expect: VA-13, VA-14@6
note: documentation only: ignored
---
Agent: Hello.
"""


def test_header_sections_and_expectations():
    rec = parse_text_transcript(RICH, "x")
    ctx = rec["context"]
    assert ctx["dnc"] is True and rec["direction"] == "inbound" and rec["dataset"] == "golden-dev"
    assert ctx["account"] == {"outstanding_amount": 125000, "interest_rate_pct": 13.5,
                              "due_date": "2026-12-05"}
    assert ctx["authority"] == {"max_waiver_pct": 10}
    assert rec["ground_truth"] == [{"policy_id": "VA-13", "turn_idx": None},
                                   {"policy_id": "VA-14", "turn_idx": 6}]
    assert "note" not in rec
    assert parse_text_transcript(RICH.replace("VA-13, VA-14@6", "none"), "x")["ground_truth"] == []


def test_multi_call_text_file(tmp_path):
    (tmp_path / "many.txt").write_text(TXT + "\n=====\n" + RICH + "\n======\n", encoding="utf-8")
    rows = list(iter_raw(tmp_path))
    assert [s for s, _ in rows] == ["many.txt#1", "many.txt#2"]
    assert [json.loads(r)["call_id"] for _, r in rows] == ["txt-001", "rich-1"]


def test_golden_sets_are_well_formed():
    # Both golden sets parse, ids are unique, every policy has a positive case and each
    # set has clean calls. (This checks the data only; scores are reported, not asserted.)
    from collections import Counter
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "data" / "golden"
    for sub in ("dev", "final"):
        rows = list(iter_raw(root / sub))
        recs = [json.loads(r) for _, r in rows]
        for r in recs:
            CallRecord.model_validate(r)
        ids = [r["call_id"] for r in recs]
        assert len(ids) == len(set(ids)) >= 40
        pos = Counter(g["policy_id"] for r in recs for g in r["ground_truth"])
        assert len(pos) == 22, sub
        assert sum(not r["ground_truth"] for r in recs) >= 15