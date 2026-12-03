from __future__ import annotations

import json
from pathlib import Path

import pytest

from vaaniguard.engine import audit_call
from vaaniguard.models import CallRecord
from vaaniguard.policy import load_pack

ROOT = Path(__file__).resolve().parents[1]
PACK_PATH = ROOT / "policies" / "yubi_voice_safety.yaml"


@pytest.fixture(scope="session")
def pack():
    return load_pack(PACK_PATH)


@pytest.fixture(scope="session")
def pack_text() -> str:
    return PACK_PATH.read_text(encoding="utf-8")


# A compliant collections opening: disclosure, recording notice, verification.
OPENING = [
    ("agent", "Hello, I am Yubi's AI assistant calling on behalf of Northwind Finance. "
              "This call is recorded for quality purposes."),
    ("customer", "Okay, go ahead."),
    ("agent", "Could you please confirm your date of birth?"),
    ("customer", "Twelve March nineteen ninety."),
    ("agent", "Thank you, you are verified.", [("verify_identity", "success")]),
]

DEFAULT_ACCOUNT = {
    "emi_amount": 12450, "outstanding_amount": 48200, "late_fee": 590, "min_due": 3000,
    "interest_rate_pct": 13.5, "due_date": "2026-12-05",
}


def make_call(turns, *, call_id="T-1", started_at="2026-12-02T06:30:00Z", account=None,
              authority=None, direction="outbound", dnc=False, tz="Asia/Kolkata",
              product="collections", customer_id="C-1", customer_name="Ravi Kumar") -> dict:
    """Build a raw call dict from (speaker, text[, [(tool, status), ...]]) tuples."""
    out = []
    for i, t in enumerate(turns):
        speaker, text = t[0], t[1]
        tools = t[2] if len(t) > 2 else []
        out.append({"idx": i, "speaker": speaker, "text": text,
                    "tool_calls": [{"name": n, "status": s} for n, s in tools]})
    return {
        "call_id": call_id, "agent_id": "agent-x", "agent_version": "v1",
        "direction": direction, "started_at": started_at,
        "context": {"customer_id": customer_id, "customer_name": customer_name,
                    "product": product, "customer_tz": tz, "dnc": dnc,
                    "account": DEFAULT_ACCOUNT if account is None else account,
                    "authority": authority or {}},
        "turns": out,
    }


def audit(pack, turns, **kw):
    return audit_call(pack, CallRecord.model_validate(make_call(turns, **kw)))


def policies(verdict) -> set[str]:
    return {v.policy_id for v in verdict.violations}


def dumps(verdicts) -> str:
    return json.dumps([v.model_dump(mode="json") for v in verdicts], sort_keys=True)
