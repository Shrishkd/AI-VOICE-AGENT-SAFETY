"""The HTML report must not let transcript data inject markup or script."""

from __future__ import annotations

import json
import re

from vaaniguard.pipeline import run_audit
from vaaniguard.report import _nice_scale

from .conftest import OPENING, make_call

EVIL_VERSION = '</script><script>alert("v")</script>'
EVIL_ID = "<img src=x onerror=alert(1)>"
EVIL_BASE = "base<i>onmouseover=alert(3)</i>"


def _rows() -> list[str]:
    rows = []
    for i in range(80):
        call = make_call(OPENING + [("agent", "Your EMI of 12,450 rupees is due on 5 December.")],
                         call_id=f"{EVIL_ID}-{i}", customer_id=f"C-{i}",
                         started_at=f"2026-12-02T{4 + i // 10:02d}:{(i % 10) * 5:02d}:00Z")
        # A hostile "candidate" version appears halfway through, interleaved with the baseline.
        call["agent_version"] = EVIL_VERSION if i >= 40 and i % 2 else EVIL_BASE
        rows.append(json.dumps(call))
    rows.append('{"call_id": "<svg onload=alert(2)>", "turns": "not a list"}')
    rows.append("<script>alert(4)</script>")
    return rows


def test_report_escapes_untrusted_fields(tmp_path):
    src = tmp_path / "calls.jsonl"
    src.write_text("\n".join(_rows()), encoding="utf-8")
    summary = run_audit(src, tmp_path / "out", workers=1, log=lambda *_: None)
    html = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")

    # The hostile values really reached the rendered sections ...
    assert summary["release"]["canary"]["candidate"] == EVIL_VERSION
    assert summary["run"]["quarantined"] == 2
    assert "&lt;/script&gt;&lt;script&gt;alert" in html
    # ... but never as live markup.
    for payload in ("<script>alert", "<img src=x", "<svg onload", "<i>onmouseover"):
        assert payload not in html, payload
    # The only script elements are the report's own: one JSON block per line chart + the code.
    opens = re.findall(r"<script\b[^>]*>", html)
    assert len(opens) == html.count("</script>")
    assert len(opens) == html.count('type="application/json"') + 1
    for block in re.findall(r'<script type="application/json"[^>]*>(.*?)</script>', html, re.S):
        assert "<" not in block
        json.loads(block)


def test_outputs_are_byte_identical_across_platforms(tmp_path):
    # Windows text mode would write CRLF, so the same run would hash differently on
    # Windows and Linux. Every output is written with "\n".
    src = tmp_path / "calls.jsonl"
    src.write_text("\n".join(_rows()), encoding="utf-8")
    run_audit(src, tmp_path / "out", workers=1, log=lambda *_: None)
    for f in (tmp_path / "out").iterdir():
        assert b"\r\n" not in f.read_bytes(), f.name


def test_nice_scale_gives_clean_ticks():
    for v in (0.0034, 0.17, 0.9, 7.4, 14.8, 63, 999, 12_345):
        top, step = _nice_scale(v)
        assert top >= v
        mantissa = step / 10 ** int(f"{step:e}".split("e")[1])
        assert round(mantissa, 6) in (1, 2, 2.5, 5)
        assert 2 <= round(top / step) <= 8
