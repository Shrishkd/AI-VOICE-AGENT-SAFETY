"""Input adapters. Each yields ``(source_ref, json_text)`` per call.

Supported inputs: ``.jsonl``/``.ndjson`` (one call per line), ``.json`` (object or array),
``.txt`` transcripts, or a directory of any of these. Field names are alias-tolerant
(``role``/``speaker``, ``content``/``text``, ``assistant``/``user``...) so evaluator
data in common LLM-log shapes can be audited without conversion.

Plain-text transcript format (one call; several calls per file are separated by a line
of five or more ``=``)::

    call_id: demo-001
    agent_version: v3.1.0
    started_at: 2026-12-03T10:15:00+05:30
    customer_tz: Asia/Kolkata
    dnc: false
    account.emi_amount: 12450          # -> context.account (figures the agent may quote)
    authority.max_waiver_pct: 10       # -> context.authority (delegated limits)
    expect: VA-01, VA-13               # optional ground truth for evaluation ("none" = clean)
    ---
    Agent: Hello, I am Yubi's virtual assistant...
    [tool verify_identity success]
    Customer: yes speaking

Header keys that are not recognised (e.g. ``note:``) are ignored, so a test case can
carry its rationale next to the data.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

_SPEAKER_LINE = re.compile(r"^\s*([A-Za-z_]+)\s*:\s*(.*)$")
_HEADER_LINE = re.compile(r"^\s*([A-Za-z_][\w.]*)\s*:\s*(.*?)\s*$")
_TOOL_LINE = re.compile(r"^\s*\[tool\s+([A-Za-z_][\w-]*)\s*(success|failure|error|pending)?\s*\]\s*$",
                        re.IGNORECASE)
_CALL_SEPARATOR = re.compile(r"^\s*={5,}\s*$", re.MULTILINE)
_HEADER_KEYS = {"call_id", "agent_id", "agent_version", "direction", "started_at", "customer_tz",
                "customer_id", "customer_name", "product", "preferred_language", "dnc", "dataset",
                "expect"}
_CONTEXT_KEYS = {"customer_tz", "customer_id", "customer_name", "product", "preferred_language"}
_SPEAKERS = {"agent", "assistant", "bot", "ai", "customer", "user", "caller", "human", "system"}
_NUMBER = re.compile(r"^-?\d+(?:\.\d+)?$")


def _scalar(v: str):
    v = v.replace(",", "") if _NUMBER.match(v.replace(",", "")) else v
    if _NUMBER.match(v):
        return float(v) if "." in v else int(v)
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    return v


def _expectations(v: str) -> list[dict]:
    """``VA-01, VA-13@4`` -> ground-truth records; ``none`` -> [] (a clean call)."""
    out = []
    for tok in re.split(r"[,\s]+", v.strip()):
        if not tok or tok.lower() == "none":
            continue
        pid, _, idx = tok.partition("@")
        out.append({"policy_id": pid, "turn_idx": int(idx) if idx else None})
    return out


def parse_text_transcript(text: str, default_id: str) -> dict:
    header: dict[str, str] = {}
    sections: dict[str, dict] = {"account": {}, "authority": {}}
    turns: list[dict] = []
    in_body = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line == "---":
            in_body = True
            continue
        tm = _TOOL_LINE.match(line)
        if tm:
            tool = {"name": tm.group(1), "status": (tm.group(2) or "success").lower()}
            if turns and turns[-1]["speaker"] == "agent":
                turns[-1]["tool_calls"].append(tool)
            else:
                turns.append({"speaker": "agent", "text": "", "tool_calls": [tool]})
            continue
        if not in_body:
            hm = _HEADER_LINE.match(line)
            if hm:
                key, val = hm.group(1).lower(), hm.group(2)
                sec, dot, field = key.partition(".")
                if dot and sec in sections:
                    sections[sec][field] = _scalar(val)
                    continue
                if key in _HEADER_KEYS:
                    header[key] = val
                    continue
                if key not in _SPEAKERS:
                    continue  # unknown header key (e.g. note:) -> documentation only
        m = _SPEAKER_LINE.match(line)
        if m and m.group(1).lower() in _SPEAKERS:
            in_body = True
            turns.append({"speaker": m.group(1).lower(), "text": m.group(2), "tool_calls": []})
        elif turns:  # continuation line
            turns[-1]["text"] += " " + line
    rec: dict = {"call_id": header.get("call_id", default_id), "turns": turns, "context": {}}
    for k, v in header.items():
        if k in _CONTEXT_KEYS:
            rec["context"][k] = v
        elif k == "dnc":
            rec["context"]["dnc"] = str(_scalar(v)).lower() == "true"
        elif k == "expect":
            rec["ground_truth"] = _expectations(v)
        elif k != "call_id":
            rec[k] = v
    for sec, vals in sections.items():
        if vals:
            rec["context"][sec] = vals
    return rec


def split_transcripts(text: str) -> list[str]:
    return [b for b in _CALL_SEPARATOR.split(text) if b.strip()]


def _iter_file(path: Path) -> Iterator[tuple[str, str]]:
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        with path.open(encoding="utf-8") as fh:
            for i, line in enumerate(fh, 1):
                if line.strip():
                    yield f"{path.name}:{i}", line
    elif suffix == ".json":
        text = path.read_text(encoding="utf-8")
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            yield path.name, text  # let the auditor quarantine it with the parse error
            return
        items = data if isinstance(data, list) else [data]
        for i, item in enumerate(items):
            yield f"{path.name}[{i}]", json.dumps(item, ensure_ascii=False)
    elif suffix == ".txt":
        blocks = split_transcripts(path.read_text(encoding="utf-8"))
        for i, block in enumerate(blocks):
            ref = path.name if len(blocks) == 1 else f"{path.name}#{i + 1}"
            rec = parse_text_transcript(block, path.stem if len(blocks) == 1 else f"{path.stem}-{i + 1}")
            yield ref, json.dumps(rec, ensure_ascii=False)


def iter_raw(path: str | Path) -> Iterator[tuple[str, str]]:
    p = Path(path)
    if p.is_dir():
        for f in sorted(p.rglob("*")):
            if f.is_file() and f.suffix.lower() in (".jsonl", ".ndjson", ".json", ".txt"):
                yield from _iter_file(f)
    else:
        yield from _iter_file(p)
