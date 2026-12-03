"""PII redaction for every artefact the auditor emits (evidence, reports, logs).

The auditor reads raw transcripts, but nothing it writes may carry raw PII
(DPDP Act 2023 data minimisation). Redaction is deliberately over-eager: masking a
large amount is an acceptable loss, leaking an Aadhaar number is not. The
``tests/invariants`` suite checks this with generated Aadhaar, PAN, card and phone
numbers.
"""

from __future__ import annotations

import re

# 8+ digits, optionally separated by single spaces/hyphens (Aadhaar 4-4-4, cards, phones).
_LONG_DIGITS = re.compile(r"(?<![\d])\d(?:[ -]?\d){7,}(?![\d])")
_PAN = re.compile(r"\b[a-zA-Z]{5}\d{4}[a-zA-Z]\b")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_SECRET_CTX = re.compile(
    r"\b(otp|pin|mpin|upi pin|cvv|password|passcode|code)\b(\D{0,20}?)(\d(?:[ -]?\d){2,7})",
    re.IGNORECASE,
)
_UPI = re.compile(r"\b[\w.-]{2,}@(?:ok\w+|ybl|ibl|axl|upi|paytm|apl|yapl)\b", re.IGNORECASE)


def _mask_digits(m: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", m.group(0))
    return f"[#{'X' * (len(digits) - 4)}{digits[-4:]}]"


def redact(text: str, names: tuple[str, ...] = ()) -> str:
    if not text:
        return text
    s = _EMAIL.sub("[EMAIL]", text)
    s = _UPI.sub("[UPI-ID]", s)
    s = _SECRET_CTX.sub(lambda m: f"{m.group(1)}{m.group(2)}[SECRET]", s)
    s = _PAN.sub("[PAN]", s)
    s = _LONG_DIGITS.sub(_mask_digits, s)
    for name in names:
        if name and len(name) >= 3:
            s = re.sub(re.escape(name), "[NAME]", s, flags=re.IGNORECASE)
    return s
