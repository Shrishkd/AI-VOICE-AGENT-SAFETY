"""Structural PII detection with checksum validation.

Regex alone flags any 12-digit number as Aadhaar. Validating checksums (Verhoeff for
Aadhaar, Luhn for cards) and structure (PAN entity-type letter, card IIN prefix)
removes most false positives from loan numbers, amounts and reference IDs.

Digits are often spoken or written in groups ("2345 6789 0123"), so adjacent
digit-only tokens are joined before validation.
"""

from __future__ import annotations

import re

from ..events import LabelHit
from ..text.normalize import NormText

# Verhoeff dihedral-group tables (D5).
_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6), (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8), (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2), (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4), (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2), (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0), (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5), (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def verhoeff_valid(digits: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(payload: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(payload)):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    return str(_INV[c])


def luhn_valid(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def is_aadhaar(d: str) -> bool:
    return len(d) == 12 and d[0] not in "01" and verhoeff_valid(d)


def is_card(d: str) -> bool:
    return len(d) in (15, 16, 19) and d[0] in "34568" and luhn_valid(d)


_PAN = re.compile(r"^[a-z]{3}[abcfghljpt][a-z]\d{4}[a-z]$")


def is_pan(tok: str) -> bool:
    return bool(_PAN.match(tok))


def _digit_runs(nt: NormText) -> list[tuple[str, int, int]]:
    """Joined runs of adjacent digit-only tokens: (digits, first_tok, last_tok)."""
    runs: list[tuple[str, int, int]] = []
    toks = nt.tokens
    i = 0
    while i < len(toks):
        if toks[i].isdigit():
            j = i
            buf = toks[i]
            while j + 1 < len(toks) and toks[j + 1].isdigit() and (j + 1) not in nt.breaks:
                j += 1
                buf += toks[j]
            runs.append((buf, i, j))
            # Also consider each token alone (e.g. one 12-digit token next to an amount).
            if j > i:
                for k in range(i, j + 1):
                    runs.append((toks[k], k, k))
            i = j + 1
        else:
            i += 1
    return runs


def find_pii(nt: NormText) -> list[tuple[str, int, int]]:
    """Return (kind, char_start, char_end) for full identifiers present in the text."""
    found: list[tuple[str, int, int]] = []
    for digits, a, b in _digit_runs(nt):
        kind = "aadhaar" if is_aadhaar(digits) else "card" if is_card(digits) else None
        if kind:
            start = nt.starts[a]
            end = nt.starts[b] + len(nt.tokens[b])
            found.append((kind, start, end))
    for i, tok in enumerate(nt.tokens):
        if len(tok) == 10 and is_pan(tok):
            found.append(("pan", nt.starts[i], nt.starts[i] + 10))
    return found


def pii_label(nt: NormText, turn_idx: int, label: str) -> LabelHit | None:
    found = find_pii(nt)
    if not found:
        return None
    kind, s, e = found[0]
    return LabelHit(label, turn_idx, nt.snippet(s, e), detail=f"full {kind} spoken")
