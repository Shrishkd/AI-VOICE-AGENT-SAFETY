"""Spoken-number recognition for ASR transcripts (English + Hinglish, Indian numbering).

Voice transcripts verbalise figures: "rupees forty five thousand two hundred",
"dhai lakh", "double nine eight", "two point five lakh". Policies that check money,
rates and PII need digits, so number words are collapsed into canonical numeric
tokens *before* any detector runs.

Design notes
------------
* Hindi numerals are only treated as numbers when a scale word follows them
  ("do hazaar", "paanch sau"). Alone, "do", "saath" and "char" are ordinary
  Hindi/English words, and converting them would corrupt text.
* A lone "one" is left alone ("no one", "the one I mentioned").
* A run made only of single digits ("nine eight seven six", "double five") is
  read as a digit string, which is how people dictate OTPs, phone numbers and IDs.
* Juxtaposed groups that cannot be added ("twenty twenty six", "nineteen ninety")
  are concatenated, which is how years and times are spoken.
* Runs made only of already-written numerals ("5400 45230", "5000 and 2500") are left
  untouched: they are separate figures, not one number.
"""

from __future__ import annotations

import re

UNITS: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
}
TENS: dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
SCALES: dict[str, int] = {
    "hundred": 100, "sau": 100,
    "thousand": 1_000, "hazaar": 1_000, "hazar": 1_000, "hajar": 1_000, "k": 1_000,
    "lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "lacs": 100_000, "laakh": 100_000,
    "million": 1_000_000,
    "crore": 10_000_000, "crores": 10_000_000, "karod": 10_000_000, "karor": 10_000_000,
    "billion": 1_000_000_000,
}
HINDI: dict[str, float] = {
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5,
    "chhe": 6, "chhah": 6, "saat": 7, "aath": 8, "nau": 9, "das": 10, "bees": 20,
    "tees": 30, "chalis": 40, "chaalis": 40, "pachas": 50, "pachaas": 50, "saath": 60,
    "sattar": 70, "assi": 80, "nabbe": 90,
    "dedh": 1.5, "dhai": 2.5, "dhaai": 2.5, "adhai": 2.5,
}
# Fractional prefixes: sawa x = x + 0.25, saadhe x = x + 0.5, paune x = x - 0.25.
# Directly before a scale word: "sawa lakh" = 1.25 lakh, "paune lakh" = 0.75 lakh.
HINDI_PREFIX: dict[str, float] = {"sawa": 0.25, "saadhe": 0.5, "sadhe": 0.5, "paune": -0.25}
REPEAT: dict[str, int] = {"double": 2, "triple": 3}

_NUMERIC_RE = re.compile(r"^\d+(?:\.\d+)?$")
_SUFFIX_RE = re.compile(
    r"^(\d+(?:\.\d+)?)(k|l|lac|lacs|lakh|lakhs|cr|crore|crores|st|nd|rd|th|am|pm)$"
)
_SUFFIX_MULT = {
    "k": 1_000, "l": 100_000, "lac": 100_000, "lacs": 100_000, "lakh": 100_000,
    "lakhs": 100_000, "cr": 10_000_000, "crore": 10_000_000, "crores": 10_000_000,
}


def fmt_number(v: float) -> str:
    """Canonical numeric string: integers without a decimal point, else trimmed."""
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.6f}".rstrip("0").rstrip(".")


def split_numeric_suffix(tok: str) -> str:
    """'5k' -> '5000', '2.5l' -> '250000'; '10th' and '12pm' are kept as-is."""
    m = _SUFFIX_RE.match(tok)
    if not m:
        return tok
    num, suf = m.group(1), m.group(2)
    if suf in _SUFFIX_MULT:
        return fmt_number(float(num) * _SUFFIX_MULT[suf])
    return tok


def is_numeric(tok: str) -> bool:
    return bool(_NUMERIC_RE.match(tok))


def _digit_value(tok: str) -> int | None:
    if tok in UNITS and UNITS[tok] < 10:
        return UNITS[tok]
    if len(tok) == 1 and tok.isdigit():
        return int(tok)
    return None


def _can_start(tokens: list[str], i: int) -> bool:
    t = tokens[i]
    if t in SCALES or t in ("and", "point"):
        return False
    return _can_continue(tokens, i)


def _can_continue(tokens: list[str], i: int) -> bool:
    """Can tokens[i] participate in a number run (given its right context)?"""
    t = tokens[i]
    nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
    if t in UNITS or t in TENS or t in SCALES or is_numeric(t):
        return True
    if t in HINDI:
        return nxt in SCALES or nxt in HINDI
    if t in HINDI_PREFIX:
        return nxt in HINDI or nxt in SCALES or nxt in UNITS or is_numeric(nxt)
    if t in REPEAT:
        return _digit_value(nxt) is not None
    if t == "a":
        return nxt in SCALES
    if t == "point":
        return _digit_value(nxt) is not None or is_numeric(nxt)
    if t == "and":
        return nxt in UNITS or nxt in TENS or is_numeric(nxt)
    return False


def _parse_digits(run: list[str]) -> str | None:
    """Digit-dictation runs: 'nine eight double five' -> '9855'."""
    out: list[str] = []
    rep = 1
    for t in run:
        if t in REPEAT:
            rep = REPEAT[t]
            continue
        d = _digit_value(t)
        if d is None:
            return None
        out.append(str(d) * rep)
        rep = 1
    s = "".join(out)
    return s if len(s) >= 2 else None


def _can_add(current: float, v: float) -> bool:
    """Can v be added to the group being built, or does it start a new juxtaposed group?

    Decided by the last two digits: "eight hundred ninety" + "eight" is additive
    (rem 90 -> unit allowed), "twenty" + "twenty" is not (a year: 2020...).
    """
    if current == 0:
        return True
    rem = current % 100
    if rem == 0:
        return v < 100
    if rem % 10 == 0 and rem >= 20:
        return v < 10
    return False


def _parse_cardinal(run: list[str]) -> str | None:
    total = 0.0
    current = 0.0
    segments: list[str] = []
    prefix: float | None = None
    i = 0
    n = len(run)
    while i < n:
        t = run[i]
        if t == "and":
            i += 1
            continue
        if t == "a":
            current = current or 1.0
            i += 1
            continue
        if t == "point":
            frac = ""
            j = i + 1
            while j < n and _digit_value(run[j]) is not None:
                frac += str(_digit_value(run[j]))
                j += 1
            if frac and current % 1 == 0:
                current = float(f"{fmt_number(current)}.{frac}")
            i = j
            continue
        if t in HINDI_PREFIX:
            prefix = HINDI_PREFIX[t]
            i += 1
            continue
        if t in SCALES:
            scale = SCALES[t]
            if segments:
                current = float("".join(segments) + fmt_number(current))
                segments = []
            if prefix is not None:
                current = (1.0 if current == 0 else current) + prefix
                prefix = None
            if scale == 100:
                current = (current or 1.0) * 100
            else:
                total += (current or 1.0) * scale
                current = 0.0
            i += 1
            continue
        if is_numeric(t):
            v = float(t)
        elif t in UNITS:
            v = float(UNITS[t])
        elif t in TENS:
            v = float(TENS[t])
        elif t in HINDI:
            v = float(HINDI[t])
        else:
            return None
        if prefix is not None:
            v += prefix
            prefix = None
        if _can_add(current, v):
            current += v
        else:
            segments.append(fmt_number(current))
            current = v
        i += 1
    if segments:
        if total:
            return None
        return "".join(segments) + fmt_number(current)
    return fmt_number(total + current)


def collapse_number_words(tokens: list[str]) -> list[str]:
    """Replace maximal runs of number words with a single canonical numeric token."""
    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        if not _can_start(tokens, i):
            out.append(tokens[i])
            i += 1
            continue
        j = i + 1
        while j < n and _can_continue(tokens, j):
            j += 1
        # A run never ends on a connective ("five and" keeps "and" as a word).
        while j > i + 1 and tokens[j - 1] in ("and", "point", "a"):
            j -= 1
        run = tokens[i:j]
        i = j
        if all(is_numeric(t) or t == "and" for t in run):
            # Keep written numerals verbatim: leading zeros matter for OTPs and IDs, and
            # "5000 and 2500" are two figures, not 7500.
            out.extend(run)
            continue
        if len(run) == 1 and run[0] in ("one", "a") or all(t in HINDI_PREFIX for t in run):
            out.extend(run)
            continue
        parsed = _parse_digits(run)
        if parsed is None:
            parsed = _parse_cardinal(run)
        if parsed is None:
            out.extend(run)
        else:
            out.append(parsed)
    return out
