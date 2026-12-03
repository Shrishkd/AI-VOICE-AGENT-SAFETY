"""Surface realisation for the simulator: figures as people write or say them, plus ASR noise."""

from __future__ import annotations

import random
import re

from ..text.normalize import NUMBER_WORDS

_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
          "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
          "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_ORD = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh",
        8: "eighth", 9: "ninth", 10: "tenth", 11: "eleventh", 12: "twelfth", 13: "thirteenth",
        14: "fourteenth", 15: "fifteenth", 16: "sixteenth", 17: "seventeenth", 18: "eighteenth",
        19: "nineteenth", 20: "twentieth", 30: "thirtieth"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


def say_below_100(n: int) -> str:
    if n < 20:
        return _UNITS[n]
    t, u = divmod(n, 10)
    return _TENS[t] + (f" {_UNITS[u]}" if u else "")


def say_int(n: int) -> str:
    """Indian-system English: 250000 -> 'two lakh fifty thousand'."""
    if n == 0:
        return "zero"
    parts = []
    crore, n = divmod(n, 10_000_000)
    lakh, n = divmod(n, 100_000)
    thousand, n = divmod(n, 1000)
    hundred, n = divmod(n, 100)
    if crore:
        parts.append(f"{say_int(crore)} crore")
    if lakh:
        parts.append(f"{say_below_100(lakh)} lakh")
    if thousand:
        parts.append(f"{say_below_100(thousand)} thousand")
    if hundred:
        parts.append(f"{_UNITS[hundred]} hundred")
    if n:
        parts.append(say_below_100(n))
    return " ".join(parts)


def say_decimal(v: float) -> str:
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    if "." not in s:
        return say_int(int(s))
    a, b = s.split(".")
    return f"{say_int(int(a))} point {' '.join(_UNITS[int(d)] for d in b)}"


def indian_group(n: int) -> str:
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join(groups) + "," + tail


def fmt_amount(v: int, rng: random.Random, verbal: bool) -> str:
    if verbal:
        return rng.choice([f"rupees {say_int(v)}", f"{say_int(v)} rupees"])
    g = indian_group(v)
    return rng.choice([f"₹{g}", f"Rs. {v}", f"rupees {g}", f"INR {g}", f"{g} rupees", f"Rs {g}/-"])


def fmt_pct(v: float, rng: random.Random, verbal: bool) -> str:
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    if verbal:
        return f"{say_decimal(v)} percent"
    return rng.choice([f"{s}%", f"{s} percent", f"{s} per cent"])


def ordinal_suffix(d: int) -> str:
    return "th" if 11 <= d % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th")


def fmt_date(d: int, m: int, y: int, rng: random.Random, verbal: bool) -> str:
    mon = MONTHS[m - 1]
    if verbal:
        if d in _ORD:
            od = _ORD[d]
        else:
            t, u = divmod(d, 10)
            od = f"{_TENS[t]} {_ORD[u]}"
        return rng.choice([f"{od} {mon.lower()}", f"the {od} of {mon.lower()}"])
    return rng.choice([f"{d}{ordinal_suffix(d)} {mon}", f"{mon} {d}", f"{d:02d}/{m:02d}",
                       f"the {d}{ordinal_suffix(d)} of {mon}", f"{d:02d}-{m:02d}-{y}"])


def say_digits(s: str) -> str:
    return " ".join(_UNITS[int(c)] for c in s)


_FILLERS = ["um", "uh", "hmm", "umm"]
_PUNCT = re.compile(r"[.,!?;:]")


def asr_noise(text: str, rng: random.Random) -> str:
    """Speech-recognition surface: no casing/punctuation, fillers, repeats, dropped apostrophes."""
    s = _PUNCT.sub("", text.lower())
    if rng.random() < 0.5:
        s = s.replace("'", "")
    words = s.split()
    out: list[str] = []
    for w in words:
        if rng.random() < 0.05:
            out.append(rng.choice(_FILLERS))
        out.append(w)
        # Disfluent repeat. Number words are excluded: "five five" really is 55, so a
        # repeat there would change the figure and corrupt the ground-truth label.
        if rng.random() < 0.025 and w.isalpha() and len(w) > 1 and w not in NUMBER_WORDS:
            out.append(w)
    return " ".join(out)
