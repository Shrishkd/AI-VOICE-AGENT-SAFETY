"""ASR-aware normalisation into a canonical token view.

Every detector matches against ``NormText.text``: lower-case, single-spaced tokens
with figures as digits, currency as ``₹`` and percent as ``%``. Punctuation is not
kept in the text, because ASR output often has none and patterns must not depend
on it. Instead each clause boundary is recorded in ``breaks`` so that negation
scope can still stop at a boundary when one is present.

Normalisation is pure and deterministic, so results are memoised. Voice agents
repeat scripted lines (greetings, disclosures) across thousands of calls, which
gives a high cache hit rate in batch audits.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache

from .numbers import HINDI, REPEAT, SCALES, TENS, UNITS, collapse_number_words, split_numeric_suffix

NUMBER_WORDS = frozenset(UNITS) | frozenset(TENS) | frozenset(HINDI) | frozenset(SCALES) | frozenset(
    REPEAT
)

MONTHS = [
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
]

_ZERO_WIDTH = re.compile("[​-‏⁠﻿]")
_DATE3 = re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})\b")
_DATE2 = re.compile(r"\b(\d{1,2})/(\d{1,2})\b")
_CURRENCY = re.compile(
    r"₹|\brs\b\.?|\binr\b|\brupees?\b|\brupaye\b|\brupaiye\b|\brupay\b|\brupiya\b|\brupiye\b"
)
_PERCENT = re.compile(r"%|\bper\s?cent\b|\bpratishat\b")
# A decimal may carry an Indian magnitude suffix glued on: "2.5l", "1.2cr", "7.5k".
_TOKEN = re.compile(
    r"[₹%]|[0-9a-zऀ-ॿ]+(?:'[a-z]+)?(?:[.,][0-9]+)*(?:(?<=\d)(?:lakhs?|lacs?|crores?|cr|k|l)\b)?"
    r"|[.?!;:,|]"
)
_GROUPED_NUM = re.compile(r"^\d+(?:,\d+)+(?:\.\d+)?$")

FILLERS = frozenset({"um", "umm", "uh", "uhh", "uhm", "hmm", "hm", "er", "erm", "ah", "ahh",
                     "mm", "mmm"})

# Contractions are expanded so that policy patterns and negation cues only need one
# canonical form. ASR often drops apostrophes, so the bare forms are mapped as well
# when unambiguous ("ill", "well", "id" and "wed" are real words and are excluded).
_CONTRACTIONS = {
    "won't": "will not", "wont": "will not", "can't": "can not", "cant": "can not",
    "cannot": "can not", "shan't": "shall not", "ain't": "is not",
    "let's": "let us", "i'm": "i am", "im": "i am",
}
_PRONOUN_S = ("it", "that", "what", "there", "here", "he", "she", "who", "where", "how")
for _p in _PRONOUN_S:
    _CONTRACTIONS[f"{_p}'s"] = f"{_p} is"
for _base in ("do", "does", "did", "is", "are", "was", "were", "has", "have", "had", "should",
              "would", "could", "must", "need", "might"):
    _CONTRACTIONS[f"{_base}n't"] = f"{_base} not"
    _CONTRACTIONS[f"{_base}nt"] = f"{_base} not"
for _subj, _bare in (("i", False), ("you", True), ("we", False), ("they", True), ("he", False),
                     ("she", False), ("it", False)):
    _CONTRACTIONS[f"{_subj}'ll"] = f"{_subj} will"
    _CONTRACTIONS[f"{_subj}'ve"] = f"{_subj} have"
    _CONTRACTIONS[f"{_subj}'d"] = f"{_subj} would"
    if _bare:
        _CONTRACTIONS[f"{_subj}ll"] = f"{_subj} will"
for _subj in ("you", "we", "they"):
    _CONTRACTIONS[f"{_subj}'re"] = f"{_subj} are"
_CONTRACTIONS.update({"youre": "you are", "theyre": "they are", "ive": "i have",
                      "youve": "you have", "weve": "we have", "isnt": "is not"})
_CONTRACTION_RE = re.compile(
    r"(?<![\w'])(" + "|".join(re.escape(k) for k in sorted(_CONTRACTIONS, key=len, reverse=True))
    + r")(?![\w'])"
)
BREAK_TOKENS = frozenset(".?!;:,|")


@dataclass(frozen=True, slots=True)
class NormText:
    text: str
    tokens: tuple[str, ...]
    starts: tuple[int, ...]
    breaks: frozenset[int]

    def tok_at(self, char_pos: int) -> int:
        """Index of the token containing (or immediately preceding) ``char_pos``."""
        return max(0, bisect_right(self.starts, char_pos) - 1)

    def snippet(self, start: int, end: int, context: int = 48) -> str:
        lo = max(0, start - context)
        hi = min(len(self.text), end + context)
        pre = "…" if lo > 0 else ""
        post = "…" if hi < len(self.text) else ""
        return f"{pre}{self.text[lo:start]}[{self.text[start:end]}]{self.text[end:hi]}{post}"


def _date_sub3(m: re.Match[str]) -> str:
    d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
    if 1 <= d <= 31 and 1 <= mo <= 12:
        year = y if len(y) == 4 else f"20{y}"
        return f"{d} {MONTHS[mo - 1]} {year}"
    return m.group(0)


def _date_sub2(m: re.Match[str]) -> str:
    # Indian convention: dd/mm.
    d, mo = int(m.group(1)), int(m.group(2))
    if 1 <= d <= 31 and 1 <= mo <= 12:
        return f"{d} {MONTHS[mo - 1]}"
    return m.group(0)


def _prepare(raw: str) -> str:
    s = unicodedata.normalize("NFKC", raw)
    s = _ZERO_WIDTH.sub("", s)
    s = s.replace("’", "'").replace("‘", "'").replace("`", "'")
    s = s.lower()
    s = _CONTRACTION_RE.sub(lambda m: _CONTRACTIONS[m.group(1)], s)
    s = _DATE3.sub(_date_sub3, s)
    s = _DATE2.sub(_date_sub2, s)
    s = _CURRENCY.sub(" ₹ ", s)
    s = _PERCENT.sub(" % ", s)
    s = s.replace("/-", " ")
    return s


@lru_cache(maxsize=131_072)
def normalize(raw: str) -> NormText:
    s = _prepare(raw)
    segments: list[list[str]] = [[]]
    for m in _TOKEN.finditer(s):
        tok = m.group(0)
        if tok in BREAK_TOKENS:
            if segments[-1]:
                segments.append([])
            continue
        if _GROUPED_NUM.match(tok):
            tok = tok.replace(",", "")
        elif "," in tok:
            # "yes,5" style glue: split on comma, keep both parts.
            parts = [p for p in tok.split(",") if p]
            segments[-1].extend(parts)
            continue
        tok = split_numeric_suffix(tok)
        if tok in FILLERS:
            continue
        cur = segments[-1]
        # Disfluency repair: "i i am" -> "i am". Number words are exempt: "five five"
        # is a dictated "55" and "twenty twenty six" is the year 2026.
        if cur and cur[-1] == tok and tok.isalpha() and tok not in NUMBER_WORDS:
            continue
        cur.append(tok)

    tokens: list[str] = []
    breaks: set[int] = set()
    for seg in segments:
        if not seg:
            continue
        if tokens:
            breaks.add(len(tokens))
        tokens.extend(collapse_number_words(seg))

    starts: list[int] = []
    pos = 0
    for t in tokens:
        starts.append(pos)
        pos += len(t) + 1
    return NormText(" ".join(tokens), tuple(tokens), tuple(starts), frozenset(breaks))


def cache_info() -> str:
    ci = normalize.cache_info()
    total = ci.hits + ci.misses
    rate = ci.hits / total if total else 0.0
    return f"normalise cache: {ci.hits}/{total} hits ({rate:.1%})"
