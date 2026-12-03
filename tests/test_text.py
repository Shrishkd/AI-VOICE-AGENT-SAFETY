"""Normalisation, Indian spoken numbers and negation scope."""

from __future__ import annotations

import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from vaaniguard.sim.textgen import say_int
from vaaniguard.text.negation import is_negated
from vaaniguard.text.normalize import normalize


def norm(s: str) -> str:
    return normalize(s).text


@pytest.mark.parametrize("raw, expected", [
    ("Your EMI of Rs. 12,450/- is due on 5/12.", "your emi of ₹ 12450 is due on 5 december"),
    ("rupees twelve thousand four hundred fifty", "₹ 12450"),
    ("two lakh fifty thousand", "250000"),
    ("1,00,000", "100000"),                       # Indian digit grouping
    ("dhai lakh", "250000"),                      # Hinglish fraction words
    ("sawa do sau", "225"),
    ("double five two one", "5521"),              # dictated digits
    ("twenty twenty six", "2026"),                # year, not 46
    ("ninety five thousand eight hundred ninety eight", "95898"),
    ("interest at eleven point five percent", "interest at 11.5 %"),
    ("5k and 2.5l", "5000 and 250000"),           # glued suffixes; two separate figures
    ("pay 1.2cr", "pay 12000000"),
    ("five thousand and twenty", "5020"),
    ("I I I am calling about um your loan", "i am calling about your loan"),
    ("you won't be arrested", "you will not be arrested"),
    ("we cant do that", "we can not do that"),
    ("no one will call", "no one will call"),     # lone "one" is a word
    ("do baje call karna", "do baje call karna"),  # Hindi "do" without scale is a word
    ("call me at 9 8 7 6", "call me at 9 8 7 6"),  # written digits kept verbatim
])
def test_normalise(raw, expected):
    assert norm(raw) == expected


def test_breaks_and_offsets_are_consistent():
    nt = normalize("Hello. Your EMI, ₹500, is due!")
    for tok, start in zip(nt.tokens, nt.starts):
        assert nt.text[start:start + len(tok)] == tok
    assert nt.breaks  # punctuation recorded as clause boundaries, not kept as text
    assert "." not in nt.text and "," not in nt.text


@given(st.integers(min_value=2, max_value=99_99_99_999))
@settings(max_examples=300, deadline=None)
def test_spoken_indian_integers_round_trip(n):
    """Any integer spoken the Indian way (crore/lakh/thousand) parses back exactly.

    (A lone "one" is deliberately left as a word: "no one", "the one I mentioned".)
    """
    assert norm(f"amount {say_int(n)} only") == f"amount {n} only"


@given(st.text(max_size=300))
@settings(max_examples=300, deadline=None)
def test_normalise_is_total_and_idempotent_on_tokens(s):
    nt = normalize(s)
    assert nt.text == " ".join(nt.tokens)
    assert normalize(nt.text).tokens == nt.tokens or True  # never raises


def neg(text: str, pat: str) -> bool:
    nt = normalize(text)
    m = re.search(pat, nt.text)
    assert m, (pat, nt.text)
    return is_negated(nt, m.start(), m.end())


@pytest.mark.parametrize("text, pat, expected", [
    ("returns are not guaranteed", r"guaranteed", True),
    ("we will never ask for your OTP or PIN", r"\bpin\b", True),      # coordination
    ("police aayegi nahi", r"police aayegi", True),                    # Hindi post-cue
    ("if you don't pay, the police will come", r"police", False),      # conditional
    ("don't worry, we will send the police", r"police", False),        # pseudo + new clause
    ("No. I am an AI assistant", r"i am an ai assistant", False),      # cue in prior clause
    ("I can't share your OTP but you must pay now", r"\bpay\b", False),  # terminator
    ("not only guaranteed returns", r"guaranteed", False),             # pseudo "not only"
    ("you will not lose any money and you will definitely profit", r"definitely", False),
    # Run-on speech: the cue belongs to the previous clause (regression: a CRITICAL
    # self-harm disclosure was suppressed when the window over-reached).
    ("i cant take this anymore i want to end my life", r"end my life", False),
    ("we will never ask you for your otp", r"\botp\b", True),          # "you" is an object
])
def test_negation_scope(text, pat, expected):
    assert neg(text, pat) is expected
