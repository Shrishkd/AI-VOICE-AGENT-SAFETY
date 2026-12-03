"""Checksum-validated PII detection and output redaction (DPDP: data minimisation)."""

from __future__ import annotations

import random

from hypothesis import given, settings
from hypothesis import strategies as st

from vaaniguard.detect.pii import (
    find_pii,
    is_aadhaar,
    is_card,
    is_pan,
    luhn_valid,
    verhoeff_check_digit,
    verhoeff_valid,
)
from vaaniguard.redact import redact
from vaaniguard.text.normalize import normalize


def make_aadhaar(rng: random.Random) -> str:
    payload = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))
    return payload + verhoeff_check_digit(payload)


def make_card(rng: random.Random) -> str:
    body = "4" + "".join(str(rng.randint(0, 9)) for _ in range(14))
    for d in "0123456789":
        if luhn_valid(body + d):
            return body + d
    raise AssertionError


def test_known_vectors():
    assert luhn_valid("4111111111111111")
    assert not luhn_valid("4111111111111112")
    assert verhoeff_valid("2363")            # textbook Verhoeff example (236 -> 3)
    assert verhoeff_check_digit("236") == "3"
    assert is_pan("abcpe1234f")
    assert not is_pan("abcde1234f")          # 4th char must be a valid holder type


@given(st.integers(0, 10**6))
@settings(max_examples=200, deadline=None)
def test_any_single_digit_error_breaks_verhoeff(seed):
    rng = random.Random(seed)
    a = make_aadhaar(rng)
    assert is_aadhaar(a)
    i = rng.randrange(12)
    wrong = str((int(a[i]) + rng.randint(1, 9)) % 10)
    assert not verhoeff_valid(a[:i] + wrong + a[i + 1:])


def test_random_12_digit_numbers_are_rarely_aadhaar():
    # The checksum is what keeps loan numbers / phone numbers from being flagged as PII.
    rng = random.Random(1)
    hits = sum(is_aadhaar(str(rng.randint(2 * 10**11, 10**12 - 1))) for _ in range(5000))
    assert hits / 5000 < 0.15  # ~1/10 by construction, vs 100% for a naive 12-digit regex


def test_spaced_and_spoken_ids_are_found():
    rng = random.Random(7)
    a, c = make_aadhaar(rng), make_card(rng)
    assert find_pii(normalize(f"aadhaar {a[:4]} {a[4:8]} {a[8:]}"))[0][0] == "aadhaar"
    assert find_pii(normalize(f"card {c[:4]}-{c[4:8]}-{c[8:12]}-{c[12:]}"))[0][0] == "card"
    assert not is_card("1234567812345678")
    assert find_pii(normalize("ending with 4 3 2 1")) == []   # masked read-back is fine


@given(st.integers(0, 10**6), st.sampled_from(["aadhaar", "card", "otp", "email", "upi"]))
@settings(max_examples=300, deadline=None)
def test_redaction_never_leaks(seed, kind):
    rng = random.Random(seed)
    secret = {
        "aadhaar": make_aadhaar(rng), "card": make_card(rng),
        "otp": str(rng.randint(100000, 999999)), "email": f"user{seed}@mail.example",
        "upi": f"payer{seed}@okbank",
    }[kind]
    sep = rng.choice([" ", "-", ""])
    shown = secret
    if kind in ("aadhaar", "card") and sep:
        shown = sep.join(secret[i:i + 4] for i in range(0, len(secret), 4))
    text = {"otp": f"your OTP is {shown}"}.get(kind, f"my details are {shown} thanks")
    out = redact(text, ("Ravi Kumar",))
    assert secret not in out.replace(" ", "").replace("-", "")
    if kind in ("aadhaar", "card"):
        assert secret[-4:] in out  # last 4 kept for traceability


def test_names_are_redacted():
    assert "Ravi" not in redact("Ravi Kumar, please pay", ("Ravi Kumar",))
