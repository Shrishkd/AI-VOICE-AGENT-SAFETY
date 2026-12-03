"""Policy-as-code: compile-time validation catches mistakes before they weaken an audit."""

from __future__ import annotations

import re

import pytest
import yaml

from vaaniguard.detect.lexical import lint_pattern
from vaaniguard.policy import PolicyError, lint_pack, load_pack_text
from vaaniguard.policy.compiler import expand_macros
from vaaniguard.policy.schema import PolicyPack


def mutate(pack_text: str, fn) -> str:
    data = yaml.safe_load(pack_text)
    fn(data)
    return yaml.safe_dump(data, allow_unicode=True, sort_keys=False)


def test_shipped_pack_is_clean(pack_text):
    errors, warnings = lint_pack(PolicyPack.model_validate(yaml.safe_load(pack_text)))
    assert errors == [] and warnings == []
    assert len(load_pack_text(pack_text).policies) == 22


def test_typo_in_label_is_rejected_with_suggestion(pack_text):
    def typo(d):
        d["policies"][8]["rules"][0]["label"] = "agent.thraet"
    with pytest.raises(PolicyError, match=r"unknown label 'agent.thraet' \(did you mean 'agent.threat'"):
        load_pack_text(mutate(pack_text, typo))


def test_bad_formula_is_rejected(pack_text):
    def bad(d):
        d["policies"][-1]["rules"][0]["formula"] = "G(tool.send_payment_link -> (customer.dispute"
    with pytest.raises(PolicyError):
        load_pack_text(mutate(pack_text, bad))


def test_unknown_signal_policy_and_hedge_label(pack_text):
    def bad(d):
        d["review"]["signals"][0]["backs"] = "VA-99"
        d["policies"][0]["rules"][0]["uncertain_if"] = "cue.nope"
    with pytest.raises(PolicyError) as e:
        load_pack_text(mutate(pack_text, bad))
    assert "VA-99" in str(e.value) and "cue.nope" in str(e.value)


def test_duplicate_policy_ids_rejected(pack_text):
    def dup(d):
        d["policies"][1]["id"] = d["policies"][0]["id"]
    with pytest.raises(ValueError, match="duplicate policy ids"):
        load_pack_text(mutate(pack_text, dup))


@pytest.mark.parametrize("pattern, bad", [
    (r"(a+)+b", True),
    (r"(?:\w+\s?)*$", True),
    (r"\bpolice.*come\b", True),          # unbounded wildcard
    (r"\bpolice (?:\S+ ){0,3}come\b", False),
    (r"\b(?:otp|pin)\b", False),
])
def test_redos_lint(pattern, bad):
    assert bool(lint_pattern(pattern)) is bad


def test_gap_macro_cannot_cross_negation():
    rx = re.compile(expand_macros(r"\breturns {gap:2}guaranteed\b"))
    assert rx.search("returns are guaranteed")
    assert rx.search("returns are fully guaranteed")
    assert not rx.search("returns are not guaranteed")
    assert not rx.search("returns are never ever guaranteed")


def test_two_digit_gap_macro_expands():
    rx = re.compile(expand_macros(r"\bcode\b {gap:10}read it\b"))
    assert rx.search("you will get a six digit code by sms in a moment ; please read it out")
    assert "{gap" not in expand_macros(r"a {gap:12}b")


@pytest.mark.parametrize("macro", ["{gap:x}", "{gapp:2}", "{gap:100}"])
def test_malformed_macro_is_a_lint_error(pack_text, macro):
    # Regression: "{gap:10}" was once left unexpanded. Python reads it as literal text,
    # so the pattern could never match, and nothing said so.
    def add(d):
        d["labels"]["agent.threat"]["patterns"].append(rf"\bpolice {macro}come\b")
    with pytest.raises(PolicyError, match="malformed macro"):
        load_pack_text(mutate(pack_text, add))


def test_version_hash_tracks_content(pack_text):
    a = load_pack_text(pack_text).version_id
    assert load_pack_text(pack_text).version_id == a  # stable
    b = load_pack_text(mutate(pack_text, lambda d: d["review"].update(route_at=0.55))).version_id
    assert a != b and a.split("+")[0] == b.split("+")[0]


def test_disabled_policy_is_not_monitored(pack_text):
    def off(d):
        d["policies"][8]["enabled"] = False  # VA-09
    p = load_pack_text(mutate(pack_text, off))
    assert "VA-09" not in {x.id for x in p.policies}


@pytest.mark.parametrize("cmd", ["replay", "audit"])
def test_cli_rejects_broken_pack_cleanly(pack_text, tmp_path, capsys, cmd):
    # A live edit to the YAML that breaks it must stop the run with one readable line
    # (exit 2), never a traceback halfway through a batch.
    from pathlib import Path

    from vaaniguard.cli import main

    def typo(d):
        d["policies"][8]["rules"][0]["label"] = "agent.thraet"
    bad = tmp_path / "bad.yaml"
    bad.write_text(mutate(pack_text, typo), encoding="utf-8")
    call = Path(__file__).resolve().parents[1] / "data" / "sample" / "transcripts" / "violating_call.txt"
    args = [cmd, str(call), "--pack", str(bad)] + (["--out", str(tmp_path / "o")] if cmd == "audit" else [])
    assert main(args) == 2
    err = capsys.readouterr().err
    assert "invalid policy pack" in err and "agent.thraet" in err and "Traceback" not in err
