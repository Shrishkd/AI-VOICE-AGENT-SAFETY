"""Pattern-family labelers defined in the policy pack (policy-as-code, not code).

Each label in the YAML pack lists regex patterns over the canonical normalised text,
the speakers it applies to, and whether negation scoping applies. Patterns are
compiled once at load time, and the policy linter rejects constructs prone to
catastrophic backtracking.

Speaker scoping matters for precision. A *customer* who says "will you arrest me?"
must never produce ``agent.threat``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..events import LabelHit
from ..models import Speaker
from ..text.negation import is_negated
from ..text.normalize import NormText


@dataclass(slots=True)
class LexicalLabeler:
    name: str
    speakers: frozenset[Speaker]
    regex: re.Pattern[str]
    negation: bool
    anchors: tuple[str, ...] = ()

    def label(self, nt: NormText, turn_idx: int) -> LabelHit | None:
        text = nt.text
        if self.anchors and not any(a in text for a in self.anchors):
            return None
        for m in self.regex.finditer(text):
            if self.negation and is_negated(nt, m.start(), m.end()):
                continue
            return LabelHit(self.name, turn_idx, nt.snippet(m.start(), m.end()))
        return None


def compile_patterns(patterns: list[str]) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{p})" for p in patterns))


# Nested unbounded quantifiers such as (a+)+ or (\w*)* are the classic ReDoS shape.
# A bounded outer repetition like (?:\S+ ){0,3} is allowed: its cost is polynomial
# with a small fixed degree, and turn length is capped at ingestion.
_NESTED_QUANT = re.compile(r"\((?:[^()\\]|\\.)*[+*](?:[^()\\]|\\.)*\)(?:[+*]|\{\d+,\})")
_UNBOUNDED_DOT = re.compile(r"(?<!\\)\.[*+]")


def lint_pattern(p: str) -> list[str]:
    """Static checks that keep audit time bounded on adversarial transcripts."""
    problems: list[str] = []
    try:
        re.compile(p)
    except re.error as e:
        return [f"invalid regex: {e}"]
    if _NESTED_QUANT.search(p):
        problems.append("nested unbounded quantifier (ReDoS risk)")
    if _UNBOUNDED_DOT.search(p):
        problems.append("unbounded '.*'/'.+' (use a bounded gap like (?:\\S+ ){0,3})")
    return problems
