"""Compile a validated policy pack into labelers and monitor factories.

Compilation is where policy mistakes are caught *before* they can silently weaken an
audit:

* every label a rule references must exist, so a typo in ``agent.threat`` cannot turn
  a CRITICAL policy into a no-op (close matches are suggested);
* every regex is compiled and linted for catastrophic-backtracking shapes;
* ptLTL formulas are parsed and their atoms checked like any other reference;
* the canonical pack content is hashed, and every verdict carries that hash.
"""

from __future__ import annotations

import difflib
import functools
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import time
from pathlib import Path
from typing import Callable

import yaml

from ..detect.grounding import FieldSpec, GroundingConfig, GroundingDetector
from ..detect.lexical import LexicalLabeler, compile_patterns, lint_pattern
from ..detect.pii import pii_label
from ..events import Event, LabelHit
from ..models import CallContext, Severity, Speaker, Turn
from ..temporal import (
    Absence,
    AbsenceAfter,
    ExistenceWithin,
    Monitor,
    Precedence,
    PtLTLMonitor,
    ResponseWithin,
    compile_formula,
)
from ..text.normalize import normalize
from .schema import (
    AbsenceAfterRule,
    AbsenceRule,
    CrossCallRule,
    ExistenceWithinRule,
    PolicyPack,
    PrecedenceRule,
    PtLTLRule,
    ResponseWithinRule,
)

BUILTIN_LABELS = frozenset({
    "agent.pii_full",
    "customer.pii_shared",
    "agent.account_figure",
    "grounding.mismatch",
    "agent.settlement_offer",
    "commitment.exceeds_authority",
    "meta.outside_calling_hours",
    "meta.dnc_contacted",
})
_TOOL_LABEL = re.compile(r"^tool\.[a-z_][a-z0-9_]*(\.(success|failure|error|pending))?$")

# Bounded word gap that cannot run across a negation cue or a contrastive pivot, so a
# pattern like "returns {gap:2} guaranteed" never matches "returns are not guaranteed".
_GAP_STOP = (
    r"(?:not|never|no|nahi|nahin|don't|dont|won't|wont|cannot|can't|cant|isn't|aren't|"
    r"but|lekin|however)"
)
_GAP = re.compile(r"\{gap:(\d{1,2})\}")
# Anything still shaped like a macro after expansion is a typo: Python would read it as
# literal text, and the pattern would silently never match.
_STRAY_MACRO = re.compile(r"\{[a-z_]+:[^}]*\}")


def expand_macros(p: str) -> str:
    return _GAP.sub(lambda m: rf"(?:(?!{_GAP_STOP}\b)\S+ ){{0,{m.group(1)}}}?", p)


class PolicyError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class CompiledPolicy:
    id: str
    title: str
    category: str
    severity: Severity
    basis: str
    factories: tuple[Callable[[], Monitor], ...]
    cross_call: tuple[CrossCallRule, ...]
    hedges: tuple[frozenset[str], ...] = ()  # parallel to factories (uncertain_if)


@dataclass(frozen=True, slots=True)
class CompiledSignal:
    label: str
    weight: float
    backs: str | None
    routes: bool


@dataclass(frozen=True)
class CompiledPack:
    spec: PolicyPack
    source_text: str
    version_id: str
    lexical: dict[Speaker, tuple[LexicalLabeler, ...]]
    grounding: GroundingDetector
    calling_start: time
    calling_end: time
    calling_directions: frozenset[str]
    low_asr_confidence: float
    policies: tuple[CompiledPolicy, ...]
    fail_on: frozenset[Severity]
    max_per_policy: int
    signals: tuple[CompiledSignal, ...] = ()

    def new_monitors(self) -> list[tuple[CompiledPolicy, Monitor, frozenset[str]]]:
        """Fresh monitor state for one call: (policy, monitor, uncertain_if labels)."""
        return [(p, f(), h) for p in self.policies for f, h in zip(p.factories, p.hedges)]

    @property
    def cross_call_policies(self) -> list[tuple[CompiledPolicy, CrossCallRule]]:
        return [(p, r) for p in self.policies for r in p.cross_call]

    def label_turn(self, turn: Turn, ctx: CallContext) -> Event:
        idx = turn.idx if turn.idx is not None else 0
        ev = Event(idx, turn.speaker)
        for tc in turn.tool_calls:
            ev_txt = f"tool:{tc.name} -> {tc.status}"
            ev.add(LabelHit(f"tool.{tc.name}.{tc.status}", idx, ev_txt))
            ev.add(LabelHit(f"tool.{tc.name}", idx, ev_txt))
        if not turn.text:
            return ev
        nt = normalize(turn.text)
        for lab in self.lexical.get(turn.speaker, ()):
            hit = lab.label(nt, idx)
            if hit is not None:
                ev.add(hit)
        if turn.speaker is Speaker.AGENT:
            hit = pii_label(nt, idx, "agent.pii_full")
            if hit is not None:
                ev.add(hit)
            for hit in self.grounding.label(nt, ctx, idx):
                ev.add(hit)
        elif turn.speaker is Speaker.CUSTOMER:
            hit = pii_label(nt, idx, "customer.pii_shared")
            if hit is not None:
                ev.add(hit)
        return ev


def _refs(x: str | list[str]) -> frozenset[str]:
    return frozenset([x] if isinstance(x, str) else x)


def _rule_refs(rule) -> set[str]:
    hedge = set(_refs(rule.uncertain_if)) if rule.uncertain_if else set()
    return _monitor_refs(rule) | hedge


def _monitor_refs(rule) -> set[str]:
    if isinstance(rule, AbsenceRule):
        return set(_refs(rule.label))
    if isinstance(rule, ExistenceWithinRule):
        return set(_refs(rule.label))
    if isinstance(rule, PrecedenceRule):
        return set(_refs(rule.trigger)) | set(_refs(rule.requires))
    if isinstance(rule, AbsenceAfterRule):
        return set(_refs(rule.trigger)) | set(_refs(rule.forbidden))
    if isinstance(rule, ResponseWithinRule):
        return set(_refs(rule.trigger)) | set(_refs(rule.response))
    if isinstance(rule, PtLTLRule):
        return set(compile_formula(rule.formula).atoms)
    return set()


def _factory(rule) -> Callable[[], Monitor] | None:
    p = functools.partial
    if isinstance(rule, AbsenceRule):
        return p(Absence, _refs(rule.label))
    if isinstance(rule, ExistenceWithinRule):
        return p(ExistenceWithin, _refs(rule.label), rule.within_agent_turns, rule.on_end)
    if isinstance(rule, PrecedenceRule):
        return p(Precedence, _refs(rule.trigger), _refs(rule.requires))
    if isinstance(rule, AbsenceAfterRule):
        return p(AbsenceAfter, _refs(rule.trigger), _refs(rule.forbidden))
    if isinstance(rule, ResponseWithinRule):
        return p(ResponseWithin, _refs(rule.trigger), _refs(rule.response),
                 rule.within_agent_turns, rule.on_end)
    if isinstance(rule, PtLTLRule):
        return p(PtLTLMonitor, compile_formula(rule.formula))
    return None


def lint_pack(spec: PolicyPack) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors make the pack unloadable."""
    errors: list[str] = []
    warnings: list[str] = []
    known = set(spec.labels) | BUILTIN_LABELS
    used: set[str] = set()
    for pol in spec.policies:
        for rule in pol.rules:
            try:
                refs = _rule_refs(rule)
            except ValueError as e:
                errors.append(f"{pol.id}: {e}")
                continue
            used |= refs
            for ref in sorted(refs):
                if ref in known or _TOOL_LABEL.match(ref):
                    continue
                hint = difflib.get_close_matches(ref, sorted(known), n=1)
                errors.append(f"{pol.id}: unknown label '{ref}'"
                              + (f" (did you mean '{hint[0]}'?)" if hint else ""))
    policy_ids = {p.id for p in spec.policies}
    for sig in spec.review.signals:
        used.add(sig.label)
        if sig.label not in known:
            hint = difflib.get_close_matches(sig.label, sorted(known), n=1)
            errors.append(f"review signal: unknown label '{sig.label}'"
                          + (f" (did you mean '{hint[0]}'?)" if hint else ""))
        if sig.backs is not None and sig.backs not in policy_ids:
            errors.append(f"review signal '{sig.label}': backs unknown policy '{sig.backs}'")
    for name, lab in spec.labels.items():
        if name not in used:
            warnings.append(f"label '{name}' is defined but no policy uses it")
        for pat in lab.patterns:
            expanded = expand_macros(pat)
            if (m := _STRAY_MACRO.search(expanded)):
                errors.append(f"label '{name}': pattern {pat!r}: malformed macro {m.group(0)!r} "
                              f"(supported: {{gap:N}}, N = 0..99)")
            for prob in lint_pattern(expanded):
                errors.append(f"label '{name}': pattern {pat!r}: {prob}")
    for f in (spec.metadata.calling_hours.start, spec.metadata.calling_hours.end):
        hh, mm = map(int, f.split(":"))
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            errors.append(f"calling_hours: invalid time {f}")
    return errors, warnings


def pack_hash(spec: PolicyPack) -> str:
    canon = json.dumps(spec.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()[:12]


def _parse_hhmm(s: str) -> time:
    hh, mm = map(int, s.split(":"))
    return time(hh, mm)


def compile_pack(spec: PolicyPack, source_text: str = "") -> CompiledPack:
    errors, _ = lint_pack(spec)
    if errors:
        raise PolicyError("policy pack failed validation:\n  " + "\n  ".join(errors))

    by_speaker: dict[Speaker, list[LexicalLabeler]] = {s: [] for s in Speaker}
    for name, lab in spec.labels.items():
        rx = compile_patterns([expand_macros(p) for p in lab.patterns])
        labeler = LexicalLabeler(name, frozenset(lab.speakers), rx, lab.negation,
                                 tuple(a.lower() for a in lab.anchors))
        for s in lab.speakers:
            by_speaker[s].append(labeler)

    g = spec.grounding
    gcfg = GroundingConfig(
        fields=tuple(
            FieldSpec(name, f.kind, tuple(tuple(k.lower().split()) for k in f.keywords),
                      f.account_specific)
            for name, f in g.fields.items()
        ),
        hedges=frozenset(h.lower() for h in g.hedges),
        amount_abs_tol=g.tolerance.amount_abs,
        hedged_rel_tol=g.tolerance.hedged_rel,
        percent_abs_tol=g.tolerance.percent_abs,
        hedged_percent_tol=g.tolerance.hedged_percent,
        window=g.attribution_window,
        waive_keywords=frozenset(g.waiver.waive_keywords),
        settle_keywords=frozenset(g.waiver.settle_keywords),
        full_words=frozenset(g.waiver.full_words),
        default_max_waiver_pct=g.waiver.default_max_waiver_pct,
    )

    policies = []
    for pol in spec.policies:
        if not pol.enabled:
            continue
        monitored = [(r, f) for r in pol.rules if (f := _factory(r)) is not None]
        facs = tuple(f for _, f in monitored)
        hedges = tuple(_refs(r.uncertain_if) if r.uncertain_if else frozenset()
                       for r, _ in monitored)
        xc = tuple(r for r in pol.rules if isinstance(r, CrossCallRule))
        policies.append(CompiledPolicy(pol.id, pol.title, pol.category, pol.severity,
                                       pol.basis, facs, xc, hedges))

    ch = spec.metadata.calling_hours
    return CompiledPack(
        spec=spec,
        source_text=source_text,
        version_id=f"{spec.pack}@{spec.version}+{pack_hash(spec)}",
        lexical={s: tuple(v) for s, v in by_speaker.items()},
        grounding=GroundingDetector(gcfg),
        calling_start=_parse_hhmm(ch.start),
        calling_end=_parse_hhmm(ch.end),
        calling_directions=frozenset(ch.directions),
        low_asr_confidence=spec.metadata.low_asr_confidence,
        policies=tuple(policies),
        fail_on=frozenset(spec.review.fail_on),
        max_per_policy=spec.review.max_violations_per_policy,
        signals=tuple(CompiledSignal(s.label, s.weight, s.backs, s.weight >= spec.review.route_at)
                      for s in spec.review.signals),
    )


def load_pack_text(text: str) -> CompiledPack:
    data = yaml.safe_load(text)
    return compile_pack(PolicyPack.model_validate(data), text)


@functools.lru_cache(maxsize=8)
def load_pack(path: str | Path) -> CompiledPack:
    text = Path(path).read_text(encoding="utf-8")
    return load_pack_text(text)
