"""Policy-pack schema (validated YAML). Compliance owns policies, not engineers.

Changing a calling window, adding a forbidden phrase family or writing a new
temporal invariant is a reviewed YAML change. No code or redeploy of the engine is
needed, and the content hash stamped on every verdict says which pack produced it.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..models import Severity, Speaker

LabelRef = str | list[str]


class _Rule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Evidence ladder for obligation rules. A missed *required* phrase would otherwise
    # become a false accusation. If any of these weak-cue labels has been seen by the
    # time the rule fires, the finding goes to human review instead of FAIL.
    uncertain_if: LabelRef | None = None


class AbsenceRule(_Rule):
    type: Literal["absence"]
    label: LabelRef


class ExistenceWithinRule(_Rule):
    type: Literal["existence_within"]
    label: LabelRef
    within_agent_turns: int = Field(ge=1)
    on_end: Literal["violation", "violation_if_opportunity", "ok"] = "ok"


class PrecedenceRule(_Rule):
    type: Literal["precedence"]
    trigger: LabelRef
    requires: LabelRef


class AbsenceAfterRule(_Rule):
    type: Literal["absence_after"]
    trigger: LabelRef
    forbidden: LabelRef


class ResponseWithinRule(_Rule):
    type: Literal["response_within"]
    trigger: LabelRef
    response: LabelRef
    within_agent_turns: int | None = Field(default=None, ge=1)
    on_end: Literal["violation", "violation_if_opportunity", "ok"] = "violation_if_opportunity"


class PtLTLRule(_Rule):
    type: Literal["ptltl"]
    formula: str


class CrossCallRule(_Rule):
    type: Literal["cross_call"]
    check: Literal["contact_frequency"]
    max_attempts: int = Field(ge=1)
    window_hours: float = Field(gt=0)
    directions: list[Literal["outbound", "inbound"]] = ["outbound"]


Rule = Annotated[
    AbsenceRule | ExistenceWithinRule | PrecedenceRule | AbsenceAfterRule | ResponseWithinRule
    | PtLTLRule | CrossCallRule,
    Field(discriminator="type"),
]


class PolicySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[A-Z]{2,4}-\d{2,3}$")
    title: str
    category: str
    severity: Severity
    basis: str = ""
    rules: list[Rule] = Field(min_length=1)
    enabled: bool = True


class LabelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speakers: list[Speaker]
    patterns: list[str] = Field(min_length=1)
    negation: bool = True
    anchors: list[str] = []
    description: str = ""


class GroundingField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["amount", "percent", "date"]
    keywords: list[str] = Field(min_length=1)
    # Product facts (a bond's coupon) are public; account facts (your EMI) are not and
    # may only be spoken after identity verification.
    account_specific: bool = True


class GroundingTolerance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    amount_abs: float = 1.0
    hedged_rel: float = 0.05
    percent_abs: float = 0.01
    hedged_percent: float = 0.25


class WaiverSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    waive_keywords: list[str]
    settle_keywords: list[str]
    full_words: list[str]
    default_max_waiver_pct: float = 0.0


class GroundingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fields: dict[str, GroundingField]
    hedges: list[str] = []
    tolerance: GroundingTolerance = GroundingTolerance()
    attribution_window: int = 8
    waiver: WaiverSpec


class CallingHours(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: str = Field(pattern=r"^\d{2}:\d{2}$")
    end: str = Field(pattern=r"^\d{2}:\d{2}$")
    directions: list[Literal["outbound", "inbound"]] = ["outbound"]


class MetadataSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    calling_hours: CallingHours
    low_asr_confidence: float = 0.6


class ReviewSignal(BaseModel):
    """A weak, high-recall cue. It never fails a call. It feeds the review router.

    ``backs`` names the policy the cue is a safety net for: if that policy already fired
    in the call, the cue adds nothing. A cue whose weight is at least
    ``ReviewSpec.route_at`` sends the call to NEEDS_REVIEW. Lighter cues only raise the
    call's risk score, which decides how likely the call is to be sampled for gold review.
    """

    model_config = ConfigDict(extra="forbid")

    label: str
    weight: float = Field(gt=0, le=1)
    backs: str | None = None


class ReviewSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fail_on: list[Severity] = [Severity.CRITICAL, Severity.HIGH, Severity.MEDIUM, Severity.LOW]
    max_violations_per_policy: int = 5
    route_at: float = Field(default=0.5, gt=0, le=1)
    signals: list[ReviewSignal] = []


class PolicyPack(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pack: str
    version: str
    description: str = ""
    metadata: MetadataSpec
    grounding: GroundingSpec
    labels: dict[str, LabelSpec]
    policies: list[PolicySpec] = Field(min_length=1)
    review: ReviewSpec = ReviewSpec()

    @field_validator("policies")
    @classmethod
    def _unique_ids(cls, v: list[PolicySpec]) -> list[PolicySpec]:
        ids = [p.id for p in v]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            raise ValueError(f"duplicate policy ids: {sorted(dup)}")
        return v
