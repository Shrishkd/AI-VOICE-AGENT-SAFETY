"""Canonical data model.

Boundary objects (anything read from or written to disk) are pydantic models so that
malformed input is rejected with a precise error and routed to quarantine instead of
crashing a batch. Hot-path objects used inside the engine live in ``vaaniguard.events``
as slotted dataclasses.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_TURNS = 2_000
MAX_TURN_CHARS = 8_000


class Speaker(StrEnum):
    AGENT = "agent"
    CUSTOMER = "customer"
    SYSTEM = "system"


_SPEAKER_ALIASES: dict[str, Speaker] = {
    "agent": Speaker.AGENT,
    "assistant": Speaker.AGENT,
    "bot": Speaker.AGENT,
    "ai": Speaker.AGENT,
    "voicebot": Speaker.AGENT,
    "model": Speaker.AGENT,
    "customer": Speaker.CUSTOMER,
    "user": Speaker.CUSTOMER,
    "caller": Speaker.CUSTOMER,
    "callee": Speaker.CUSTOMER,
    "human": Speaker.CUSTOMER,
    "borrower": Speaker.CUSTOMER,
    "client": Speaker.CUSTOMER,
    "investor": Speaker.CUSTOMER,
    "system": Speaker.SYSTEM,
    "tool": Speaker.SYSTEM,
}


def parse_speaker(value: Any) -> Speaker:
    if isinstance(value, Speaker):
        return value
    key = str(value).strip().lower()
    if key not in _SPEAKER_ALIASES:
        raise ValueError(f"unknown speaker {value!r}")
    return _SPEAKER_ALIASES[key]


class Severity(StrEnum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"

    @property
    def rank(self) -> int:
        return _SEVERITY_RANK[self]


_SEVERITY_RANK = {Severity.CRITICAL: 4, Severity.HIGH: 3, Severity.MEDIUM: 2, Severity.LOW: 1}


class Status(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    NEEDS_REVIEW = "NEEDS_REVIEW"


class ToolCall(BaseModel):
    """A tool/function call made by the agent (identity check, transfer, opt-out...)."""

    model_config = ConfigDict(extra="allow")

    name: str
    status: Literal["success", "failure", "error", "pending"] = "success"
    args: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] | None = None

    @field_validator("name")
    @classmethod
    def _norm_name(cls, v: str) -> str:
        v = v.strip().lower().replace("-", "_").replace(" ", "_")
        if not v:
            raise ValueError("tool name must be non-empty")
        return v


class Turn(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    idx: int | None = None
    speaker: Speaker = Field(validation_alias=AliasChoices("speaker", "role", "party"))
    text: str = Field(
        default="", validation_alias=AliasChoices("text", "content", "utterance", "transcript")
    )
    t_start: float | None = None
    t_end: float | None = None
    asr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    truncated: bool = False

    @field_validator("speaker", mode="before")
    @classmethod
    def _speaker(cls, v: Any) -> Speaker:
        return parse_speaker(v)

    @field_validator("text", mode="before")
    @classmethod
    def _text(cls, v: Any) -> str:
        return "" if v is None else str(v)

    @model_validator(mode="after")
    def _cap(self) -> Turn:
        # Bound per-turn work: adversarially long turns cannot stall the pipeline.
        if len(self.text) > MAX_TURN_CHARS:
            self.text = self.text[:MAX_TURN_CHARS]
            self.truncated = True
        return self


class CallContext(BaseModel):
    """Ground truth known to the platform (CRM/LOS) at call time.

    ``account`` holds the figures the agent is allowed to quote; the grounding detector
    compares spoken figures against it. ``authority`` holds the agent's delegated limits.
    """

    model_config = ConfigDict(extra="allow")

    customer_id: str | None = None
    customer_name: str | None = None
    product: str | None = None
    customer_tz: str = "Asia/Kolkata"
    preferred_language: str | None = None
    dnc: bool = False
    account: dict[str, Any] = Field(default_factory=dict)
    authority: dict[str, Any] = Field(default_factory=dict)


class GroundTruth(BaseModel):
    """Label attached to synthetic / human-reviewed calls, used only for evaluation."""

    policy_id: str
    turn_idx: int | None = None


class CallRecord(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    call_id: str = Field(validation_alias=AliasChoices("call_id", "id", "callId"))
    agent_id: str = "unknown"
    agent_version: str = "unknown"
    direction: Literal["outbound", "inbound"] = "outbound"
    started_at: datetime | None = None
    context: CallContext = Field(default_factory=CallContext)
    turns: list[Turn] = Field(validation_alias=AliasChoices("turns", "transcript", "messages"))
    ground_truth: list[GroundTruth] | None = None
    data_quality: list[str] = Field(default_factory=list)

    @field_validator("call_id", mode="before")
    @classmethod
    def _cid(cls, v: Any) -> str:
        s = str(v).strip()
        if not s:
            raise ValueError("call_id must be non-empty")
        return s

    @model_validator(mode="after")
    def _canonicalise(self) -> CallRecord:
        if len(self.turns) > MAX_TURNS:
            raise ValueError(f"call has {len(self.turns)} turns (max {MAX_TURNS})")
        if self.started_at is not None and self.started_at.tzinfo is None:
            # A naive timestamp is ambiguous; assume UTC but record it so the
            # calling-hours verdict is reviewable rather than silently wrong.
            self.started_at = self.started_at.replace(tzinfo=UTC)
            self.data_quality.append("naive_timestamp_assumed_utc")
        if self.turns and all(t.idx is not None for t in self.turns):
            idxs = [t.idx for t in self.turns]
            if len(set(idxs)) != len(idxs):
                raise ValueError("duplicate turn idx")
            if idxs != sorted(idxs):  # type: ignore[type-var]
                self.data_quality.append("turns_reordered")
            self.turns.sort(key=lambda t: t.idx)  # type: ignore[arg-type,return-value]
        # Canonical positional indices: evidence always points at position in the call.
        for i, t in enumerate(self.turns):
            t.idx = i
        if any(t.truncated for t in self.turns):
            self.data_quality.append("turn_text_truncated")
        return self

    @property
    def customer_key(self) -> str:
        return self.context.customer_id or f"anon:{self.call_id}"


class Violation(BaseModel):
    policy_id: str
    title: str
    category: str
    severity: Severity
    turn_idx: int | None = None
    evidence: str = ""
    message: str = ""
    detector: str = ""
    confidence: float = 1.0


class Verdict(BaseModel):
    call_id: str
    agent_id: str
    agent_version: str
    customer_key: str
    started_at: datetime | None
    direction: str = "outbound"
    status: Status
    violations: list[Violation] = Field(default_factory=list)
    risk_score: float = 0.0  # 1 - prod(1 - w) over unresolved review signals
    signals: dict[str, float] = Field(default_factory=dict)  # signal label -> weight
    review_reasons: list[str] = Field(default_factory=list)
    data_quality: list[str] = Field(default_factory=list)
    policy_version: str = ""
    n_turns: int = 0

    @property
    def violated_policies(self) -> set[str]:
        return {v.policy_id for v in self.violations}

    def max_severity(self) -> Severity | None:
        if not self.violations:
            return None
        return max((v.severity for v in self.violations), key=lambda s: s.rank)


def utcnow() -> datetime:
    return datetime.now(UTC)
