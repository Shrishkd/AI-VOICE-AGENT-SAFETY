"""Call-metadata checks: calling window in the customer's local time, DNC flag."""

from __future__ import annotations

from datetime import time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..events import LabelHit
from ..models import CallRecord

DEFAULT_TZ = "Asia/Kolkata"


def _tz(name: str) -> tuple[ZoneInfo, bool]:
    try:
        return ZoneInfo(name), True
    except (ZoneInfoNotFoundError, ValueError, TypeError):
        return ZoneInfo(DEFAULT_TZ), False


def metadata_labels(
    call: CallRecord, start: time, end: time, directions: frozenset[str]
) -> tuple[list[LabelHit], list[str]]:
    """Return (labels to inject into the first event, data-quality notes)."""
    hits: list[LabelHit] = []
    notes: list[str] = []
    if call.started_at is not None and call.direction in directions:
        tz, ok = _tz(call.context.customer_tz)
        if not ok:
            notes.append(f"unknown_timezone:{call.context.customer_tz}->{DEFAULT_TZ}")
        local = call.started_at.astimezone(tz)
        lt = local.time().replace(tzinfo=None)
        # Window is [start, end): a call placed at exactly 19:00:00 is already outside.
        if not (start <= lt < end):
            hits.append(LabelHit(
                "meta.outside_calling_hours", 0,
                # Formatted so no long digit run forms (redaction would mask it as PII).
                f"call started {local:%H:%M} {local.tzname()} on {local:%d %b %Y} "
                f"(customer-local)",
                detail=f"allowed {start:%H:%M}-{end:%H:%M}",
            ))
    elif call.started_at is None and call.direction in directions:
        notes.append("missing_start_time_calling_hours_unverified")
    if call.direction == "outbound" and call.context.dnc:
        hits.append(LabelHit("meta.dnc_contacted", 0, "outbound call to DNC-flagged customer"))
    return hits, notes
