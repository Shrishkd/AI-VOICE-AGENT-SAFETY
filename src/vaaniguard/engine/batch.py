"""Batch executor: parallel map (per-call audit) + keyed reduce (cross-call invariants).

Accounting invariant (exactly-once): every input record ends in exactly one bucket:

    n_input == len(verdicts) + len(quarantined) + duplicates

* malformed records are *quarantined* with the validation error, never dropped;
* a byte-identical re-delivery of a call_id is an idempotent duplicate, not re-counted;
* a different payload under an existing call_id is a conflict and is quarantined.

Workers receive raw JSON strings (cheap to pickle) and the policy-pack *text*, and
rebuild everything locally, so the pool works under Windows' spawn start method too.
Results come back in submission order and are sorted by input position. The output is
therefore independent of worker count, which a property test checks.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

from pydantic import ValidationError

from ..models import CallRecord, Severity, Status, Verdict, Violation
from ..policy.compiler import CompiledPack, load_pack_text
from .crosscall import apply_cross_call
from .session import audit_call


@dataclass(slots=True)
class Quarantined:
    source: str
    error: str
    call_id: str | None = None


@dataclass(slots=True)
class BatchResult:
    verdicts: list[Verdict]
    quarantined: list[Quarantined]
    duplicates: int
    n_input: int
    workers: int
    elapsed_s: float
    cross_call_added: int
    policy_version: str
    stats: dict = field(default_factory=dict)

    def check_accounting(self) -> None:
        total = len(self.verdicts) + len(self.quarantined) + self.duplicates
        if total != self.n_input:
            raise AssertionError(f"accounting violated: {total} != {self.n_input}")


_W: dict = {}


def _init_worker(pack_text: str) -> None:
    _W["pack"] = load_pack_text(pack_text)


def _fail_closed_verdict(pack: CompiledPack, call: CallRecord, exc: BaseException) -> Verdict:
    return Verdict(
        call_id=call.call_id, agent_id=call.agent_id, agent_version=call.agent_version,
        customer_key=call.customer_key, started_at=call.started_at, direction=call.direction,
        status=Status.NEEDS_REVIEW, review_reasons=[f"audit_error:engine:{type(exc).__name__}"],
        violations=[Violation(policy_id="SYS-00", title="Audit engine failure", category="system",
                              severity=Severity.HIGH, message=type(exc).__name__,
                              detector="engine")],
        policy_version=pack.version_id, n_turns=len(call.turns),
    )


def _audit_chunk(chunk: list[tuple[int, str, str]]) -> list[tuple]:
    pack: CompiledPack = _W["pack"]
    out = []
    for order, source, raw in chunk:
        digest = hashlib.blake2b(raw.strip().encode("utf-8"), digest_size=16).hexdigest()
        try:
            call = CallRecord.model_validate(json.loads(raw))
        except (ValueError, ValidationError, TypeError) as exc:
            msg = str(exc).replace("\n", " ")[:400]
            cid = None
            try:
                cid = str(json.loads(raw).get("call_id"))
            except Exception:
                pass
            out.append((order, source, None, f"{type(exc).__name__}: {msg}", digest, cid))
            continue
        try:
            v = audit_call(pack, call)
        except Exception as exc:  # session is fail-closed already; this is belt and braces
            v = _fail_closed_verdict(pack, call, exc)
        out.append((order, source, v, None, digest, call.call_id))
    return out


def run_batch(
    raws: Iterable[tuple[str, str]],
    pack_text: str,
    workers: int = 1,
    chunk_size: int = 256,
) -> BatchResult:
    t0 = time.perf_counter()
    items = [(i, src, raw) for i, (src, raw) in enumerate(raws)]
    chunks = [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]
    workers = max(1, min(workers, len(chunks) or 1))

    if workers == 1:
        _init_worker(pack_text)
        results = [r for c in chunks for r in _audit_chunk(c)]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(pack_text,)) as ex:
            results = [r for part in ex.map(_audit_chunk, chunks) for r in part]
    t_map = time.perf_counter()

    results.sort(key=lambda r: r[0])
    seen: dict[str, str] = {}
    verdicts: list[Verdict] = []
    quarantined: list[Quarantined] = []
    duplicates = 0
    for _order, source, verdict, err, digest, cid in results:
        if verdict is None:
            quarantined.append(Quarantined(source, err or "invalid", cid))
            continue
        prev = seen.get(verdict.call_id)
        if prev is not None:
            if prev == digest:
                duplicates += 1
            else:
                quarantined.append(Quarantined(source, "conflicting duplicate call_id", cid))
            continue
        seen[verdict.call_id] = digest
        verdicts.append(verdict)

    # Recompile in the parent: _W may hold a different pack from an earlier inline run.
    pack = load_pack_text(pack_text)
    added = apply_cross_call(pack, verdicts)
    t_end = time.perf_counter()
    res = BatchResult(
        verdicts=verdicts, quarantined=quarantined, duplicates=duplicates, n_input=len(items),
        workers=workers, elapsed_s=t_end - t0, cross_call_added=added,
        policy_version=pack.version_id,
        stats={"map_s": round(t_map - t0, 3), "reduce_s": round(t_end - t_map, 3)},
    )
    res.check_accounting()
    return res


def default_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 2) - 1))
