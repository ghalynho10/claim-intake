"""The extract step: one claim's document to 19 stored fields (spec 0004).

It reads everything from the database by claim id, because graph state holds
only that id (checkpoints are stored, and must never carry claim text).
"""

import logging
import time
import uuid
from dataclasses import dataclass

from sqlalchemy.orm import Session, sessionmaker

from claim_intake.config import ExtractionSettings
from claim_intake.db.claims import (
    ExtractionInput,
    FieldResult,
    RunRecord,
    load_extraction_input,
    save_fields,
    save_run,
)
from claim_intake.db.states import ClaimStatus, RunOutcome
from claim_intake.llm.client import ModelClient, ModelReply
from claim_intake.llm.parse import ParsedReply, parse_reply
from claim_intake.llm.prompt import PROMPT_HASH, PROMPT_LABEL
from claim_intake.logging import log_event

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GraphDeps:
    """What the graph's nodes need, built once in the app lifespan."""

    model_client: ModelClient
    sessions: sessionmaker[Session]
    settings: ExtractionSettings


def to_results(parsed: ParsedReply) -> list[FieldResult]:
    return [
        FieldResult(f.name, f.value, [(s.start, s.end) for s in f.citations]) for f in parsed.fields
    ]


def _run_record(
    settings: ExtractionSettings,
    source: ExtractionInput,
    attempt: int,
    latency_ms: int,
    outcome: RunOutcome,
    reply: ModelReply,
) -> RunRecord:
    return RunRecord(
        claim_version=source.version,
        attempt=attempt,
        model_requested=settings.extraction_model,
        prompt_label=PROMPT_LABEL,
        prompt_hash=PROMPT_HASH,
        effort=settings.extraction_effort,
        max_tokens=settings.extraction_max_tokens,
        latency_ms=latency_ms,
        outcome=outcome,
        model_returned=reply.model,
        input_tokens=reply.input_tokens,
        output_tokens=reply.output_tokens,
        stop_reason=reply.stop_reason,
        request_id=reply.request_id,
        raw_reply=reply.raw,
    )


def _record_attempt(
    deps: GraphDeps, claim_id: uuid.UUID, run: RunRecord, ignored_lines: int
) -> None:
    """Save the attempt's row in its own commit, then log it (numbers and names only).

    Its own commit is the one exception to "same transaction" (spec 0004): the
    row records a call that was paid for, so a later failure must not erase it.
    """
    with deps.sessions.begin() as session:
        save_run(session, claim_id, run)
    log_event(
        logger,
        "extraction.attempt",
        attempt=run.attempt,
        outcome=run.outcome.value,
        input_tokens=run.input_tokens,
        output_tokens=run.output_tokens,
        stop_reason=run.stop_reason,
        latency_ms=run.latency_ms,
        ignored_lines=ignored_lines,
    )


def _log_drops(parsed: ParsedReply) -> None:
    """One `citation.dropped` event per citation or value the checks threw away.

    A choice value outside its list (`not_allowed_value`) is logged here too,
    since its citations go with it. A block that overlaps no single field line
    (`ambiguous_block`) has no field to name.
    """
    for drop in parsed.drops:
        log_event(
            logger,
            "citation.dropped",
            field=drop.field.value if drop.field is not None else None,
            reason=drop.reason,
        )


def run_extraction(deps: GraphDeps, claim_id: uuid.UUID) -> None:
    """Extract and store the fields, unless the claim has moved past `extracting`.

    The guard comes first, so a stray resume or a second invoke can never repeat
    the paid call.
    """
    with deps.sessions() as session:
        source = load_extraction_input(session, claim_id)
    if source.status != ClaimStatus.EXTRACTING:
        log_event(logger, "extraction.skipped", status=source.status.value)
        return

    attempt = 1
    started = time.monotonic()
    reply = deps.model_client.create(source.units)
    latency_ms = round((time.monotonic() - started) * 1000)
    parsed = parse_reply(reply.raw, source.units)
    _log_drops(parsed)
    run = _run_record(deps.settings, source, attempt, latency_ms, RunOutcome.SUCCEEDED, reply)
    _record_attempt(deps, claim_id, run, parsed.ignored_lines)

    with deps.sessions.begin() as session:
        save_fields(session, claim_id, source.document_id, to_results(parsed), len(source.units))

    found = sum(1 for f in parsed.fields if f.found)
    log_event(
        logger,
        "extraction.finished",
        status=ClaimStatus.PENDING_REVIEW.value,
        found=found,
        absent=len(parsed.fields) - found,
    )
