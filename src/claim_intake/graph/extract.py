"""The extract step: one claim's document to 19 stored fields (spec 0004).

It reads everything from the database by claim id, because graph state holds
only that id (checkpoints are stored, and must never carry claim text).
"""

import logging
import time
import uuid
from dataclasses import dataclass, replace

from sqlalchemy.orm import Session, sessionmaker

from claim_intake.claims_system.client import ClaimsSystemClient
from claim_intake.config import ExtractionSettings
from claim_intake.db.claims import (
    ExtractionInput,
    FieldResult,
    RunRecord,
    fail_if_extracting,
    load_extraction_input,
    save_fields,
    save_run,
)
from claim_intake.db.states import ClaimStatus, RunOutcome
from claim_intake.llm.client import ModelCallError, ModelClient, ModelReply
from claim_intake.llm.parse import ParsedReply, attempt_outcome, parse_reply
from claim_intake.llm.prompt import PROMPT_HASH, PROMPT_LABEL
from claim_intake.logging import log_event

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GraphDeps:
    """What the graph's nodes need, built once in the app lifespan."""

    model_client: ModelClient
    sessions: sessionmaker[Session]
    settings: ExtractionSettings
    claims_system: ClaimsSystemClient


def to_results(parsed: ParsedReply) -> list[FieldResult]:
    return [
        FieldResult(
            f.name,
            f.value,
            [(s.start, s.end) for s in f.citations],
            unproven=f.unproven,
            state=f.state,
        )
        for f in parsed.fields
    ]


def _run_record(
    settings: ExtractionSettings,
    source: ExtractionInput,
    attempt: int,
    latency_ms: int,
    outcome: RunOutcome,
    reply: ModelReply | None = None,
    error: ModelCallError | None = None,
) -> RunRecord:
    """The row for one attempt: the reply's columns, or only the error's class
    name and request id when no reply came back."""
    common = RunRecord(
        claim_version=source.version,
        attempt=attempt,
        model_requested=settings.extraction_model,
        prompt_label=PROMPT_LABEL,
        prompt_hash=PROMPT_HASH,
        effort=settings.extraction_effort,
        max_tokens=settings.extraction_max_tokens,
        latency_ms=latency_ms,
        outcome=outcome,
    )
    if reply is not None:
        return replace(
            common,
            model_returned=reply.model,
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
            stop_reason=reply.stop_reason,
            request_id=reply.request_id,
            raw_reply=reply.raw,
        )
    if error is not None:
        return replace(common, request_id=error.request_id, error_type=error.error_type)
    return common


def _record_attempt(
    deps: GraphDeps, claim_id: uuid.UUID, run: RunRecord, ignored_lines: int | None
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


# The keys of `extraction.finished` (spec 0011, AC-25), in order. `absent` was
# renamed `absent_plain`, so a reader of the old key fails loudly.
FINISHED_KEYS = ("found", "absent_plain", "unreadable", "conflicting", "ambiguous", "unproven")


def field_counts(parsed: ParsedReply | None) -> dict[str, int]:
    """How the attempt's 19 fields ended, by `FINISHED_KEYS`; all 0 with no
    accepted attempt. Counts only, never a value or claim text."""
    counts = dict.fromkeys(FINISHED_KEYS, 0)
    if parsed is None:
        return counts
    for f in parsed.fields:
        if f.found:
            counts["found"] += 1
        elif f.state is not None:
            counts[f.state.value] += 1
        elif f.unproven is not None:
            counts["unproven"] += 1
        else:
            counts["absent_plain"] += 1
    return counts


def _log_drops(parsed: ParsedReply) -> None:
    """One `citation.dropped` event per citation or value the checks threw away.

    A choice value outside its list (`not_allowed_value`) is logged here too,
    since its citations go with it. So is each citation on a repeated, empty or
    `absent` field line, each citation on a block that ends before an uncited
    state word (`before_state_word`, spec 0011 AC-39), and each field level
    reason of spec 0011 (`state_without_citation`, `all_citations_dropped`,
    `cited_line_mimics_answer`, `value_not_in_citation`). A block that
    overlaps no single field line (`ambiguous_block`) has no field to name.
    Field name and reason only, never a value or text.
    """
    for drop in parsed.drops:
        log_event(
            logger,
            "citation.dropped",
            field=drop.field.value if drop.field is not None else None,
            reason=drop.reason,
        )


def _fail(deps: GraphDeps, claim_id: uuid.UUID) -> None:
    """Transaction 3 on failure: the claim to `failed`, no field rows."""
    with deps.sessions.begin() as session:
        fail_if_extracting(session, claim_id)
    log_event(logger, "extraction.finished", status=ClaimStatus.FAILED.value, **field_counts(None))


def _elapsed_ms(started: float) -> int:
    return round((time.monotonic() - started) * 1000)


def run_extraction(deps: GraphDeps, claim_id: uuid.UUID) -> None:
    """Extract and store the fields, unless the claim has moved past `extracting`.

    The guard comes first, so a stray resume or a second invoke can never repeat
    the paid call. Then up to `extraction_max_attempts` attempts, each saved as
    a run row the moment it ends. A refusal or an API error that survived the
    SDK's own retries fails the claim at once; a cut off or unparseable reply is
    attempted again until the attempts run out.
    """
    with deps.sessions() as session:
        source = load_extraction_input(session, claim_id)
    if source.status != ClaimStatus.EXTRACTING:
        log_event(logger, "extraction.skipped", status=source.status.value)
        return

    settings = deps.settings
    for attempt in range(1, settings.extraction_max_attempts + 1):
        started = time.monotonic()
        try:
            reply = deps.model_client.create(source.units)
        except ModelCallError as error:
            run = _run_record(
                settings,
                source,
                attempt,
                _elapsed_ms(started),
                RunOutcome.API_ERROR,
                error=error,
            )
            _record_attempt(deps, claim_id, run, None)
            _fail(deps, claim_id)
            return
        latency_ms = _elapsed_ms(started)

        parsed = parse_reply(reply.raw, source.units)
        outcome = attempt_outcome(reply.stop_reason, parsed)
        run = _run_record(settings, source, attempt, latency_ms, outcome, reply=reply)
        _record_attempt(deps, claim_id, run, parsed.ignored_lines)

        if outcome is RunOutcome.REFUSED:
            break
        if outcome is not RunOutcome.SUCCEEDED:
            continue

        _log_drops(parsed)
        with deps.sessions.begin() as session:
            save_fields(
                session, claim_id, source.document_id, to_results(parsed), len(source.units)
            )
        log_event(
            logger,
            "extraction.finished",
            status=ClaimStatus.PENDING_REVIEW.value,
            **field_counts(parsed),
        )
        return

    _fail(deps, claim_id)
