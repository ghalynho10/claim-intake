"""The extract step: one claim's document to 19 stored fields (spec 0004).

It reads everything from the database by claim id, because graph state holds
only that id (checkpoints are stored, and must never carry claim text).
"""

import logging
import uuid
from dataclasses import dataclass

from sqlalchemy.orm import Session, sessionmaker

from claim_intake.config import ExtractionSettings
from claim_intake.db.claims import FieldResult, load_extraction_input, save_fields
from claim_intake.db.states import ClaimStatus
from claim_intake.llm.client import ModelClient
from claim_intake.llm.parse import ParsedReply, parse_reply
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

    reply = deps.model_client.create(source.units)
    parsed = parse_reply(reply.raw, source.units)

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
