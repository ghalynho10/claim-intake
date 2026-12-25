"""`POST /api/claims`: store a document, extract its fields, pause for review.

A blocking request (spec 0004): it returns once the claim has reached
`pending_review` (or `failed`), with the stored fields read back from the
database, never from the model reply directly.
"""

import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, status
from pydantic import AfterValidator, BaseModel
from sqlalchemy.orm import Session, sessionmaker

from claim_intake.api.deps import GraphDep, SessionsDep, SettingsDep
from claim_intake.api.errors import DocumentTooLong, EmptyDocument, ExtractionUnavailable
from claim_intake.db.claims import ClaimView, create_claim, fail_if_extracting, read_claim
from claim_intake.db.states import ClaimStatus, DocumentKind, EvidenceStatus, UnprovenReason
from claim_intake.fields import FieldName
from claim_intake.graph.flow import thread_config
from claim_intake.logging import claim_id_var, log_event
from claim_intake.units import split_units

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/claims", tags=["claims"])


def _no_nul(value: str) -> str:
    # Postgres text cannot hold a NUL character; refuse it here (422) rather
    # than fail at insert time (500).
    if "\x00" in value:
        raise ValueError("contains a NUL character")
    return value


class ClaimIn(BaseModel):
    """One incoming document. The text is stored exactly as received."""

    text: Annotated[str, AfterValidator(_no_nul)]
    kind: DocumentKind
    source_ref: Annotated[str, AfterValidator(_no_nul)] | None = None


class CitationOut(BaseModel):
    document_id: uuid.UUID
    start_position: int
    end_position: int
    text: str


class FieldOut(BaseModel):
    """One stored field. `unproven_reason` names why the model's answer was
    dropped (spec 0011); null on a found row and on a plain absent row."""

    name: FieldName
    evidence_status: EvidenceStatus
    value: str | None
    unproven_reason: UnprovenReason | None
    citations: list[CitationOut]


class ClaimOut(BaseModel):
    id: uuid.UUID
    status: ClaimStatus
    version: int
    fields: list[FieldOut]


def _to_out(view: ClaimView) -> ClaimOut:
    return ClaimOut(
        id=view.id,
        status=view.status,
        version=view.version,
        fields=[
            FieldOut(
                name=f.name,
                evidence_status=f.evidence_status,
                value=f.value,
                unproven_reason=f.unproven_reason,
                citations=[
                    CitationOut(
                        document_id=c.document_id,
                        start_position=c.start_position,
                        end_position=c.end_position,
                        text=c.text,
                    )
                    for c in f.citations
                ],
            )
            for f in view.fields
        ],
    )


def _fail_if_still_extracting(sessions: sessionmaker[Session], claim_id: uuid.UUID) -> None:
    """The catch all's own transaction. If the update itself fails, the claim
    stays `extracting` and the startup step sets it to `failed`."""
    try:
        with sessions.begin() as session:
            fail_if_extracting(session, claim_id)
    except Exception as error:
        log_event(logger, "extraction.fail_update_failed", error_type=type(error).__name__)


@router.post("", status_code=status.HTTP_201_CREATED)
def post_claim(
    body: ClaimIn, sessions: SessionsDep, graph: GraphDep, settings: SettingsDep
) -> ClaimOut:
    """Store the document, extract its fields, and return the claim as stored.

    The checks run before anything is stored, in the spec's order: the body (by
    Pydantic), the API key, the length on the text as received, then at least
    one non blank line. A failed extraction still answers 201, with status
    `failed` and no fields.
    """
    if settings.anthropic_api_key is None or graph is None:
        raise ExtractionUnavailable()
    if len(body.text) > settings.max_document_chars:
        raise DocumentTooLong(settings.max_document_chars)
    units = split_units(body.text)
    if not units:
        raise EmptyDocument()

    with sessions.begin() as session:
        claim_id = create_claim(
            session, kind=body.kind, text=body.text, source_ref=body.source_ref, units=units
        )

    token = claim_id_var.set(str(claim_id))
    try:
        try:
            graph.invoke({"claim_id": str(claim_id)}, thread_config(claim_id), durability="sync")
        except Exception as error:
            # Catch all: only the class name is logged, since a message can
            # carry claim values (a database error echoes its parameters).
            log_event(logger, "extraction.unexpected_error", error_type=type(error).__name__)
            _fail_if_still_extracting(sessions, claim_id)
        with sessions() as session:
            return _to_out(read_claim(session, claim_id))
    finally:
        claim_id_var.reset(token)
