"""`POST /api/claims`: store a document, extract its fields, pause for review.

A blocking request (spec 0004): it returns once the claim has reached
`pending_review` (or `failed`), with the stored fields read back from the
database, never from the model reply directly.
"""

import logging
import uuid

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

from claim_intake.api.deps import GraphDep, SessionsDep
from claim_intake.db.claims import ClaimView, create_claim, read_claim
from claim_intake.db.states import ClaimStatus, DocumentKind, EvidenceStatus
from claim_intake.fields import FieldName
from claim_intake.graph.flow import thread_config
from claim_intake.logging import claim_id_var
from claim_intake.units import split_units

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/claims", tags=["claims"])


class ClaimIn(BaseModel):
    """One incoming document. The text is stored exactly as received."""

    text: str
    kind: DocumentKind
    source_ref: str | None = None


class CitationOut(BaseModel):
    document_id: uuid.UUID
    start_position: int
    end_position: int
    text: str


class FieldOut(BaseModel):
    name: FieldName
    evidence_status: EvidenceStatus
    value: str | None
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


@router.post("", status_code=status.HTTP_201_CREATED)
def post_claim(body: ClaimIn, sessions: SessionsDep, graph: GraphDep) -> ClaimOut:
    if graph is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "extraction is not configured")
    units = split_units(body.text)

    with sessions.begin() as session:
        claim_id = create_claim(
            session, kind=body.kind, text=body.text, source_ref=body.source_ref, units=units
        )

    token = claim_id_var.set(str(claim_id))
    try:
        graph.invoke({"claim_id": str(claim_id)}, thread_config(claim_id), durability="sync")
        with sessions() as session:
            return _to_out(read_claim(session, claim_id))
    finally:
        claim_id_var.reset(token)
