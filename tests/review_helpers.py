"""Helpers for review tests: a claim waiting for review, built through the real
intake functions, and readers for the rows an approval and a save touch."""

import uuid
from collections.abc import Mapping

from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from claim_intake.claims_system.models import ClaimRecord
from claim_intake.db.claims import FieldResult, create_claim, save_fields
from claim_intake.db.models import (
    Citation,
    Claim,
    ClaimDecision,
    DecisionLog,
    Document,
    EvidenceUnit,
    ExtractedField,
)
from claim_intake.db.states import DocumentKind
from claim_intake.fields import FieldName
from page_parser import Page

UNITS = [
    "Policy number: P-100",
    "My name is Ana Ruiz and I am the policyholder.",
    "The crash happened on 2026-01-02 at 14:30.",
    "Nobody was hurt.",
]

# Found fields and the unit each is cited on; every other field is absent.
FOUND: dict[FieldName, tuple[str, int]] = {
    FieldName.POLICY_NUMBER: ("P-100", 0),
    FieldName.REPORTER_NAME: ("Ana Ruiz", 1),
    FieldName.REPORTER_RELATIONSHIP: ("self", 1),
    FieldName.LOSS_DATE: ("2026-01-02", 2),
    FieldName.LOSS_TIME: ("14:30", 2),
    FieldName.INJURIES_REPORTED: ("no", 3),
}


def make_pending_claim(
    session: Session,
    units: list[str] | None = None,
    found: Mapping[FieldName, tuple[str, int]] | None = None,
) -> uuid.UUID:
    """A `pending_review` claim with its document, units and 19 field rows."""
    units = UNITS if units is None else units
    found = FOUND if found is None else found
    claim_id = create_claim(
        session, kind=DocumentKind.EMAIL, text="\n".join(units), source_ref=None, units=units
    )
    document_id = session.execute(
        select(Document.id).where(Document.claim_id == claim_id)
    ).scalar_one()
    results = [
        FieldResult(name, found[name][0], [(found[name][1], found[name][1] + 1)])
        if name in found
        else FieldResult(name, None, [])
        for name in FieldName
    ]
    save_fields(session, claim_id, document_id, results, len(units))
    session.flush()
    return claim_id


def field_rows(session: Session, claim_id: uuid.UUID) -> dict[FieldName, ExtractedField]:
    session.expire_all()
    return {
        FieldName(row.field_name): row
        for row in session.execute(
            select(ExtractedField).where(ExtractedField.claim_id == claim_id)
        ).scalars()
    }


def decisions(session: Session, claim_id: uuid.UUID) -> list[ClaimDecision]:
    session.expire_all()
    return list(
        session.execute(select(ClaimDecision).where(ClaimDecision.claim_id == claim_id)).scalars()
    )


def log_rows(session: Session, claim_id: uuid.UUID) -> list[DecisionLog]:
    session.expire_all()
    return list(
        session.execute(
            select(DecisionLog)
            .where(DecisionLog.claim_id == claim_id)
            .order_by(DecisionLog.created_at, DecisionLog.id)
        ).scalars()
    )


def records(session: Session, claim_id: uuid.UUID) -> list[ClaimRecord]:
    session.expire_all()
    return list(
        session.execute(select(ClaimRecord).where(ClaimRecord.claim_id == claim_id)).scalars()
    )


def claim_row(session: Session, claim_id: uuid.UUID) -> Claim:
    session.expire_all()
    return session.get_one(Claim, claim_id)


def record_count(session: Session) -> int:
    return session.execute(select(func.count()).select_from(ClaimRecord)).scalar_one()


def delete_claim(session: Session, claim_id: uuid.UUID) -> None:
    """Remove a committed claim and every row hanging off it, record included."""
    field_ids = select(ExtractedField.id).where(ExtractedField.claim_id == claim_id)
    document_ids = select(Document.id).where(Document.claim_id == claim_id)
    session.execute(delete(ClaimRecord).where(ClaimRecord.claim_id == claim_id))
    session.execute(delete(DecisionLog).where(DecisionLog.claim_id == claim_id))
    session.execute(delete(ClaimDecision).where(ClaimDecision.claim_id == claim_id))
    session.execute(delete(Citation).where(Citation.field_id.in_(field_ids)))
    session.execute(delete(ExtractedField).where(ExtractedField.claim_id == claim_id))
    session.execute(delete(EvidenceUnit).where(EvidenceUnit.document_id.in_(document_ids)))
    session.execute(delete(Document).where(Document.claim_id == claim_id))
    session.execute(delete(Claim).where(Claim.id == claim_id))


def page_form(
    client: TestClient, claim_id: uuid.UUID, reviewer: str = "Dana Reviewer"
) -> dict[str, str]:
    """The form exactly as the page would send it: every field's shown value and a name."""
    response = client.get(f"/claims/{claim_id}")
    assert response.status_code == 200
    page = Page(response.text)
    form = {key: c.value for key, c in page.controls.items() if key.startswith("f_")}
    assert len(form) == len(FieldName)
    form["reviewer_name"] = reviewer
    return form
