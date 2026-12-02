"""Reading a claim for review, approving it, and the save step's guarded updates
(spec 0005, The approve flow and State transitions).

Each function works inside the session it is given; the caller owns the
transaction, so an approval's status change, field changes, decision and log
rows commit together or not at all.
"""

import uuid
from collections.abc import Mapping
from dataclasses import dataclass

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from claim_intake.db.claims import FieldView, load_extraction_input, read_claim
from claim_intake.db.models import Claim, ClaimDecision, DecisionLog, ExtractedField
from claim_intake.db.states import (
    ClaimStatus,
    DecisionOutcome,
    LogAction,
    ReviewStatus,
    ValueOrigin,
    WriteStatus,
)
from claim_intake.fields import FieldName
from claim_intake.payload import Payload, build_payload, payload_hash

# The pinned name of the one decision per claim version rule (spec 0002).
DECISION_UNIQUE = "uq_claim_decision_claim_id"


class ReviewClaimNotFound(Exception):
    """No claim has this id. Raised only for the HTML routes, so it shares no
    base class with the `/api` errors and the two handler sets cannot clash."""

    def __init__(self) -> None:
        super().__init__("claim not found")


class NotPendingReview(Exception):
    """The claim is not waiting for review, or another approval won the race.
    Carries the claim id only, so the 409 page can link back to the claim."""

    def __init__(self, claim_id: uuid.UUID) -> None:
        super().__init__("claim is not pending review")
        self.claim_id = claim_id


@dataclass(frozen=True)
class Approval:
    decision_id: uuid.UUID
    corrected: list[FieldName]


@dataclass(frozen=True)
class ApprovedDecision:
    """The decision the save step writes: its payload and hash, never the field rows."""

    id: uuid.UUID
    claim_id: uuid.UUID
    claim_version: int
    payload: Payload
    payload_hash: str
    write_status: WriteStatus


def _log_approval(
    session: Session, claim_id: uuid.UUID, version: int, decision_id: uuid.UUID, reviewer: str
) -> None:
    session.add(
        DecisionLog(
            claim_id=claim_id,
            claim_version=version,
            action=LogAction.CLAIM_APPROVED,
            decision_id=decision_id,
            reviewer_name=reviewer,
        )
    )


def approve_claim(
    session: Session,
    claim_id: uuid.UUID,
    reviewer_name: str,
    submitted: Mapping[FieldName, str],
) -> Approval:
    """The one approval transaction's work (AC-3).

    The status guard comes first: `UPDATE … WHERE status = 'pending_review'`
    blocks a second approval on the row lock and then finds nothing, so it is
    the real guard against two approvals. The version is read in the same
    statement. A unique violation on the decision is also a lost race.
    """
    version = session.execute(
        update(Claim)
        .where(Claim.id == claim_id, Claim.status == ClaimStatus.PENDING_REVIEW)
        .values(status=ClaimStatus.APPROVED)
        .returning(Claim.version)
    ).scalar_one_or_none()
    if version is None:
        raise NotPendingReview(claim_id)

    rows = {
        FieldName(row.field_name): row
        for row in session.execute(
            select(ExtractedField).where(ExtractedField.claim_id == claim_id)
        ).scalars()
    }
    corrected: list[FieldName] = []
    for name in FieldName:
        row = rows[name]
        new = submitted.get(name)
        if new is not None and new != (row.value or ""):
            # A correction: the value is the reviewer's; `proposed_value`
            # keeps what the model said. The log row names the field only.
            row.value = new or None
            row.value_origin = ValueOrigin.HUMAN_ENTERED
            row.review_status = ReviewStatus.CORRECTED
            corrected.append(name)
            session.add(
                DecisionLog(
                    claim_id=claim_id,
                    claim_version=version,
                    action=LogAction.FIELD_CORRECTED,
                    field_name=name.value,
                    reviewer_name=reviewer_name,
                )
            )
        elif row.review_status == ReviewStatus.PENDING:
            row.review_status = ReviewStatus.APPROVED

    payload = build_payload({name: rows[name].value for name in FieldName})
    decision = ClaimDecision(
        claim_id=claim_id,
        claim_version=version,
        outcome=DecisionOutcome.APPROVED,
        payload=payload,
        payload_hash=payload_hash(payload),
        write_status=WriteStatus.PENDING,
        reviewer_name=reviewer_name,
    )
    session.add(decision)
    try:
        session.flush()
    except IntegrityError as error:
        diag = getattr(error.orig, "diag", None)
        if diag is not None and diag.constraint_name == DECISION_UNIQUE:
            raise NotPendingReview(claim_id) from None
        raise
    _log_approval(session, claim_id, version, decision.id, reviewer_name)
    session.flush()
    return Approval(decision.id, corrected)


def _approved_decision(
    session: Session, claim_id: uuid.UUID, version: int, *, lock: bool
) -> ApprovedDecision | None:
    query = select(ClaimDecision).where(
        ClaimDecision.claim_id == claim_id,
        ClaimDecision.claim_version == version,
        ClaimDecision.outcome == DecisionOutcome.APPROVED,
    )
    if lock:
        query = query.with_for_update()
    row = session.execute(query).scalar_one_or_none()
    if row is None or row.payload is None or row.payload_hash is None or row.write_status is None:
        return None
    return ApprovedDecision(
        row.id,
        row.claim_id,
        row.claim_version,
        dict(row.payload),
        row.payload_hash,
        row.write_status,
    )


def lock_decision(session: Session, claim_id: uuid.UUID) -> ApprovedDecision | None:
    """The approved decision for the claim's current version, locked `FOR UPDATE`
    so two saves of one claim run one after the other. None if there is none."""
    version = session.execute(
        select(Claim.version).where(Claim.id == claim_id)
    ).scalar_one_or_none()
    if version is None:
        return None
    return _approved_decision(session, claim_id, version, lock=True)


@dataclass(frozen=True)
class ReviewView:
    """Everything the review page shows, read in one session."""

    id: uuid.UUID
    status: ClaimStatus
    version: int
    lines: list[str]
    fields: list[FieldView]
    decision: ApprovedDecision | None


def read_review(session: Session, claim_id: uuid.UUID) -> ReviewView:
    """The claim, its current document's lines in order, its fields with the
    cited text (the `read_claim` logic), and its approved decision if any."""
    if session.get(Claim, claim_id) is None:
        raise ReviewClaimNotFound()
    claim = read_claim(session, claim_id)
    source = load_extraction_input(session, claim_id)
    decision = _approved_decision(session, claim_id, claim.version, lock=False)
    return ReviewView(claim.id, claim.status, claim.version, source.units, claim.fields, decision)


def mark_saved(session: Session, decision_id: uuid.UUID, claim_id: uuid.UUID) -> None:
    """The decision to `written` and the claim to `saved`, each guarded on its
    current state, in the same transaction as the record write."""
    session.execute(
        update(ClaimDecision)
        .where(ClaimDecision.id == decision_id, ClaimDecision.write_status == WriteStatus.PENDING)
        .values(write_status=WriteStatus.WRITTEN)
    )
    session.execute(
        update(Claim)
        .where(Claim.id == claim_id, Claim.status == ClaimStatus.APPROVED)
        .values(status=ClaimStatus.SAVED)
    )
