"""Reading a claim for review, approving or rejecting it, and the save step's
guarded updates (spec 0005, The approve flow and State transitions; spec 0007,
the reject; spec 0009, the approval bound to the claim version).

Each function works inside the session it is given; the caller owns the
transaction, so an approval's status change, field changes, decision and log
rows commit together or not at all.
"""

import uuid
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from claim_intake.db.claims import FieldView, load_extraction_input, read_claim
from claim_intake.db.models import Claim, ClaimDecision, DecisionLog, ExtractedField
from claim_intake.db.states import (
    ClaimStatus,
    DecisionOutcome,
    EvidenceStatus,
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
    """The claim is not waiting for review, or another decision won the race.
    Carries the claim id only, so the 409 page can link back to the claim."""

    def __init__(self, claim_id: uuid.UUID) -> None:
        super().__init__("claim is not pending review")
        self.claim_id = claim_id


class StaleApproval(Exception):
    """The form was drawn at another claim version than the current one, so
    the reviewer did not see what they would decide on (spec 0009). Carries
    the claim id only, so the 409 page can link back to the claim."""

    def __init__(self, claim_id: uuid.UUID) -> None:
        super().__init__("claim version changed")
        self.claim_id = claim_id


@dataclass(frozen=True)
class Approval:
    decision_id: uuid.UUID
    corrected: list[FieldName]
    rejected: list[FieldName]


@dataclass(frozen=True)
class ApprovedDecision:
    """The decision the save step writes: its payload and hash, never the field rows."""

    id: uuid.UUID
    claim_id: uuid.UUID
    claim_version: int
    payload: Payload
    payload_hash: str
    write_status: WriteStatus


@dataclass(frozen=True)
class Rejection:
    decision_id: uuid.UUID


def _log_decision(
    session: Session,
    claim_id: uuid.UUID,
    version: int,
    decision_id: uuid.UUID,
    reviewer: str,
    action: LogAction,
) -> None:
    session.add(
        DecisionLog(
            claim_id=claim_id,
            claim_version=version,
            action=action,
            decision_id=decision_id,
            reviewer_name=reviewer,
        )
    )


def _move_from_pending(
    session: Session, claim_id: uuid.UUID, to: ClaimStatus, seen_version: int
) -> int:
    """The one guard (spec 0009, The approve and reject check, steps 5 and 6):
    `UPDATE … WHERE status = 'pending_review' AND version = :seen` blocks on
    the row lock of a concurrent decision or version bump, then re-checks, so
    neither a second decision nor a decision on a version the reviewer did not
    see can pass. On no row, one read picks the error; it never decides
    whether to write."""
    version = session.execute(
        update(Claim)
        .where(
            Claim.id == claim_id,
            Claim.status == ClaimStatus.PENDING_REVIEW,
            Claim.version == seen_version,
        )
        .values(status=to)
        .returning(Claim.version)
    ).scalar_one_or_none()
    if version is not None:
        return version
    current = session.execute(
        select(Claim.version).where(Claim.id == claim_id)
    ).scalar_one_or_none()
    if current is not None and current != seen_version:
        raise StaleApproval(claim_id)
    raise NotPendingReview(claim_id)


def _flush_decision(session: Session, claim_id: uuid.UUID) -> None:
    """A unique violation on the decision is also a lost race."""
    try:
        session.flush()
    except IntegrityError as error:
        diag = getattr(error.orig, "diag", None)
        if diag is not None and diag.constraint_name == DECISION_UNIQUE:
            raise NotPendingReview(claim_id) from None
        raise


def _log_field(
    session: Session,
    claim_id: uuid.UUID,
    version: int,
    name: FieldName,
    reviewer: str,
    action: LogAction,
) -> None:
    """A field log row names the field and the reviewer, never a value."""
    session.add(
        DecisionLog(
            claim_id=claim_id,
            claim_version=version,
            action=action,
            field_name=name.value,
            reviewer_name=reviewer,
        )
    )


def approve_claim(
    session: Session,
    claim_id: uuid.UUID,
    reviewer_name: str,
    submitted: Mapping[FieldName, str],
    rejected: Collection[FieldName] = frozenset(),
    *,
    seen_version: int,
) -> Approval:
    """The one approval transaction's work (spec 0005, AC-3). The status and
    version guard comes first (spec 0009), then the field changes, the
    decision and its log rows. `seen_version` is the version the page was
    drawn at.

    A rejected field (spec 0008) is saved empty and its submitted value is
    ignored. Only a `found` field can be rejected: the form makes anything
    else unreachable, so another one is a bug and raises `ValueError`, which
    rolls the whole approval back.
    """
    version = _move_from_pending(session, claim_id, ClaimStatus.APPROVED, seen_version)

    rows = {
        FieldName(row.field_name): row
        for row in session.execute(
            select(ExtractedField).where(ExtractedField.claim_id == claim_id)
        ).scalars()
    }
    corrected: list[FieldName] = []
    rejected_rows: list[FieldName] = []
    for name in FieldName:
        row = rows[name]
        new = submitted.get(name)
        if name in rejected:
            if row.evidence_status != EvidenceStatus.FOUND:
                raise ValueError("only a found field can be rejected")
            # The reviewer says the model's value is wrong: save it empty.
            # `proposed_value` and `evidence_status` keep what the model said.
            row.value = None
            row.value_origin = ValueOrigin.HUMAN_ENTERED
            row.review_status = ReviewStatus.REJECTED
            rejected_rows.append(name)
            _log_field(session, claim_id, version, name, reviewer_name, LogAction.FIELD_REJECTED)
        elif new is not None and new != (row.value or ""):
            # A correction: the value is the reviewer's; `proposed_value`
            # keeps what the model said. The log row names the field only.
            row.value = new or None
            row.value_origin = ValueOrigin.HUMAN_ENTERED
            row.review_status = ReviewStatus.CORRECTED
            corrected.append(name)
            _log_field(session, claim_id, version, name, reviewer_name, LogAction.FIELD_CORRECTED)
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
    _flush_decision(session, claim_id)
    _log_decision(session, claim_id, version, decision.id, reviewer_name, LogAction.CLAIM_APPROVED)
    session.flush()
    return Approval(decision.id, corrected, rejected_rows)


def reject_claim(
    session: Session, claim_id: uuid.UUID, reviewer_name: str, *, seen_version: int
) -> Rejection:
    """The one reject transaction's work (spec 0007, AC-4), built like the
    approval: the same status and version guard and race mapping, then a
    `rejected` decision with no payload, hash or write status, and one
    `claim_rejected` log row holding the name and no value. The field rows
    are not touched."""
    version = _move_from_pending(session, claim_id, ClaimStatus.REJECTED, seen_version)
    decision = ClaimDecision(
        claim_id=claim_id,
        claim_version=version,
        outcome=DecisionOutcome.REJECTED,
        payload=None,
        payload_hash=None,
        write_status=None,
        reviewer_name=reviewer_name,
    )
    session.add(decision)
    _flush_decision(session, claim_id)
    _log_decision(session, claim_id, version, decision.id, reviewer_name, LogAction.CLAIM_REJECTED)
    session.flush()
    return Rejection(decision.id)


def _approved_decision(
    session: Session, claim_id: uuid.UUID, version: int, *, lock: bool
) -> ApprovedDecision | None:
    query = select(ClaimDecision).where(
        ClaimDecision.claim_id == claim_id,
        ClaimDecision.claim_version == version,
        ClaimDecision.outcome == DecisionOutcome.APPROVED,
    )
    if lock:
        # FOR NO KEY UPDATE: the save changes no key column (spec 0009).
        query = query.with_for_update(key_share=True)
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


@dataclass(frozen=True)
class LockedClaim:
    """The claim's status and version and its approved decision, read under
    the save's locks, so every save decision comes from these rows."""

    status: ClaimStatus
    version: int
    decision: ApprovedDecision | None


def lock_claim_and_decision(session: Session, claim_id: uuid.UUID) -> LockedClaim | None:
    """The save's locks, in the one lock order (spec 0009, The save, step 1):
    the claim row, then the approved decision for its current version, both
    `FOR NO KEY UPDATE`. That still conflicts with the approve's and a version
    bump's `UPDATE` of the claim, so two saves, or a save and a bump, run one
    after the other, but it does not block inserts into tables that reference
    the claim (AC-9); `FOR UPDATE` would. None if there is no such claim."""
    claim = session.execute(
        select(Claim.status, Claim.version)
        .where(Claim.id == claim_id)
        .with_for_update(key_share=True)
    ).one_or_none()
    if claim is None:
        return None
    status, version = claim
    return LockedClaim(status, version, _approved_decision(session, claim_id, version, lock=True))


@dataclass(frozen=True)
class DecisionFacts:
    """Who decided the claim's current version, how and when, for any outcome."""

    outcome: DecisionOutcome
    reviewer_name: str
    decided_at: datetime


@dataclass(frozen=True)
class ReviewView:
    """Everything the claim pages show, read in one session."""

    id: uuid.UUID
    status: ClaimStatus
    version: int
    lines: list[str]
    fields: list[FieldView]
    decision: ApprovedDecision | None
    decided: DecisionFacts | None


def _decision_facts(session: Session, claim_id: uuid.UUID, version: int) -> DecisionFacts | None:
    row = session.execute(
        select(ClaimDecision.outcome, ClaimDecision.reviewer_name, ClaimDecision.decided_at).where(
            ClaimDecision.claim_id == claim_id, ClaimDecision.claim_version == version
        )
    ).one_or_none()
    return None if row is None else DecisionFacts(*row)


def read_review(session: Session, claim_id: uuid.UUID) -> ReviewView:
    """The claim, its current document's lines in order, its fields with the
    cited text (the `read_claim` logic), its approved decision if any, and
    who decided it, for any outcome."""
    if session.get(Claim, claim_id) is None:
        raise ReviewClaimNotFound()
    claim = read_claim(session, claim_id)
    source = load_extraction_input(session, claim_id)
    decision = _approved_decision(session, claim_id, claim.version, lock=False)
    decided = _decision_facts(session, claim_id, claim.version)
    return ReviewView(
        claim.id, claim.status, claim.version, source.units, claim.fields, decision, decided
    )


def claim_exists(session: Session, claim_id: uuid.UUID) -> bool:
    """For the `GET` of an action path, which answers 404 or a redirect."""
    return session.get(Claim, claim_id) is not None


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


def mark_conflict(session: Session, decision_id: uuid.UUID) -> None:
    """The decision to `conflict` (spec 0009, AC-13, AC-14), in its own
    transaction after the failed save rolled back, guarded on `pending`. It
    locks only the decision and touches no claim row, so it cannot deadlock
    with the claim first lock order."""
    session.execute(
        update(ClaimDecision)
        .where(ClaimDecision.id == decision_id, ClaimDecision.write_status == WriteStatus.PENDING)
        .values(write_status=WriteStatus.CONFLICT)
    )
