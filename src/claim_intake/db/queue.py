"""The claims queue, read from `claim.status` (spec 0007, AC-1) and, for an
approved claim, its decision's `write_status` (spec 0009, AC-16).

A LangGraph thread is never counted as work: a thread left paused for any
reason does not show here, only a claim's status does. Three queries, so the
page can say "Showing the latest 25 of N" without loading every closed claim.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import Select, case, func, select
from sqlalchemy.orm import Session

from claim_intake.db.models import Claim, ClaimDecision, ExtractedField
from claim_intake.db.states import ClaimStatus, DecisionOutcome, EvidenceStatus, WriteStatus
from claim_intake.fields import FieldName

# Every evidence status a reviewer should look at. Defined once: the queue's
# count uses it in SQL and the review bar imports it. Feature 9 (spec 0008)
# did not change it: a value demoted for missing evidence is stored `absent`,
# so it already counts, and a "Check by hand" flag on a found field does not.
# `evidence_status` is not nullable, so no NULL case exists.
NEEDS_ATTENTION: frozenset[EvidenceStatus] = frozenset(
    status for status in EvidenceStatus if status is not EvidenceStatus.FOUND
)

# Work first: reviews, then saves to retry, then claims still extracting.
NEEDS_ACTION: tuple[ClaimStatus, ...] = (
    ClaimStatus.PENDING_REVIEW,
    ClaimStatus.APPROVED,
    ClaimStatus.EXTRACTING,
)
CLOSED: tuple[ClaimStatus, ...] = (ClaimStatus.SAVED, ClaimStatus.REJECTED, ClaimStatus.FAILED)
CLOSED_LIMIT = 25


@dataclass(frozen=True)
class QueueRow:
    """One claim as the queue lists it. `attention` counts fields whose
    evidence needs a look; it is 0 for a claim with no fields. `write_status`
    is the approved decision's for the claim's current version, if any."""

    id: uuid.UUID
    status: ClaimStatus
    created_at: datetime
    reporter_name: str | None
    attention: int
    write_status: WriteStatus | None


@dataclass(frozen=True)
class Queue:
    needs_action: list[QueueRow]
    closed: list[QueueRow]
    closed_total: int


def _rows_query() -> Select[uuid.UUID, ClaimStatus, datetime, str | None, int, WriteStatus | None]:
    reporter = (
        select(ExtractedField.value)
        .where(
            ExtractedField.claim_id == Claim.id,
            ExtractedField.field_name == FieldName.REPORTER_NAME.value,
        )
        .scalar_subquery()
    )
    attention = (
        select(func.count())
        .select_from(ExtractedField)
        .where(
            ExtractedField.claim_id == Claim.id,
            ExtractedField.evidence_status.in_(sorted(NEEDS_ATTENTION)),
        )
        .scalar_subquery()
    )
    write_status = (
        select(ClaimDecision.write_status)
        .where(
            ClaimDecision.claim_id == Claim.id,
            ClaimDecision.claim_version == Claim.version,
            ClaimDecision.outcome == DecisionOutcome.APPROVED,
        )
        .scalar_subquery()
    )
    return select(Claim.id, Claim.status, Claim.created_at, reporter, attention, write_status)


def read_queue(session: Session) -> Queue:
    """Needs action: by status rank, then oldest first. Closed: newest change
    first (`updated_at`), at most `CLOSED_LIMIT`, with the full count."""
    rank = case({status: i for i, status in enumerate(NEEDS_ACTION)}, value=Claim.status)
    needs_action = session.execute(
        _rows_query()
        .where(Claim.status.in_(NEEDS_ACTION))
        .order_by(rank, Claim.created_at, Claim.id)
    ).all()
    closed = session.execute(
        _rows_query()
        .where(Claim.status.in_(CLOSED))
        .order_by(Claim.updated_at.desc(), Claim.id.desc())
        .limit(CLOSED_LIMIT)
    ).all()
    closed_total = session.execute(
        select(func.count()).select_from(Claim).where(Claim.status.in_(CLOSED))
    ).scalar_one()
    return Queue(
        needs_action=[QueueRow(*row) for row in needs_action],
        closed=[QueueRow(*row) for row in closed],
        closed_total=closed_total,
    )
