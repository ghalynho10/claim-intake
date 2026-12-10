"""The save step: an approved decision to the claims system (spec 0005).

One function serves the graph's `save` node, the direct fallback when there is
no paused thread, and Retry, so the success path and the recovery path cannot
drift apart. It writes only for an `approved` claim whose decision write is
`pending`, and it writes the decision's own payload and hash, never the field
rows, so an edit after the approval never reaches the claims system.
"""

import logging
import uuid
from enum import StrEnum

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from claim_intake.claims_system.client import ClaimsSystemClient, ClaimsSystemError, NewRecord
from claim_intake.db.review import lock_claim_and_decision, mark_saved
from claim_intake.db.states import ClaimStatus, WriteStatus
from claim_intake.logging import log_event

logger = logging.getLogger(__name__)


class SaveOutcome(StrEnum):
    SAVED = "saved"
    ALREADY_SAVED = "already_saved"
    NOTHING_TO_SAVE = "nothing_to_save"
    FAILED = "failed"


def _save(session: Session, client: ClaimsSystemClient, claim_id: uuid.UUID) -> SaveOutcome:
    # Every check reads the locked rows, so a save that waited behind another
    # save or a version bump sees what that one did (spec 0009, AC-8).
    locked = lock_claim_and_decision(session, claim_id)
    if locked is None or locked.decision is None:
        return SaveOutcome.NOTHING_TO_SAVE
    decision = locked.decision
    if decision.write_status == WriteStatus.WRITTEN:
        return SaveOutcome.ALREADY_SAVED
    # The decision lookup already uses the current version; the version check
    # is explicit so the contract holds if that lookup ever changes.
    if (
        decision.write_status != WriteStatus.PENDING
        or locked.status != ClaimStatus.APPROVED
        or decision.claim_version != locked.version
    ):
        return SaveOutcome.NOTHING_TO_SAVE
    # The decision's own payload and hash, built once at the approval and
    # never updated, so the hash is not recomputed here.
    client.write(
        session,
        NewRecord(
            claim_id=claim_id,
            claim_version=decision.claim_version,
            payload=decision.payload,
            payload_hash=decision.payload_hash,
            idempotency_key=str(decision.id),
        ),
    )
    mark_saved(session, decision.id, claim_id)
    return SaveOutcome.SAVED


def save_approved(
    sessions: sessionmaker[Session], client: ClaimsSystemClient, claim_id: uuid.UUID
) -> SaveOutcome:
    """Save in one transaction and say how it ended.

    A claims system error (an idempotency conflict included) or a database
    error from the lock, the status read or `mark_saved` rolls the transaction
    back and returns `FAILED`: it never raises for a write error, so the
    graph's `save` node never raises for one either, and a stored approval
    shows as a save to retry, not a bare 500. The log carries the outcome and
    the error's class name, never its message.
    """
    try:
        with sessions.begin() as session:
            outcome = _save(session, client, claim_id)
    except (ClaimsSystemError, SQLAlchemyError) as error:
        log_event(
            logger,
            "review.save_outcome",
            outcome=SaveOutcome.FAILED.value,
            error_type=type(error).__name__,
        )
        return SaveOutcome.FAILED
    log_event(logger, "review.save_outcome", outcome=outcome.value)
    return outcome
