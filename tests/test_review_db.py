"""The approval transaction and the save step against real Postgres
(spec 0005, AC-3, AC-4, AC-6, AC-8)."""

import threading
import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import Engine, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from claim_intake.claims_system.client import PostgresClaimsSystem
from claim_intake.claims_system.fake import FailingClaimsSystem
from claim_intake.db import review
from claim_intake.db.models import Claim, DecisionLog, ExtractedField
from claim_intake.db.review import NotPendingReview, approve_claim
from claim_intake.db.states import (
    ClaimStatus,
    DecisionOutcome,
    LogAction,
    ReviewStatus,
    ValueOrigin,
    WriteStatus,
)
from claim_intake.fields import FieldName
from claim_intake.graph.save import SaveOutcome, save_approved
from claim_intake.payload import payload_hash
from review_helpers import (
    FOUND,
    claim_row,
    decisions,
    delete_claim,
    field_rows,
    log_rows,
    make_pending_claim,
    records,
)


def _set_status(session: Session, claim_id: uuid.UUID, status: ClaimStatus) -> None:
    session.execute(update(Claim).where(Claim.id == claim_id).values(status=status))
    session.flush()


# --- the approval (AC-3) ----------------------------------------------------


def test_approval_records_the_decision_in_one_go(db_session: Session) -> None:
    claim_id = make_pending_claim(db_session)

    approval = approve_claim(db_session, claim_id, "Dana Reviewer", {})

    claim = claim_row(db_session, claim_id)
    assert claim.status is ClaimStatus.APPROVED
    assert claim.version == 1

    [decision] = decisions(db_session, claim_id)
    assert decision.id == approval.decision_id
    assert decision.outcome is DecisionOutcome.APPROVED
    assert decision.claim_version == 1
    assert decision.write_status is WriteStatus.PENDING
    assert decision.reviewer_name == "Dana Reviewer"
    assert decision.payload is not None
    # jsonb reorders keys, so the stored payload is compared as a set of names.
    assert set(decision.payload) == {f.value for f in FieldName}
    for name in FieldName:
        expected = FOUND[name][0] if name in FOUND else None
        assert decision.payload[name.value] == expected
    assert decision.payload_hash == payload_hash(decision.payload)

    rows = field_rows(db_session, claim_id)
    assert {row.review_status for row in rows.values()} == {ReviewStatus.APPROVED}
    assert {row.value_origin for row in rows.values()} == {ValueOrigin.MODEL_PROPOSED}

    [log] = log_rows(db_session, claim_id)
    assert log.action is LogAction.CLAIM_APPROVED
    assert log.decision_id == decision.id
    assert log.reviewer_name == "Dana Reviewer"
    assert log.claim_version == 1
    assert log.field_name is None


@pytest.mark.parametrize(
    "status",
    [ClaimStatus.SAVED, ClaimStatus.FAILED, ClaimStatus.EXTRACTING, ClaimStatus.APPROVED],
)
def test_approving_a_claim_not_pending_review_changes_nothing(
    db_session: Session, status: ClaimStatus
) -> None:
    claim_id = make_pending_claim(db_session)
    _set_status(db_session, claim_id, status)

    with pytest.raises(NotPendingReview), db_session.begin_nested():
        approve_claim(db_session, claim_id, "Dana", {})

    assert claim_row(db_session, claim_id).status is status
    assert decisions(db_session, claim_id) == []
    assert log_rows(db_session, claim_id) == []
    assert records(db_session, claim_id) == []


def test_a_second_approval_is_refused(db_session: Session) -> None:
    claim_id = make_pending_claim(db_session)
    approve_claim(db_session, claim_id, "Dana", {})

    with pytest.raises(NotPendingReview), db_session.begin_nested():
        approve_claim(db_session, claim_id, "Eli", {})

    [decision] = decisions(db_session, claim_id)
    assert decision.reviewer_name == "Dana"


def test_a_failed_log_insert_rolls_the_whole_approval_back(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The `claim_approved` row breaks its CHECK (no decision id), so nothing commits."""
    claim_id = make_pending_claim(db_session)

    def broken_log(
        session: Session, claim_id: uuid.UUID, version: int, decision_id: uuid.UUID, reviewer: str
    ) -> None:
        session.add(
            DecisionLog(
                claim_id=claim_id,
                claim_version=version,
                action=LogAction.CLAIM_APPROVED,
                decision_id=None,
                reviewer_name=reviewer,
            )
        )

    monkeypatch.setattr(review, "_log_approval", broken_log)
    with pytest.raises(IntegrityError), db_session.begin_nested():
        approve_claim(db_session, claim_id, "Dana", {})

    assert claim_row(db_session, claim_id).status is ClaimStatus.PENDING_REVIEW
    assert {r.review_status for r in field_rows(db_session, claim_id).values()} == {
        ReviewStatus.PENDING
    }
    assert decisions(db_session, claim_id) == []
    assert log_rows(db_session, claim_id) == []


# --- the save (AC-4, AC-6, AC-8) --------------------------------------------


def test_save_writes_the_decision_once(
    db_session: Session, sessions: sessionmaker[Session]
) -> None:
    claim_id = make_pending_claim(db_session)
    approval = approve_claim(db_session, claim_id, "Dana", {})

    assert save_approved(sessions, PostgresClaimsSystem(), claim_id) is SaveOutcome.SAVED

    assert claim_row(db_session, claim_id).status is ClaimStatus.SAVED
    [decision] = decisions(db_session, claim_id)
    assert decision.write_status is WriteStatus.WRITTEN
    [record] = records(db_session, claim_id)
    assert record.idempotency_key == str(approval.decision_id)
    assert record.claim_version == decision.claim_version
    assert record.payload == decision.payload
    assert record.payload_hash == decision.payload_hash == payload_hash(record.payload)

    assert save_approved(sessions, PostgresClaimsSystem(), claim_id) is SaveOutcome.ALREADY_SAVED
    assert len(records(db_session, claim_id)) == 1


def test_save_with_no_decision_writes_nothing(
    db_session: Session, sessions: sessionmaker[Session]
) -> None:
    claim_id = make_pending_claim(db_session)
    outcome = save_approved(sessions, PostgresClaimsSystem(), claim_id)
    assert outcome is SaveOutcome.NOTHING_TO_SAVE
    assert claim_row(db_session, claim_id).status is ClaimStatus.PENDING_REVIEW
    assert records(db_session, claim_id) == []


def test_save_of_an_unknown_claim_writes_nothing(sessions: sessionmaker[Session]) -> None:
    assert save_approved(sessions, PostgresClaimsSystem(), uuid.uuid4()) is (
        SaveOutcome.NOTHING_TO_SAVE
    )


def test_a_failed_save_leaves_the_approval_and_retry_writes_the_stored_payload(
    db_session: Session, sessions: sessionmaker[Session]
) -> None:
    claim_id = make_pending_claim(db_session)
    approve_claim(db_session, claim_id, "Dana", {})
    client = FailingClaimsSystem(PostgresClaimsSystem(), failures=1)

    assert save_approved(sessions, client, claim_id) is SaveOutcome.FAILED
    assert claim_row(db_session, claim_id).status is ClaimStatus.APPROVED
    [decision] = decisions(db_session, claim_id)
    assert decision.write_status is WriteStatus.PENDING
    assert records(db_session, claim_id) == []

    # A field edited after the approval must not reach the claims system.
    db_session.execute(
        update(ExtractedField)
        .where(
            ExtractedField.claim_id == claim_id,
            ExtractedField.field_name == FieldName.POLICY_NUMBER.value,
        )
        .values(value="EDITED-LATER")
    )
    db_session.flush()

    assert save_approved(sessions, client, claim_id) is SaveOutcome.SAVED
    [record] = records(db_session, claim_id)
    assert record.payload == decision.payload
    assert record.payload["policy_number"] == "P-100"
    assert record.payload_hash == decision.payload_hash
    assert record.idempotency_key == str(decision.id)
    assert claim_row(db_session, claim_id).status is ClaimStatus.SAVED

    assert save_approved(sessions, client, claim_id) is SaveOutcome.ALREADY_SAVED
    assert len(records(db_session, claim_id)) == 1


# --- two approvals at once (AC-6) -------------------------------------------


@pytest.fixture
def committed_claim(engine: Engine) -> Iterator[uuid.UUID]:
    """A committed pending claim, so two connections can race on it; deleted after."""
    with Session(engine) as session:
        claim_id = make_pending_claim(session)
        session.commit()
    try:
        yield claim_id
    finally:
        with Session(engine) as session:
            delete_claim(session, claim_id)
            session.commit()


def test_two_approvals_at_once_make_one_decision(
    engine: Engine, committed_claim: uuid.UUID
) -> None:
    barrier = threading.Barrier(2)
    results: list[str] = []
    lock = threading.Lock()

    def approve(name: str) -> None:
        with Session(engine) as session:
            barrier.wait()
            try:
                with session.begin():
                    approve_claim(session, committed_claim, name, {})
                outcome = "approved"
            except NotPendingReview:
                outcome = "refused"
        with lock:
            results.append(outcome)

    threads = [threading.Thread(target=approve, args=(n,)) for n in ("Dana", "Eli")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert sorted(results) == ["approved", "refused"]
    with Session(engine) as session:
        assert len(decisions(session, committed_claim)) == 1
        assert claim_row(session, committed_claim).status is ClaimStatus.APPROVED
