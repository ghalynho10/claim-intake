"""The approval transaction and the save step against real Postgres
(spec 0005, AC-3, AC-4, AC-6, AC-8)."""

import threading
import time
import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import Engine, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from claim_intake.claims_system.client import NewRecord, PostgresClaimsSystem, WriteResult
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
from claim_intake.payload import build_payload, payload_hash
from conftest import LogCollector
from review_helpers import (
    FOUND,
    claim_row,
    decisions,
    delete_claim,
    field_rows,
    log_rows,
    make_pending_claim,
    record_count,
    records,
)


def _set_status(session: Session, claim_id: uuid.UUID, status: ClaimStatus) -> None:
    session.execute(update(Claim).where(Claim.id == claim_id).values(status=status))
    session.flush()


# --- the approval (AC-3) ----------------------------------------------------


def test_approval_records_the_decision_in_one_go(db_session: Session) -> None:
    claim_id = make_pending_claim(db_session)

    approval = approve_claim(db_session, claim_id, "Dana Reviewer", {}, seen_version=1)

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
        approve_claim(db_session, claim_id, "Dana", {}, seen_version=1)

    assert claim_row(db_session, claim_id).status is status
    assert decisions(db_session, claim_id) == []
    assert log_rows(db_session, claim_id) == []
    assert records(db_session, claim_id) == []


def test_a_second_approval_is_refused(db_session: Session) -> None:
    claim_id = make_pending_claim(db_session)
    approve_claim(db_session, claim_id, "Dana", {}, seen_version=1)

    with pytest.raises(NotPendingReview), db_session.begin_nested():
        approve_claim(db_session, claim_id, "Eli", {}, seen_version=1)

    [decision] = decisions(db_session, claim_id)
    assert decision.reviewer_name == "Dana"


def test_a_failed_log_insert_rolls_the_whole_approval_back(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The `claim_approved` row breaks its CHECK (no decision id), so nothing commits."""
    claim_id = make_pending_claim(db_session)

    def broken_log(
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
                decision_id=None,
                reviewer_name=reviewer,
            )
        )

    monkeypatch.setattr(review, "_log_decision", broken_log)
    with pytest.raises(IntegrityError), db_session.begin_nested():
        approve_claim(db_session, claim_id, "Dana", {}, seen_version=1)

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
    # covers: spec 0009 AC-10 (one after the other), AC-11
    claim_id = make_pending_claim(db_session)
    approval = approve_claim(db_session, claim_id, "Dana", {}, seen_version=1)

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
    approve_claim(db_session, claim_id, "Dana", {}, seen_version=1)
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


def test_decision_log_and_record_carry_the_claims_current_version(
    db_session: Session, sessions: sessionmaker[Session]
) -> None:
    """covers: AC-3, AC-4. The version is read in the approval transaction, not assumed to be 1."""
    claim_id = make_pending_claim(db_session)
    db_session.execute(update(Claim).where(Claim.id == claim_id).values(version=3))
    db_session.flush()

    approve_claim(db_session, claim_id, "Dana", {FieldName.VEHICLE_YEAR: "2019"}, seen_version=3)
    assert save_approved(sessions, PostgresClaimsSystem(), claim_id) is SaveOutcome.SAVED

    assert claim_row(db_session, claim_id).version == 3
    [decision] = decisions(db_session, claim_id)
    assert decision.claim_version == 3
    assert {log.claim_version for log in log_rows(db_session, claim_id)} == {3}
    [record] = records(db_session, claim_id)
    assert record.claim_version == 3


def test_save_writes_nothing_once_the_claim_has_left_approved(
    db_session: Session, sessions: sessionmaker[Session]
) -> None:
    """covers: AC-6. A pending decision alone is not enough: the claim must be `approved`."""
    claim_id = make_pending_claim(db_session)
    approve_claim(db_session, claim_id, "Dana", {}, seen_version=1)
    _set_status(db_session, claim_id, ClaimStatus.REJECTED)

    assert save_approved(sessions, PostgresClaimsSystem(), claim_id) is (
        SaveOutcome.NOTHING_TO_SAVE
    )

    assert records(db_session, claim_id) == []
    [decision] = decisions(db_session, claim_id)
    assert decision.write_status is WriteStatus.PENDING
    assert claim_row(db_session, claim_id).status is ClaimStatus.REJECTED


@pytest.mark.parametrize("conflict", ["same_key_other_hash", "same_version_other_key"])
def test_a_claims_system_conflict_marks_the_decision_conflict(
    db_session: Session,
    sessions: sessionmaker[Session],
    app_log: LogCollector,
    conflict: str,
) -> None:
    """covers: spec 0005 AC-7, replaced by spec 0009 AC-13 and AC-14. Both
    conflicts roll the save back, write no second record, and end the decision
    in `conflict` (committed) with the outcome `conflict`, never a silent
    success and no longer `failed`. The log names the error class only, and a
    later save finds nothing to write."""
    claim_id = make_pending_claim(db_session)
    approval = approve_claim(db_session, claim_id, "Dana", {}, seen_version=1)
    other = build_payload(dict.fromkeys(FieldName, "someone else's value"))
    if conflict == "same_key_other_hash":
        # Another claim already holds this decision's key with a different payload.
        squatter = NewRecord(uuid.uuid4(), 1, other, payload_hash(other), str(approval.decision_id))
        expected_error, own_records = "IdempotencyConflict", 0
    else:
        # This claim version already has a record, under some other key.
        squatter = NewRecord(claim_id, 1, other, payload_hash(other), "another-key")
        expected_error, own_records = "RecordAlreadyExists", 1
    PostgresClaimsSystem().write(db_session, squatter)
    db_session.flush()
    total = record_count(db_session)

    assert save_approved(sessions, PostgresClaimsSystem(), claim_id) is SaveOutcome.CONFLICT

    assert claim_row(db_session, claim_id).status is ClaimStatus.APPROVED
    [decision] = decisions(db_session, claim_id)
    assert decision.write_status is WriteStatus.CONFLICT
    assert len(records(db_session, claim_id)) == own_records
    assert record_count(db_session) == total
    [outcome] = app_log.events("review.save_outcome")
    assert outcome.event_data == {"outcome": "conflict", "error_type": expected_error}

    assert save_approved(sessions, PostgresClaimsSystem(), claim_id) is (
        SaveOutcome.NOTHING_TO_SAVE
    )
    assert record_count(db_session) == total
    [decision] = decisions(db_session, claim_id)
    assert decision.write_status is WriteStatus.CONFLICT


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
                    approve_claim(session, committed_claim, name, {}, seen_version=1)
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


# --- two saves at once (AC-6, AC-8) -----------------------------------------


class _SlowClaimsSystem(PostgresClaimsSystem):
    """Holds the save transaction open after the insert, so the other save
    reaches `lock_claim_and_decision` while this one still owns the locks."""

    def write(self, session: Session, record: NewRecord) -> WriteResult:
        result = super().write(session, record)
        time.sleep(0.3)
        return result


def test_two_saves_at_once_write_one_record(engine: Engine, committed_claim: uuid.UUID) -> None:
    """The graph's save and a Retry (or two Retries) racing on one approved claim:
    the second waits on `FOR NO KEY UPDATE`, then sees the decision written. Without the
    lock both would report SAVED off the idempotent insert."""
    # covers: spec 0009 AC-10 (at the same time)
    with Session(engine) as session, session.begin():
        approve_claim(session, committed_claim, "Dana", {}, seen_version=1)
    each_own_session = sessionmaker(engine, expire_on_commit=False)
    barrier = threading.Barrier(2)
    outcomes: list[SaveOutcome] = []
    lock = threading.Lock()

    def save() -> None:
        barrier.wait()
        outcome = save_approved(each_own_session, _SlowClaimsSystem(), committed_claim)
        with lock:
            outcomes.append(outcome)

    threads = [threading.Thread(target=save) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert sorted(outcomes) == sorted([SaveOutcome.SAVED, SaveOutcome.ALREADY_SAVED])
    with Session(engine) as session:
        assert len(records(session, committed_claim)) == 1
        assert claim_row(session, committed_claim).status is ClaimStatus.SAVED
        [decision] = decisions(session, committed_claim)
        assert decision.write_status is WriteStatus.WRITTEN
