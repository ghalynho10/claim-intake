"""A save that can never succeed ends in `conflict` (spec 0009, AC-13,
AC-14), on real Postgres. The two conflict cases themselves are in
`test_review_db.py`; this file holds the rules around them."""

import uuid

import pytest
from sqlalchemy import Engine, delete
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from claim_intake.claims_system.client import NewRecord, PostgresClaimsSystem
from claim_intake.claims_system.models import ClaimRecord
from claim_intake.db.review import approve_claim, mark_conflict
from claim_intake.db.states import ClaimStatus, WriteStatus
from claim_intake.fields import FieldName
from claim_intake.graph.save import SaveOutcome, save_approved
from claim_intake.payload import build_payload, payload_hash
from conftest import LogCollector
from review_helpers import (
    claim_row,
    decisions,
    delete_claim,
    make_pending_claim,
    record_count,
    records,
)

MARKER = "conflict-marking-failure-5b2e"


def _approved_with_a_squatter(db_session: Session) -> uuid.UUID:
    """An approved claim whose decision key is already used with another hash."""
    claim_id = make_pending_claim(db_session)
    approval = approve_claim(db_session, claim_id, "Dana", {}, seen_version=1)
    other = build_payload(dict.fromkeys(FieldName, "someone else's value"))
    squatter = NewRecord(uuid.uuid4(), 1, other, payload_hash(other), str(approval.decision_id))
    PostgresClaimsSystem().write(db_session, squatter)
    db_session.flush()
    return claim_id


def test_a_failed_marking_is_failed_and_the_next_save_heals(
    db_session: Session,
    sessions: sessionmaker[Session],
    app_log: LogCollector,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the conflict cannot be recorded, the outcome is `failed` and the
    decision stays `pending`; the next save meets the conflict again and
    records it."""
    # covers: spec 0009 AC-13
    claim_id = _approved_with_a_squatter(db_session)

    def failing_mark(session: Session, decision_id: uuid.UUID) -> None:
        raise OperationalError("UPDATE claim_decision", {}, Exception(MARKER))

    monkeypatch.setattr("claim_intake.graph.save.mark_conflict", failing_mark)
    assert save_approved(sessions, PostgresClaimsSystem(), claim_id) is SaveOutcome.FAILED
    [decision] = decisions(db_session, claim_id)
    assert decision.write_status is WriteStatus.PENDING

    monkeypatch.undo()
    assert save_approved(sessions, PostgresClaimsSystem(), claim_id) is SaveOutcome.CONFLICT
    [decision] = decisions(db_session, claim_id)
    assert decision.write_status is WriteStatus.CONFLICT

    events = [r.event_data for r in app_log.events("review.save_outcome")]
    assert events == [
        {"outcome": "failed", "error_type": "OperationalError"},
        {"outcome": "conflict", "error_type": "IdempotencyConflict"},
    ]
    for record in app_log.records:
        assert MARKER not in record.getMessage()
        assert MARKER not in str(getattr(record, "event_data", ""))


def test_the_conflict_log_carries_no_key_hash_or_value(
    db_session: Session, sessions: sessionmaker[Session], app_log: LogCollector
) -> None:
    # covers: spec 0009 AC-13 (the log names the error class only)
    claim_id = _approved_with_a_squatter(db_session)
    [decision] = decisions(db_session, claim_id)

    assert save_approved(sessions, PostgresClaimsSystem(), claim_id) is SaveOutcome.CONFLICT

    [event] = app_log.events("review.save_outcome")
    text = f"{event.getMessage()} {event.event_data}"
    assert decision.payload_hash is not None
    assert str(decision.id) not in text
    assert decision.payload_hash[:12] not in text
    assert "Ana Ruiz" not in text and "P-100" not in text


@pytest.mark.parametrize("status", [WriteStatus.WRITTEN, WriteStatus.STALE, WriteStatus.CONFLICT])
def test_mark_conflict_moves_only_a_pending_decision(
    db_session: Session, status: WriteStatus
) -> None:
    # covers: spec 0009 AC-13 (guarded on `write_status = 'pending'`)
    claim_id = make_pending_claim(db_session)
    approve_claim(db_session, claim_id, "Dana", {}, seen_version=1)
    [decision] = decisions(db_session, claim_id)
    decision.write_status = status
    db_session.flush()

    mark_conflict(db_session, decision.id)

    [decision] = decisions(db_session, claim_id)
    assert decision.write_status is status


def test_a_conflict_leaves_other_records_alone(
    db_session: Session, sessions: sessionmaker[Session]
) -> None:
    # covers: spec 0009 AC-13 (no second record)
    claim_id = _approved_with_a_squatter(db_session)
    before = record_count(db_session)
    save_approved(sessions, PostgresClaimsSystem(), claim_id)
    assert record_count(db_session) == before


@pytest.mark.parametrize("conflict", ["same_key_other_hash", "same_version_other_key"])
def test_the_conflict_state_is_committed_after_the_save_rolls_back(
    engine: Engine, conflict: str
) -> None:
    """With real commits, not the savepoints the other tests share: the save's
    own transaction rolls back, and `conflict` is still there for a session
    that opens afterwards, so it was committed on its own."""
    # covers: spec 0009 AC-13 (same key, other hash), AC-14 (same version, other key)
    other = build_payload(dict.fromkeys(FieldName, "someone else's value"))
    with Session(engine) as session:
        claim_id = make_pending_claim(session)
        approval = approve_claim(session, claim_id, "Dana", {}, seen_version=1)
        if conflict == "same_key_other_hash":
            squatter_claim, key = uuid.uuid4(), str(approval.decision_id)
        else:
            squatter_claim, key = claim_id, "another-key"
        PostgresClaimsSystem().write(
            session, NewRecord(squatter_claim, 1, other, payload_hash(other), key)
        )
        session.commit()
    each_own_session = sessionmaker(engine, expire_on_commit=False)
    try:
        assert save_approved(each_own_session, PostgresClaimsSystem(), claim_id) is (
            SaveOutcome.CONFLICT
        )
        with Session(engine) as fresh:
            [decision] = decisions(fresh, claim_id)
            assert decision.write_status is WriteStatus.CONFLICT
            assert claim_row(fresh, claim_id).status is ClaimStatus.APPROVED
            assert len(records(fresh, squatter_claim)) == 1
            assert len(records(fresh, claim_id)) == (1 if squatter_claim == claim_id else 0)
        assert save_approved(each_own_session, PostgresClaimsSystem(), claim_id) is (
            SaveOutcome.NOTHING_TO_SAVE
        )
    finally:
        with Session(engine) as session:
            session.execute(delete(ClaimRecord).where(ClaimRecord.claim_id == squatter_claim))
            delete_claim(session, claim_id)
            session.commit()
