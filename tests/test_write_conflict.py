"""A save that can never succeed ends in `conflict` (spec 0009, AC-13,
AC-14), on real Postgres. The two conflict cases themselves are in
`test_review_db.py`; this file holds the rules around them."""

import uuid

import pytest
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from claim_intake.claims_system.client import NewRecord, PostgresClaimsSystem
from claim_intake.db.review import approve_claim, mark_conflict
from claim_intake.db.states import WriteStatus
from claim_intake.fields import FieldName
from claim_intake.graph.save import SaveOutcome, save_approved
from claim_intake.payload import build_payload, payload_hash
from conftest import LogCollector
from review_helpers import decisions, make_pending_claim, record_count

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
    claim_id = _approved_with_a_squatter(db_session)
    before = record_count(db_session)
    save_approved(sessions, PostgresClaimsSystem(), claim_id)
    assert record_count(db_session) == before
