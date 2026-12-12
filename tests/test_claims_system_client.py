"""`ClaimsSystemClient` against real Postgres (spec 0005, AC-4, AC-6, AC-8).

The write lands once per idempotency key: the same key and hash is a success
with no second row, a different hash is an error, and a second record for one
claim version under another key is an error too, never a silent no op.
"""

import uuid

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from claim_intake.claims_system.client import (
    ClaimsSystemError,
    IdempotencyConflict,
    NewRecord,
    PostgresClaimsSystem,
    RecordAlreadyExists,
    WriteResult,
)
from claim_intake.claims_system.fake import FAIL_MARKER, FailingClaimsSystem
from claim_intake.claims_system.models import ClaimRecord
from claim_intake.fields import FieldName
from claim_intake.payload import build_payload, payload_hash


def _record(claim_id: uuid.UUID, key: str = "key-1", policy: str = "P-1") -> NewRecord:
    values: dict[FieldName, str | None] = dict.fromkeys(FieldName)
    values[FieldName.POLICY_NUMBER] = policy
    payload = build_payload(values)
    return NewRecord(claim_id, 1, payload, payload_hash(payload), key)


def _count(session: Session, claim_id: uuid.UUID) -> int:
    return session.execute(
        select(func.count()).where(ClaimRecord.claim_id == claim_id)
    ).scalar_one()


def test_write_then_read_returns_the_same_payload_and_hash(db_session: Session) -> None:
    client = PostgresClaimsSystem()
    record = _record(uuid.uuid4())

    assert client.write(db_session, record) is WriteResult.WRITTEN
    db_session.expire_all()
    saved = client.read(db_session, record.claim_id, 1)

    assert saved is not None
    assert saved.claim_version == 1
    assert saved.payload == record.payload
    assert saved.payload_hash == record.payload_hash == payload_hash(saved.payload)
    assert saved.written_at is not None


def test_read_of_a_missing_record_is_none(db_session: Session) -> None:
    assert PostgresClaimsSystem().read(db_session, uuid.uuid4(), 1) is None


def test_same_key_and_hash_succeeds_once(db_session: Session) -> None:
    # covers: spec 0009 AC-10 (the client alone)
    client = PostgresClaimsSystem()
    record = _record(uuid.uuid4())

    assert client.write(db_session, record) is WriteResult.WRITTEN
    assert client.write(db_session, record) is WriteResult.DUPLICATE
    assert _count(db_session, record.claim_id) == 1


def test_same_key_with_a_different_hash_raises(db_session: Session) -> None:
    client = PostgresClaimsSystem()
    claim_id = uuid.uuid4()
    client.write(db_session, _record(claim_id))

    with pytest.raises(IdempotencyConflict):
        client.write(db_session, _record(claim_id, policy="P-2"))
    assert _count(db_session, claim_id) == 1


def test_second_record_for_one_version_under_another_key_raises(db_session: Session) -> None:
    """Spec 0009, AC-14: named by the constraint in the error's diagnostics."""
    client = PostgresClaimsSystem()
    claim_id = uuid.uuid4()
    client.write(db_session, _record(claim_id, key="k1"))

    with pytest.raises(RecordAlreadyExists) as caught, db_session.begin_nested():
        client.write(db_session, _record(claim_id, key="k2"))
    assert isinstance(caught.value, ClaimsSystemError)
    assert _count(db_session, claim_id) == 1


def test_any_other_database_error_stays_a_plain_claims_system_error(db_session: Session) -> None:
    """A version below 1 breaks a CHECK, not the unique rule: not a conflict."""
    # covers: spec 0009 AC-14 (only the pinned constraint name is a conflict)
    record = _record(uuid.uuid4())
    broken = NewRecord(record.claim_id, 0, record.payload, record.payload_hash, "k0")

    with pytest.raises(ClaimsSystemError) as caught, db_session.begin_nested():
        PostgresClaimsSystem().write(db_session, broken)
    assert type(caught.value) is ClaimsSystemError


def test_failing_wrapper_fails_its_first_writes_then_delegates(db_session: Session) -> None:
    client = FailingClaimsSystem(PostgresClaimsSystem(), failures=2)
    record = _record(uuid.uuid4())

    for _ in range(2):
        with pytest.raises(ClaimsSystemError, match=FAIL_MARKER):
            client.write(db_session, record)
    assert _count(db_session, record.claim_id) == 0

    assert client.write(db_session, record) is WriteResult.WRITTEN
    assert client.write_calls == 3
    assert client.read(db_session, record.claim_id, 1) is not None
