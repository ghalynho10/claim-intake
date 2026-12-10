"""`ClaimsSystemClient`: the one way into the simulated claims system (spec 0005).

The port takes the caller's session, so the record and the decision that
caused it commit together. That guarantee holds only because the claims system
shares the database; a separate system later would need an outbox and a
different port. Writes are idempotent by key (spec 0002): the same key with
the same hash is a success without a second row, a different hash is an error.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from claim_intake.claims_system.models import ClaimRecord
from claim_intake.payload import Payload


class ClaimsSystemError(Exception):
    """The write did not happen. The message is fixed text unless a test sets
    a marker; callers log the class name only, never the message."""

    def __init__(self, message: str = "claims system write failed") -> None:
        super().__init__(message)


class IdempotencyConflict(ClaimsSystemError):
    """A record with this key already holds a different payload hash. Never
    retried: the same key must always carry the same payload."""

    def __init__(self) -> None:
        super().__init__("idempotency key already used with a different payload")


# The pinned name of the one record per claim version rule (spec 0002).
CLAIM_VERSION_UNIQUE = "uq_claim_record_claim_id"


class RecordAlreadyExists(ClaimsSystemError):
    """A record already holds this claim and version under another key
    (spec 0009, AC-14). Like `IdempotencyConflict`, it can never succeed."""

    def __init__(self) -> None:
        super().__init__("a record already holds this claim version under another key")


def _is_claim_version_taken(error: SQLAlchemyError) -> bool:
    """Read the constraint name from the database error's diagnostics, never
    its message."""
    diag = getattr(getattr(error, "orig", None), "diag", None)
    return (
        isinstance(error, IntegrityError)
        and diag is not None
        and diag.constraint_name == CLAIM_VERSION_UNIQUE
    )


class WriteResult(StrEnum):
    WRITTEN = "written"
    DUPLICATE = "duplicate"


@dataclass(frozen=True)
class NewRecord:
    claim_id: uuid.UUID
    claim_version: int
    payload: Payload
    payload_hash: str
    idempotency_key: str


@dataclass(frozen=True)
class SavedRecord:
    claim_version: int
    payload: Payload
    payload_hash: str
    written_at: datetime


class ClaimsSystemClient(Protocol):
    """Write one approved record, and read a claim's record back."""

    def write(self, session: Session, record: NewRecord) -> WriteResult: ...

    def read(
        self, session: Session, claim_id: uuid.UUID, claim_version: int
    ) -> SavedRecord | None: ...


class PostgresClaimsSystem:
    """The real client: the `claims_system.claim_record` table, through the
    caller's session."""

    def write(self, session: Session, record: NewRecord) -> WriteResult:
        """Insert once per key. A collision on (claim_id, claim_version) under a
        different key is not covered by the ON CONFLICT clause, so it raises
        `RecordAlreadyExists`, never a silent no op. Any other database error
        is a plain `ClaimsSystemError`."""
        try:
            inserted = session.execute(
                insert(ClaimRecord)
                .values(
                    claim_id=record.claim_id,
                    claim_version=record.claim_version,
                    payload=record.payload,
                    payload_hash=record.payload_hash,
                    idempotency_key=record.idempotency_key,
                )
                .on_conflict_do_nothing(constraint="uq_claim_record_idempotency_key")
                .returning(ClaimRecord.id)
            ).scalar_one_or_none()
            if inserted is not None:
                return WriteResult.WRITTEN
            stored_hash = session.execute(
                select(ClaimRecord.payload_hash).where(
                    ClaimRecord.idempotency_key == record.idempotency_key
                )
            ).scalar_one()
        except SQLAlchemyError as error:
            if _is_claim_version_taken(error):
                raise RecordAlreadyExists() from error
            raise ClaimsSystemError() from error
        if stored_hash != record.payload_hash:
            raise IdempotencyConflict()
        return WriteResult.DUPLICATE

    def read(self, session: Session, claim_id: uuid.UUID, claim_version: int) -> SavedRecord | None:
        row = session.execute(
            select(ClaimRecord).where(
                ClaimRecord.claim_id == claim_id, ClaimRecord.claim_version == claim_version
            )
        ).scalar_one_or_none()
        if row is None:
            return None
        return SavedRecord(row.claim_version, dict(row.payload), row.payload_hash, row.written_at)
