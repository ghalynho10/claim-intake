"""A claims system client that fails on purpose, for the failed save tests.

It wraps the real Postgres client rather than keeping records in memory,
because an in memory record would not roll back with the session, and every
test that checks records must see what the database holds.
"""

import uuid

from sqlalchemy.orm import Session

from claim_intake.claims_system.client import (
    ClaimsSystemClient,
    ClaimsSystemError,
    NewRecord,
    SavedRecord,
    WriteResult,
)

# Tests assert this text never reaches a page or a log line.
FAIL_MARKER = "fake-claims-system-failure-7f3a"


class FailingClaimsSystem:
    """Fails its first `failures` writes with `ClaimsSystemError`, then delegates."""

    def __init__(self, inner: ClaimsSystemClient, failures: int = 1) -> None:
        self.inner = inner
        self.failures = failures
        self.write_calls = 0

    def write(self, session: Session, record: NewRecord) -> WriteResult:
        self.write_calls += 1
        if self.failures > 0:
            self.failures -= 1
            raise ClaimsSystemError(FAIL_MARKER)
        return self.inner.write(session, record)

    def read(self, session: Session, claim_id: uuid.UUID, claim_version: int) -> SavedRecord | None:
        return self.inner.read(session, claim_id, claim_version)
