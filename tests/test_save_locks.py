"""The save's lock order and lock level (spec 0009, AC-8, AC-9), on real
Postgres with committed rows, so separate connections really contend.

The version bump is `bump_version`, the test stand in for feature 12, which
takes the claim row before any child row, as the save does.
"""

import threading
import time
import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from claim_intake.claims_system.client import NewRecord, PostgresClaimsSystem, WriteResult
from claim_intake.db.models import Claim, DecisionLog, Document
from claim_intake.db.review import approve_claim
from claim_intake.db.states import ClaimStatus, DocumentKind, LogAction, WriteStatus
from claim_intake.graph.save import SaveOutcome, save_approved
from review_helpers import (
    bump_version,
    claim_row,
    decisions,
    delete_claim,
    make_pending_claim,
    records,
)

WAIT = 10


@pytest.fixture
def approved_claim(engine: Engine) -> Iterator[uuid.UUID]:
    """A committed approved claim with a pending decision; deleted after."""
    with Session(engine) as session:
        claim_id = make_pending_claim(session)
        approve_claim(session, claim_id, "Dana", {}, seen_version=1)
        session.commit()
    try:
        yield claim_id
    finally:
        with Session(engine) as session:
            delete_claim(session, claim_id)
            session.commit()


def _wait_for_a_lock_wait(engine: Engine) -> None:
    """Until some session waits on a lock, so the interleaving is the one meant."""
    deadline = time.monotonic() + WAIT
    with engine.connect() as conn:
        while time.monotonic() < deadline:
            if conn.execute(text("SELECT count(*) FROM pg_locks WHERE NOT granted")).scalar_one():
                return
            time.sleep(0.02)
    raise AssertionError("no session ever waited on a lock")


class _HeldClaimsSystem(PostgresClaimsSystem):
    """Holds the save's transaction open inside `write`, after its locks are
    taken, until the test releases it."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def write(self, session: Session, record: NewRecord) -> WriteResult:
        self.entered.set()
        assert self.release.wait(WAIT), "the test never released the save"
        return super().write(session, record)


def _save_in_thread(
    engine: Engine, client: PostgresClaimsSystem, claim_id: uuid.UUID, out: list[SaveOutcome]
) -> threading.Thread:
    sessions = sessionmaker(engine, expire_on_commit=False)
    thread = threading.Thread(target=lambda: out.append(save_approved(sessions, client, claim_id)))
    thread.start()
    return thread


# --- AC-8: the lock order ---------------------------------------------------------


@pytest.mark.parametrize("to", [ClaimStatus.PENDING_REVIEW, ClaimStatus.EXTRACTING])
def test_a_save_that_waited_behind_a_bump_writes_nothing(
    engine: Engine, approved_claim: uuid.UUID, to: ClaimStatus
) -> None:
    """The bump holds the claim row; the save blocks on its first lock, then
    reads version 2 and finds no approved decision for it."""
    # covers: spec 0009 AC-8
    outcomes: list[SaveOutcome] = []
    with Session(engine) as bump, bump.begin():
        bump_version(bump, approved_claim, to=to)
        thread = _save_in_thread(engine, PostgresClaimsSystem(), approved_claim, outcomes)
        _wait_for_a_lock_wait(engine)
    thread.join(timeout=WAIT * 3)

    assert outcomes == [SaveOutcome.NOTHING_TO_SAVE]
    with Session(engine) as session:
        assert records(session, approved_claim) == []
        claim = claim_row(session, approved_claim)
        assert (claim.status, claim.version) == (to, 2)
        [decision] = decisions(session, approved_claim)
        assert decision.write_status is WriteStatus.STALE


def test_a_bump_that_waited_behind_a_save_finds_it_written(
    engine: Engine, approved_claim: uuid.UUID
) -> None:
    """The other interleaving: the save holds the claim and decision rows; the
    bump blocks on the claim row, then runs after the save commits. Same lock
    order on both sides, so no deadlock error either way."""
    # covers: spec 0009 AC-8
    client = _HeldClaimsSystem()
    outcomes: list[SaveOutcome] = []
    thread = _save_in_thread(engine, client, approved_claim, outcomes)
    assert client.entered.wait(WAIT)

    bump_done = threading.Event()

    def bump() -> None:
        with Session(engine) as session, session.begin():
            bump_version(session, approved_claim)
        bump_done.set()

    bumper = threading.Thread(target=bump)
    bumper.start()
    _wait_for_a_lock_wait(engine)
    assert not bump_done.is_set()
    client.release.set()
    thread.join(timeout=WAIT * 3)
    bumper.join(timeout=WAIT * 3)

    assert outcomes == [SaveOutcome.SAVED]
    assert bump_done.is_set()
    with Session(engine) as session:
        [record] = records(session, approved_claim)
        assert record.claim_version == 1
        [decision] = decisions(session, approved_claim)
        # Written before the bump, so the bump's stale marking passed it by.
        assert decision.write_status is WriteStatus.WRITTEN
        assert claim_row(session, approved_claim).version == 2


def test_the_save_checks_the_claims_version_under_the_lock(
    db_session: Session, sessions: sessionmaker[Session]
) -> None:
    """A pending decision for an older version is never written, even if the
    claim is `approved` again at a newer one (the late guard of AC-8)."""
    # covers: spec 0009 AC-8
    claim_id = make_pending_claim(db_session)
    approve_claim(db_session, claim_id, "Dana", {}, seen_version=1)
    bump_version(db_session, claim_id, to=ClaimStatus.APPROVED)

    assert save_approved(sessions, PostgresClaimsSystem(), claim_id) is (
        SaveOutcome.NOTHING_TO_SAVE
    )
    assert records(db_session, claim_id) == []


def test_the_save_takes_the_claim_row_before_the_decision_row(
    engine: Engine, approved_claim: uuid.UUID
) -> None:
    """Another session holds the claim row and nothing else. The save must
    wait there with the decision row still free: had it locked the decision
    first, a third session's `NOWAIT` on that row would fail. The bump tests
    above cannot tell the order apart, because the bump holds both rows."""
    # covers: spec 0009 AC-8 (the lock order itself)
    with Session(engine) as session:
        [decision] = decisions(session, approved_claim)
    outcomes: list[SaveOutcome] = []
    with Session(engine) as holder, holder.begin():
        holder.execute(
            text("SELECT 1 FROM claim WHERE id = :id FOR UPDATE"), {"id": approved_claim}
        )
        thread = _save_in_thread(engine, PostgresClaimsSystem(), approved_claim, outcomes)
        _wait_for_a_lock_wait(engine)
        with Session(engine) as probe, probe.begin():
            probe.execute(
                text("SELECT 1 FROM claim_decision WHERE id = :id FOR UPDATE NOWAIT"),
                {"id": decision.id},
            )
        assert outcomes == []
    thread.join(timeout=WAIT * 3)

    assert outcomes == [SaveOutcome.SAVED]
    with Session(engine) as session:
        assert len(records(session, approved_claim)) == 1


# --- AC-9: the lock level ----------------------------------------------------------


def _insert_children(engine: Engine, claim_id: uuid.UUID, decision_id: uuid.UUID) -> None:
    """A document for the next version and a log row naming the claim and the
    decision, from a session that gives up after a short lock wait."""
    with Session(engine) as session, session.begin():
        session.execute(text("SET LOCAL lock_timeout = '500ms'"))
        session.add(
            Document(claim_id=claim_id, claim_version=2, kind=DocumentKind.EMAIL, text="New mail")
        )
        session.add(
            DecisionLog(
                claim_id=claim_id,
                claim_version=1,
                action=LogAction.CLAIM_APPROVED,
                decision_id=decision_id,
                reviewer_name="Dana",
            )
        )
        session.flush()
        session.rollback()


def test_a_save_holding_its_locks_does_not_block_child_inserts(
    engine: Engine, approved_claim: uuid.UUID
) -> None:
    # covers: spec 0009 AC-9
    client = _HeldClaimsSystem()
    outcomes: list[SaveOutcome] = []
    thread = _save_in_thread(engine, client, approved_claim, outcomes)
    try:
        assert client.entered.wait(WAIT)
        with Session(engine) as session:
            [decision] = decisions(session, approved_claim)
        # Would raise LockNotAvailable after 500 ms if the save held FOR UPDATE.
        _insert_children(engine, approved_claim, decision.id)
    finally:
        client.release.set()
        thread.join(timeout=WAIT * 3)
    assert outcomes == [SaveOutcome.SAVED]


def test_the_lock_check_would_catch_for_update(engine: Engine, approved_claim: uuid.UUID) -> None:
    """The control for the test above: with `FOR UPDATE` on the claim row, the
    same inserts time out, so the test above can fail."""
    # covers: spec 0009 AC-9 (the control)
    with Session(engine) as session:
        [decision] = decisions(session, approved_claim)
    with Session(engine) as holder, holder.begin():
        holder.execute(
            text("SELECT 1 FROM claim WHERE id = :id FOR UPDATE"), {"id": approved_claim}
        )
        with pytest.raises(OperationalError) as caught:
            _insert_children(engine, approved_claim, decision.id)
    assert type(caught.value.orig).__name__ == "LockNotAvailable"
    with Session(engine) as session:
        assert session.get(Claim, approved_claim) is not None
