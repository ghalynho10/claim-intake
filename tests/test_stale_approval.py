"""An approve or reject sent from a page drawn at an older claim version
(spec 0009, AC-1, AC-4, AC-5, AC-6). Real Postgres, no model calls; the
version bump is `bump_version`, a test stand in for feature 12."""

import threading
import time
import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text, update
from sqlalchemy.orm import Session

from claim_intake.db.models import Claim
from claim_intake.db.review import StaleApproval, approve_claim, reject_claim
from claim_intake.db.states import ClaimStatus, WriteStatus
from claim_intake.ui.pages import CONFLICT_TITLE, STALE_TEXT, STALE_TITLE
from page_parser import Page
from review_helpers import (
    bump_version,
    claim_row,
    decisions,
    delete_claim,
    log_rows,
    make_pending_claim,
    page_form,
    written_state,
)


def _assert_stale_page(response_text: str, claim_id: uuid.UUID) -> None:
    assert STALE_TITLE in response_text
    assert STALE_TEXT in response_text
    assert CONFLICT_TITLE not in response_text
    assert f'href="/claims/{claim_id}"' in response_text


def test_the_page_carries_the_version_it_was_drawn_at(
    no_graph_client: TestClient, db_session: Session
) -> None:
    """AC-1: the hidden field is the claim's version, not a constant."""
    # covers: spec 0009 AC-1
    claim_id = make_pending_claim(db_session)
    bump_version(db_session, claim_id)
    bump_version(db_session, claim_id)

    page = Page(no_graph_client.get(f"/claims/{claim_id}").text)

    assert page.hidden["claim_version"] == ["3"]


@pytest.mark.parametrize("action", ["approve", "reject"])
def test_a_stale_form_at_pending_review_writes_nothing(
    no_graph_client: TestClient, db_session: Session, action: str
) -> None:
    """AC-5: opened at version 1, the claim moves to version 2 and back to review."""
    # covers: spec 0009 AC-5
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    assert form["claim_version"] == "1"
    bump_version(db_session, claim_id)
    before = written_state(db_session, claim_id)

    response = no_graph_client.post(f"/claims/{claim_id}/{action}", data=form)

    assert response.status_code == 409
    _assert_stale_page(response.text, claim_id)
    assert written_state(db_session, claim_id) == before
    assert decisions(db_session, claim_id) == []
    assert log_rows(db_session, claim_id) == []
    assert claim_row(db_session, claim_id).status is ClaimStatus.PENDING_REVIEW


@pytest.mark.parametrize("action", ["approve", "reject"])
def test_a_stale_form_wins_over_field_and_name_errors(
    no_graph_client: TestClient, db_session: Session, action: str
) -> None:
    """AC-4: a 422 refill only ever happens at the current version."""
    # covers: spec 0009 AC-4
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id, reviewer="")
    form["f_policy_number"] = ""
    form["f_injuries_reported"] = "Perhaps"
    bump_version(db_session, claim_id)
    before = written_state(db_session, claim_id)

    response = no_graph_client.post(f"/claims/{claim_id}/{action}", data=form)

    assert response.status_code == 409
    _assert_stale_page(response.text, claim_id)
    assert Page(response.text).summary_links == []
    assert written_state(db_session, claim_id) == before


@pytest.mark.parametrize("action", ["approve", "reject"])
def test_the_same_broken_form_at_the_current_version_is_the_422(
    no_graph_client: TestClient, db_session: Session, action: str
) -> None:
    """The contrast for the test above: drawn after the bump, the same errors
    give the refilled 422, so only the stale version chose the 409 there."""
    # covers: spec 0009 AC-4
    claim_id = make_pending_claim(db_session)
    bump_version(db_session, claim_id)
    form = page_form(no_graph_client, claim_id, reviewer="")
    assert form["claim_version"] == "2"
    form["f_policy_number"] = ""
    form["f_injuries_reported"] = "Perhaps"
    before = written_state(db_session, claim_id)

    response = no_graph_client.post(f"/claims/{claim_id}/{action}", data=form)

    assert response.status_code == 422
    assert STALE_TITLE not in response.text
    page = Page(response.text)
    assert "#reviewer_name" in [href for href, _ in page.summary_links]
    assert page.hidden["claim_version"] == ["2"]
    assert written_state(db_session, claim_id) == before


@pytest.mark.parametrize("action", ["approve", "reject"])
@pytest.mark.parametrize(
    "status",
    [ClaimStatus.EXTRACTING, ClaimStatus.SAVED, ClaimStatus.REJECTED, ClaimStatus.APPROVED],
)
def test_a_stale_form_gets_the_stale_page_whatever_the_status(
    no_graph_client: TestClient, db_session: Session, action: str, status: ClaimStatus
) -> None:
    """AC-6: `extracting` is the claim reopened by a new document."""
    # covers: spec 0009 AC-6
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    bump_version(db_session, claim_id, to=status)
    before = written_state(db_session, claim_id)

    response = no_graph_client.post(f"/claims/{claim_id}/{action}", data=form)

    assert response.status_code == 409
    _assert_stale_page(response.text, claim_id)
    assert written_state(db_session, claim_id) == before


def test_a_form_from_the_future_is_stale_too(
    no_graph_client: TestClient, db_session: Session
) -> None:
    """Any valid version that is not the current one, higher included."""
    # covers: spec 0009 AC-4, AC-5
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    form["claim_version"] = "2"

    response = no_graph_client.post(f"/claims/{claim_id}/approve", data=form)

    assert response.status_code == 409
    _assert_stale_page(response.text, claim_id)


def test_the_new_version_can_still_be_approved(
    no_graph_client: TestClient, db_session: Session
) -> None:
    """The stale page sends the reviewer back to the claim, whose page now
    carries the new version and approves as usual."""
    # covers: spec 0009 AC-1, AC-5
    claim_id = make_pending_claim(db_session)
    bump_version(db_session, claim_id)
    form = page_form(no_graph_client, claim_id)
    assert form["claim_version"] == "2"

    response = no_graph_client.post(f"/claims/{claim_id}/approve", data=form)

    assert response.status_code == 200
    [decision] = decisions(db_session, claim_id)
    assert decision.claim_version == 2


# --- the guarded UPDATE in the database ---------------------------------------


@pytest.mark.parametrize("decide", ["approve", "reject"])
def test_the_guarded_update_refuses_a_stale_version(db_session: Session, decide: str) -> None:
    """The route's early check only picks the page: the UPDATE is the guard."""
    # covers: spec 0009 AC-5
    claim_id = make_pending_claim(db_session)
    bump_version(db_session, claim_id)
    before = written_state(db_session, claim_id)

    with pytest.raises(StaleApproval), db_session.begin_nested():
        if decide == "approve":
            approve_claim(db_session, claim_id, "Dana", {}, seen_version=1)
        else:
            reject_claim(db_session, claim_id, "Dana", seen_version=1)

    assert written_state(db_session, claim_id) == before


# --- the raced approve (AC-5) --------------------------------------------------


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


def _wait_for_a_lock_wait(engine: Engine) -> None:
    """Until some session waits on a lock, so the race is the one meant."""
    deadline = time.monotonic() + 10
    with engine.connect() as conn:
        while time.monotonic() < deadline:
            waiting = conn.execute(
                text("SELECT count(*) FROM pg_locks WHERE NOT granted")
            ).scalar_one()
            if waiting:
                return
            time.sleep(0.02)
    raise AssertionError("the approve never waited on the bump's lock")


def test_an_approve_that_waited_behind_a_bump_is_stale(
    engine: Engine, committed_claim: uuid.UUID
) -> None:
    """The bump holds the claim row lock; the approve, already past the
    route's checks at version 1, blocks on its UPDATE, then re-checks after
    the bump commits and finds version 2."""
    # covers: spec 0009 AC-5
    outcome: list[str] = []

    def approve() -> None:
        with Session(engine) as session:
            try:
                with session.begin():
                    approve_claim(session, committed_claim, "Dana", {}, seen_version=1)
                outcome.append("approved")
            except StaleApproval:
                outcome.append("stale")

    with Session(engine) as bump, bump.begin():
        bump_version(bump, committed_claim)
        thread = threading.Thread(target=approve)
        thread.start()
        _wait_for_a_lock_wait(engine)
    thread.join(timeout=30)

    assert outcome == ["stale"]
    with Session(engine) as session:
        claim = claim_row(session, committed_claim)
        assert (claim.status, claim.version) == (ClaimStatus.PENDING_REVIEW, 2)
        assert decisions(session, committed_claim) == []
        assert log_rows(session, committed_claim) == []


def test_a_bump_after_the_approve_commits_marks_its_decision_stale(
    engine: Engine, committed_claim: uuid.UUID
) -> None:
    """The other order: the approve wins, the bump then marks its pending
    decision `stale` in the same transaction (the helper does what feature 12
    will). Guards the helper itself."""
    # guards the helper behind spec 0009 AC-5, AC-6 and AC-8; no criterion of its own
    with Session(engine) as session, session.begin():
        approve_claim(session, committed_claim, "Dana", {}, seen_version=1)
    with Session(engine) as session, session.begin():
        session.execute(
            update(Claim)
            .where(Claim.id == committed_claim)
            .values(status=ClaimStatus.PENDING_REVIEW)
        )
        bump_version(session, committed_claim)
    with Session(engine) as session:
        [decision] = decisions(session, committed_claim)
        assert decision.write_status is WriteStatus.STALE
