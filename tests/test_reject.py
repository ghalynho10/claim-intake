"""Rejecting a claim through the HTML route and in the database (spec 0007, AC-4,
AC-5), with the fake model client and real Postgres."""

import threading
import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from claim_intake.api.app import create_app
from claim_intake.config import Settings
from claim_intake.db import review
from claim_intake.db.models import Claim, DecisionLog, ExtractedField
from claim_intake.db.review import NotPendingReview, approve_claim, reject_claim
from claim_intake.db.states import ClaimStatus, DecisionOutcome, LogAction
from claim_intake.fields import FieldName
from claim_intake.graph.flow import thread_config
from claim_intake.llm.fake import scripted_reply
from claim_intake.ui.forms import NAME_MAX
from claim_intake.ui.pages import CONFLICT_TEXT, ERROR_TEXT, ERROR_TITLE, NOT_FOUND_TEXT
from conftest import Intake, IntakeFactory, LogCollector, build_settings
from intake_helpers import dev_packet, packet_body, packet_lines
from page_parser import Page
from review_helpers import (
    claim_row,
    decisions,
    delete_claim,
    field_rows,
    log_rows,
    make_pending_claim,
    page_form,
    records,
)

REVIEWER = "Quentin Uniquename"


def _post_pkt_001(intake: IntakeFactory) -> tuple[uuid.UUID, Intake]:
    packet = dev_packet(0)
    app = intake(scripted_reply(packet_lines(packet)))
    response = app.client.post("/api/claims", json=packet_body(packet))
    assert response.status_code == 201, response.text
    return uuid.UUID(response.json()["id"]), app


def _snapshot(session: Session, claim_id: uuid.UUID) -> dict[FieldName, tuple[object, ...]]:
    return {
        name: (row.value, row.proposed_value, row.review_status, row.value_origin, row.updated_at)
        for name, row in field_rows(session, claim_id).items()
    }


def _reject(client: TestClient, claim_id: uuid.UUID, form: dict[str, str]) -> int:
    response = client.post(f"/claims/{claim_id}/reject", data=form, follow_redirects=False)
    if response.status_code == 303:
        assert response.headers["location"] == f"/claims/{claim_id}"
    return response.status_code


def _assert_rejected_once(session: Session, claim_id: uuid.UUID, reviewer: str) -> None:
    assert claim_row(session, claim_id).status is ClaimStatus.REJECTED
    [decision] = decisions(session, claim_id)
    assert decision.outcome is DecisionOutcome.REJECTED
    assert decision.reviewer_name == reviewer
    assert (decision.payload, decision.payload_hash, decision.write_status) == (None, None, None)
    [log] = log_rows(session, claim_id)
    assert log.action is LogAction.CLAIM_REJECTED
    assert log.decision_id == decision.id
    assert log.reviewer_name == reviewer
    assert log.field_name is None
    assert records(session, claim_id) == []


def test_reject_ends_the_paused_thread_and_saves_nothing(
    intake: IntakeFactory, db_session: Session, app_log: LogCollector
) -> None:
    claim_id, app = _post_pkt_001(intake)
    assert app.graph.get_state(thread_config(claim_id)).next == ("review",)
    before = _snapshot(db_session, claim_id)
    form = page_form(app.client, claim_id, f"  {REVIEWER} ")
    form["f_vehicle_make"] = "Typed but not saved"

    assert _reject(app.client, claim_id, form) == 303

    _assert_rejected_once(db_session, claim_id, REVIEWER)
    assert _snapshot(db_session, claim_id) == before
    state = app.graph.get_state(thread_config(claim_id))
    assert state.next == ()
    assert state.interrupts == ()
    assert app.fake.calls == 1
    assert [r.event_data for r in app_log.events("review.save_outcome")] == [
        {"outcome": "nothing_to_save"}
    ]
    [rejected] = app_log.events("review.rejected")
    assert getattr(rejected, "claim_id", None) == str(claim_id)
    for record in app_log.records:
        assert REVIEWER not in record.getMessage()
        assert REVIEWER not in str(getattr(record, "event_data", ""))
        assert "Typed but not saved" not in str(getattr(record, "event_data", ""))

    page = app.client.get(f"/claims/{claim_id}").text
    assert "Claim rejected" in page
    assert "Nothing was sent to the claims system." in page
    assert f"Rejected by {REVIEWER}" in page


def test_reject_with_no_graph_runs_the_same_fallback(
    no_graph_client: TestClient, db_session: Session, app_log: LogCollector
) -> None:
    claim_id = make_pending_claim(db_session)
    assert (
        _reject(no_graph_client, claim_id, {"reviewer_name": "Dana", "claim_version": "1"}) == 303
    )
    _assert_rejected_once(db_session, claim_id, "Dana")
    [fallback] = app_log.events("review.resume_fallback")
    assert fallback.event_data == {"reason": "no_graph", "error_type": None}


@pytest.mark.parametrize("claim_id", [str(uuid.uuid4()), "not-a-uuid", "1"])
def test_an_unknown_or_malformed_id_is_404(no_graph_client: TestClient, claim_id: str) -> None:
    response = no_graph_client.post(f"/claims/{claim_id}/reject", data={"reviewer_name": ""})
    assert response.status_code == 404
    assert NOT_FOUND_TEXT in response.text


@pytest.mark.parametrize(
    "status",
    [
        ClaimStatus.EXTRACTING,
        ClaimStatus.APPROVED,
        ClaimStatus.SAVED,
        ClaimStatus.REJECTED,
        ClaimStatus.FAILED,
    ],
)
def test_a_claim_not_pending_is_409_before_the_name_is_checked(
    no_graph_client: TestClient, db_session: Session, status: ClaimStatus
) -> None:
    claim_id = make_pending_claim(db_session)
    db_session.execute(update(Claim).where(Claim.id == claim_id).values(status=status))
    db_session.flush()

    response = no_graph_client.post(f"/claims/{claim_id}/reject", data={"reviewer_name": ""})

    assert response.status_code == 409
    assert CONFLICT_TEXT.endswith("It may already have been decided.")
    assert CONFLICT_TEXT in response.text
    assert f'href="/claims/{claim_id}"' in response.text
    assert decisions(db_session, claim_id) == []
    assert claim_row(db_session, claim_id).status is status


@pytest.mark.parametrize(
    "name", ["", "   ", "a" * (NAME_MAX + 1), "Da\x00na", ["Dana", "Eli"], None]
)
def test_a_bad_name_is_422_writes_nothing_and_refills_the_form(
    no_graph_client: TestClient, db_session: Session, name: str | list[str] | None
) -> None:
    claim_id = make_pending_claim(db_session)
    form: dict[str, str | list[str]] = dict(page_form(no_graph_client, claim_id))
    form["f_loss_location"] = "12 Elm Street"
    if name is None:
        del form["reviewer_name"]
    else:
        form["reviewer_name"] = name
    before = _snapshot(db_session, claim_id)

    response = no_graph_client.post(f"/claims/{claim_id}/reject", data=form)

    assert response.status_code == 422
    page = Page(response.text)
    assert [href for href, _ in page.summary_links] == ["#reviewer_name"]
    assert page.controls["f_loss_location"].value == "12 Elm Street"
    assert page.attrs_by_id["f_loss_location-changed"].get("hidden") is None
    assert '<details class="reject" open>' in response.text
    assert claim_row(db_session, claim_id).status is ClaimStatus.PENDING_REVIEW
    assert decisions(db_session, claim_id) == []
    assert log_rows(db_session, claim_id) == []
    assert _snapshot(db_session, claim_id) == before


def test_a_failed_resume_still_leaves_the_claim_rejected(
    intake: IntakeFactory,
    db_session: Session,
    app_log: LogCollector,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    claim_id, app = _post_pkt_001(intake)

    def broken_invoke(*args: object, **kwargs: object) -> None:
        raise RuntimeError("checkpoint write failed")

    monkeypatch.setattr(app.graph, "invoke", broken_invoke)
    assert _reject(app.client, claim_id, {"reviewer_name": "Dana", "claim_version": "1"}) == 303

    _assert_rejected_once(db_session, claim_id, "Dana")
    [fallback] = app_log.events("review.resume_fallback")
    assert fallback.event_data == {"reason": "error", "error_type": "RuntimeError"}
    assert [r.event_data for r in app_log.events("review.save_outcome")] == [
        {"outcome": "nothing_to_save"}
    ]


@pytest.fixture
def server_error_client(
    settings: Settings, sessions: sessionmaker[Session]
) -> Iterator[TestClient]:
    """No graph, and errors become responses instead of raising in the test."""
    app_settings = build_settings(settings.database_url, anthropic_api_key=None)
    app = create_app(app_settings, sessions=sessions, run_startup_sweep=False)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def test_an_unexpected_fallback_error_is_a_500_page_after_a_committed_reject(
    server_error_client: TestClient, db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    claim_id = make_pending_claim(db_session)
    marker = "secret-marker-in-an-exception"

    def exploding_save(*args: object, **kwargs: object) -> None:
        raise RuntimeError(marker)

    monkeypatch.setattr("claim_intake.graph.flow.save_approved", exploding_save)

    response = server_error_client.post(
        f"/claims/{claim_id}/reject", data={"reviewer_name": "Dana", "claim_version": "1"}
    )

    assert response.status_code == 500
    assert ERROR_TITLE in response.text
    assert ERROR_TEXT in response.text
    assert marker not in response.text
    assert f'href="/claims/{claim_id}"' in response.text
    # The data is correct: the reject committed before the resume.
    _assert_rejected_once(db_session, claim_id, "Dana")
    monkeypatch.undo()
    assert "Claim rejected" in server_error_client.get(f"/claims/{claim_id}").text


def test_a_failed_log_insert_rolls_the_whole_reject_back(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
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
        reject_claim(db_session, claim_id, "Dana", seen_version=1)

    assert claim_row(db_session, claim_id).status is ClaimStatus.PENDING_REVIEW
    assert decisions(db_session, claim_id) == []
    assert log_rows(db_session, claim_id) == []


def test_a_rejected_decision_never_carries_a_payload(db_session: Session) -> None:
    """The database CHECK `outcome_fields` is the backstop for AC-4."""
    claim_id = make_pending_claim(db_session)
    reject_claim(db_session, claim_id, "Dana", seen_version=1)
    [decision] = decisions(db_session, claim_id)
    decision.payload = {"policy_number": "P-1"}
    with pytest.raises(IntegrityError), db_session.begin_nested():
        db_session.flush()


def test_reject_leaves_every_field_row_untouched(db_session: Session) -> None:
    claim_id = make_pending_claim(db_session)
    before = _snapshot(db_session, claim_id)
    reject_claim(db_session, claim_id, "Dana", seen_version=1)
    assert _snapshot(db_session, claim_id) == before
    assert db_session.query(ExtractedField).filter_by(claim_id=claim_id).count() == len(FieldName)


# --- an approval and a reject at once (AC-4) ----------------------------------------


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


def test_an_approval_and_a_reject_at_once_make_one_decision(
    engine: Engine, committed_claim: uuid.UUID
) -> None:
    barrier = threading.Barrier(2)
    results: dict[str, str] = {}
    lock = threading.Lock()

    def decide(kind: str) -> None:
        with Session(engine) as session:
            barrier.wait()
            try:
                with session.begin():
                    if kind == "approve":
                        approve_claim(session, committed_claim, "Dana", {}, seen_version=1)
                    else:
                        reject_claim(session, committed_claim, "Eli", seen_version=1)
                outcome = "won"
            except NotPendingReview:
                outcome = "refused"
        with lock:
            results[kind] = outcome

    threads = [threading.Thread(target=decide, args=(k,)) for k in ("approve", "reject")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert sorted(results.values()) == ["refused", "won"]
    winner = next(kind for kind, outcome in results.items() if outcome == "won")
    with Session(engine) as session:
        [decision] = decisions(session, committed_claim)
        expected = ClaimStatus.APPROVED if winner == "approve" else ClaimStatus.REJECTED
        assert claim_row(session, committed_claim).status is expected
        assert decision.outcome.value == ("approved" if winner == "approve" else "rejected")
        assert len(log_rows(session, committed_claim)) == 1
