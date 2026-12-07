"""Approve and save end to end through the HTML routes, with the fake model client
and real Postgres (spec 0005, AC-3, AC-4, AC-5, AC-6)."""

import uuid

import pytest
from fastapi.testclient import TestClient
from langgraph.types import Command
from sqlalchemy import update
from sqlalchemy.orm import Session

from claim_intake.claims_system.client import PostgresClaimsSystem
from claim_intake.claims_system.fake import FailingClaimsSystem
from claim_intake.db.models import Claim
from claim_intake.db.states import ClaimStatus, WriteStatus
from claim_intake.graph.flow import thread_config
from claim_intake.llm.fake import scripted_reply
from claim_intake.payload import payload_hash
from claim_intake.ui.pages import NOT_FOUND_TEXT
from conftest import Intake, IntakeFactory, LogCollector
from intake_helpers import dev_packet, packet_body, packet_lines
from review_helpers import (
    claim_row,
    decisions,
    log_rows,
    make_pending_claim,
    page_form,
    records,
)


def _post_pkt_001(intake: IntakeFactory) -> tuple[uuid.UUID, Intake]:
    packet = dev_packet(0)
    app = intake(scripted_reply(packet_lines(packet)))
    response = app.client.post("/api/claims", json=packet_body(packet))
    assert response.status_code == 201, response.text
    return uuid.UUID(response.json()["id"]), app


def _set_status(session: Session, claim_id: uuid.UUID, status: ClaimStatus) -> None:
    session.execute(update(Claim).where(Claim.id == claim_id).values(status=status))
    session.flush()


def _approve(client: TestClient, claim_id: uuid.UUID, reviewer: str = "Dana Reviewer") -> int:
    response = client.post(
        f"/claims/{claim_id}/approve",
        data=page_form(client, claim_id, reviewer),
        follow_redirects=False,
    )
    if response.status_code == 303:
        assert response.headers["location"] == f"/claims/{claim_id}"
    return response.status_code


def assert_saved_once(db_session: Session, claim_id: uuid.UUID) -> None:
    """The end state of a successful approval: saved, written, one equal record."""
    assert claim_row(db_session, claim_id).status is ClaimStatus.SAVED
    [decision] = decisions(db_session, claim_id)
    assert decision.write_status is WriteStatus.WRITTEN
    [record] = records(db_session, claim_id)
    assert record.idempotency_key == str(decision.id)
    assert record.claim_version == decision.claim_version
    assert record.payload == decision.payload
    assert record.payload_hash == decision.payload_hash == payload_hash(record.payload)


def test_approve_resumes_the_paused_thread_and_saves(
    intake: IntakeFactory, db_session: Session, app_log: LogCollector
) -> None:
    claim_id, app = _post_pkt_001(intake)
    assert app.graph.get_state(thread_config(claim_id)).next == ("review",)

    assert _approve(app.client, claim_id) == 303

    assert_saved_once(db_session, claim_id)
    # durability="sync": the finished checkpoint is stored before the request returns.
    state = app.graph.get_state(thread_config(claim_id))
    assert state.next == ()
    assert state.interrupts == ()
    assert app.fake.calls == 1
    assert [r.event_data for r in app_log.events("review.save_outcome")] == [{"outcome": "saved"}]
    assert app_log.events("review.resume_fallback") == []
    [approved] = app_log.events("review.approved")
    assert approved.event_data == {"corrected": 0, "rejected": 0}
    assert getattr(approved, "claim_id", None) == str(claim_id)

    page = app.client.get(f"/claims/{claim_id}")
    assert page.status_code == 200
    assert "Approved and saved to the claims system" in page.text


def test_logs_never_carry_the_reviewer_name(intake: IntakeFactory, app_log: LogCollector) -> None:
    claim_id, app = _post_pkt_001(intake)
    _approve(app.client, claim_id, "Quentin Uniquename")
    for record in app_log.records:
        assert "Quentin Uniquename" not in record.getMessage()
        assert "Quentin Uniquename" not in str(getattr(record, "event_data", ""))


def test_approve_with_no_paused_thread_runs_the_same_save(
    intake: IntakeFactory, db_session: Session, app_log: LogCollector
) -> None:
    app = intake()
    claim_id = make_pending_claim(db_session)

    assert _approve(app.client, claim_id) == 303

    assert_saved_once(db_session, claim_id)
    [fallback] = app_log.events("review.resume_fallback")
    assert fallback.event_data == {"reason": "no_paused_thread", "error_type": None}


def test_approve_with_no_graph_runs_the_same_save(
    no_graph_client: TestClient, db_session: Session, app_log: LogCollector
) -> None:
    claim_id = make_pending_claim(db_session)

    assert _approve(no_graph_client, claim_id) == 303

    assert_saved_once(db_session, claim_id)
    [fallback] = app_log.events("review.resume_fallback")
    assert fallback.event_data == {"reason": "no_graph", "error_type": None}


def test_a_failing_state_read_falls_back_to_the_direct_save(
    intake: IntakeFactory,
    db_session: Session,
    app_log: LogCollector,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    claim_id, app = _post_pkt_001(intake)

    def broken_get_state(*args: object, **kwargs: object) -> None:
        raise RuntimeError("checkpoint store down")

    monkeypatch.setattr(app.graph, "get_state", broken_get_state)
    assert _approve(app.client, claim_id) == 303

    assert_saved_once(db_session, claim_id)
    [fallback] = app_log.events("review.resume_fallback")
    assert fallback.event_data == {"reason": "error", "error_type": "RuntimeError"}


def test_a_failing_resume_falls_back_to_the_direct_save(
    intake: IntakeFactory,
    db_session: Session,
    app_log: LogCollector,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """covers: AC-5. The resume itself raising, not only the state read."""
    claim_id, app = _post_pkt_001(intake)

    def broken_invoke(*args: object, **kwargs: object) -> None:
        raise RuntimeError("checkpoint write failed")

    monkeypatch.setattr(app.graph, "invoke", broken_invoke)
    assert _approve(app.client, claim_id) == 303

    assert_saved_once(db_session, claim_id)
    [fallback] = app_log.events("review.resume_fallback")
    assert fallback.event_data == {"reason": "error", "error_type": "RuntimeError"}


def test_a_thread_left_paused_by_a_fallback_resumes_later_as_a_no_op(
    intake: IntakeFactory,
    db_session: Session,
    app_log: LogCollector,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """covers: AC-5, AC-6. The save guards make a late resume write nothing more."""
    claim_id, app = _post_pkt_001(intake)
    config = thread_config(claim_id)

    def broken_get_state(*args: object, **kwargs: object) -> None:
        raise RuntimeError("checkpoint store down")

    monkeypatch.setattr(app.graph, "get_state", broken_get_state)
    assert _approve(app.client, claim_id) == 303
    monkeypatch.undo()
    assert app.graph.get_state(config).next == ("review",)

    app.graph.invoke(Command(resume=True), config, durability="sync")

    assert_saved_once(db_session, claim_id)
    assert app.graph.get_state(config).next == ()
    outcomes = [r.event_data["outcome"] for r in app_log.events("review.save_outcome")]
    assert outcomes == ["saved", "already_saved"]


def test_every_review_event_carries_the_request_and_claim_ids(
    intake: IntakeFactory, db_session: Session, app_log: LogCollector
) -> None:
    """covers: AC-5, AC-7 log rules. The graph's save node, the direct fallback
    and Retry all log under the request and the claim they serve."""
    packet = dev_packet(0)
    app = intake(
        scripted_reply(packet_lines(packet)),
        claims_system=FailingClaimsSystem(PostgresClaimsSystem(), failures=1),
    )
    graph_claim = uuid.UUID(app.client.post("/api/claims", json=packet_body(packet)).json()["id"])
    assert _approve(app.client, graph_claim) == 303  # the graph's save node fails
    assert app.client.post(f"/claims/{graph_claim}/save", follow_redirects=False).status_code == 303
    direct_claim = make_pending_claim(db_session)
    assert _approve(app.client, direct_claim) == 303  # no paused thread: the fallback

    events = [r for r in app_log.records if r.getMessage().startswith("review.")]
    for record in events:
        assert getattr(record, "request_id", None), record.getMessage()
    by_claim: dict[str | None, list[str]] = {}
    for record in events:
        by_claim.setdefault(getattr(record, "claim_id", None), []).append(record.getMessage())
    assert by_claim == {
        str(graph_claim): ["review.approved", "review.save_outcome", "review.save_outcome"],
        str(direct_claim): ["review.approved", "review.resume_fallback", "review.save_outcome"],
    }


def test_a_second_approval_is_409_and_changes_nothing(
    intake: IntakeFactory, db_session: Session
) -> None:
    claim_id, app = _post_pkt_001(intake)
    form = page_form(app.client, claim_id, "Eli")
    _approve(app.client, claim_id)

    response = app.client.post(f"/claims/{claim_id}/approve", data=form)

    assert response.status_code == 409
    assert f'href="/claims/{claim_id}"' in response.text
    assert len(decisions(db_session, claim_id)) == 1
    assert len(records(db_session, claim_id)) == 1
    assert len(log_rows(db_session, claim_id)) == 1


@pytest.mark.parametrize("path", ["", "/approve", "/save"])
@pytest.mark.parametrize("claim_id", [str(uuid.uuid4()), "not-a-uuid", "1"])
def test_an_unknown_or_malformed_id_is_404(
    no_graph_client: TestClient, path: str, claim_id: str
) -> None:
    url = f"/claims/{claim_id}{path}"
    response = (
        no_graph_client.get(url)
        if not path
        else no_graph_client.post(url, data={"reviewer_name": "Dana"})
    )
    assert response.status_code == 404
    assert NOT_FOUND_TEXT in response.text
    # covers: AC-1, no claim data: no field inputs and no document lines.
    assert 'id="f_' not in response.text
    assert 'id="line-' not in response.text


@pytest.mark.parametrize(
    "status",
    [ClaimStatus.EXTRACTING, ClaimStatus.FAILED, ClaimStatus.REJECTED, ClaimStatus.APPROVED],
)
def test_approving_a_claim_in_another_status_is_409_and_writes_nothing(
    no_graph_client: TestClient, db_session: Session, status: ClaimStatus
) -> None:
    """covers: AC-6 through the route, for every status but `pending_review` and `saved`."""
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    _set_status(db_session, claim_id, status)

    response = no_graph_client.post(f"/claims/{claim_id}/approve", data=form)

    assert response.status_code == 409
    assert f'href="/claims/{claim_id}"' in response.text
    assert claim_row(db_session, claim_id).status is status
    assert decisions(db_session, claim_id) == []
    assert log_rows(db_session, claim_id) == []
    assert records(db_session, claim_id) == []


@pytest.mark.parametrize(
    "status", [ClaimStatus.EXTRACTING, ClaimStatus.FAILED, ClaimStatus.REJECTED]
)
def test_retry_on_a_claim_never_approved_is_409(
    no_graph_client: TestClient, db_session: Session, status: ClaimStatus
) -> None:
    """covers: AC-6. Retry writes only for an approved or already saved claim."""
    claim_id = make_pending_claim(db_session)
    _set_status(db_session, claim_id, status)

    response = no_graph_client.post(f"/claims/{claim_id}/save")

    assert response.status_code == 409
    assert records(db_session, claim_id) == []
    assert claim_row(db_session, claim_id).status is status


def test_retry_on_a_claim_not_approved_is_409(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    response = no_graph_client.post(f"/claims/{claim_id}/save")
    assert response.status_code == 409
    assert records(db_session, claim_id) == []
    assert claim_row(db_session, claim_id).status is ClaimStatus.PENDING_REVIEW
