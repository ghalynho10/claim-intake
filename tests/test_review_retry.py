"""A failed save and Retry through the HTML routes (spec 0005, AC-4, AC-7, AC-8).

The claims system client fails its first write with a marker message. The
approval stays stored, the page offers Retry, and the marker reaches neither
a response nor a log line.
"""

import uuid

import pytest
from sqlalchemy import update
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from claim_intake.claims_system.client import PostgresClaimsSystem
from claim_intake.claims_system.fake import FAIL_MARKER, FailingClaimsSystem
from claim_intake.db.models import ExtractedField
from claim_intake.db.states import ClaimStatus, WriteStatus
from claim_intake.fields import FieldName
from claim_intake.graph.flow import thread_config
from claim_intake.llm.fake import scripted_reply
from claim_intake.ui.pages import SAVE_NOT_FINISHED, SAVED_TITLE
from conftest import Intake, IntakeFactory, LogCollector
from intake_helpers import dev_packet, packet_body, packet_lines
from page_parser import Page
from review_helpers import claim_row, decisions, page_form, records


def _approved_with_a_failed_save(
    intake: IntakeFactory,
) -> tuple[uuid.UUID, Intake, FailingClaimsSystem]:
    client = FailingClaimsSystem(PostgresClaimsSystem(), failures=1)
    packet = dev_packet(0)
    app = intake(scripted_reply(packet_lines(packet)), claims_system=client)
    claim_id = uuid.UUID(app.client.post("/api/claims", json=packet_body(packet)).json()["id"])
    response = app.client.post(
        f"/claims/{claim_id}/approve",
        data=page_form(app.client, claim_id),
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert FAIL_MARKER not in response.text
    return claim_id, app, client


def _assert_no_marker_in_logs(app_log: LogCollector) -> None:
    for record in app_log.records:
        assert FAIL_MARKER not in record.getMessage()
        assert FAIL_MARKER not in str(getattr(record, "event_data", ""))
        assert record.exc_info is None


def test_a_failed_save_keeps_the_approval_and_offers_retry(
    intake: IntakeFactory, db_session: Session, app_log: LogCollector
) -> None:
    claim_id, app, client = _approved_with_a_failed_save(intake)

    assert claim_row(db_session, claim_id).status is ClaimStatus.APPROVED
    [decision] = decisions(db_session, claim_id)
    assert decision.write_status is WriteStatus.PENDING
    assert records(db_session, claim_id) == []
    assert client.write_calls == 1
    # The save node returned FAILED rather than raising, so the thread ended.
    assert app.graph.get_state(thread_config(claim_id)).next == ()

    page = app.client.get(f"/claims/{claim_id}")
    assert page.status_code == 200
    assert SAVE_NOT_FINISHED in page.text
    assert f'action="/claims/{claim_id}/save"' in page.text
    assert "Retry the save" in page.text
    assert FAIL_MARKER not in page.text

    [outcome] = app_log.events("review.save_outcome")
    assert outcome.event_data == {"outcome": "failed", "error_type": "ClaimsSystemError"}
    _assert_no_marker_in_logs(app_log)


def test_a_database_error_after_the_record_write_rolls_back_and_offers_retry(
    intake: IntakeFactory,
    db_session: Session,
    app_log: LogCollector,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A database error in `mark_saved`, after the record insert in the same
    transaction, rolls the record back and ends as FAILED, not a bare 500."""
    seen_records: list[int] = []

    def failing_mark_saved(session: Session, decision_id: uuid.UUID, claim_id: uuid.UUID) -> None:
        # The record write has happened in this transaction; then the database fails.
        seen_records.append(len(records(session, claim_id)))
        raise OperationalError("UPDATE claim_decision", {}, Exception(FAIL_MARKER))

    monkeypatch.setattr("claim_intake.graph.save.mark_saved", failing_mark_saved)
    packet = dev_packet(0)
    app = intake(scripted_reply(packet_lines(packet)), claims_system=PostgresClaimsSystem())
    claim_id = uuid.UUID(app.client.post("/api/claims", json=packet_body(packet)).json()["id"])

    response = app.client.post(
        f"/claims/{claim_id}/approve",
        data=page_form(app.client, claim_id),
        follow_redirects=False,
    )

    assert response.status_code == 303
    assert response.headers["location"] == f"/claims/{claim_id}"
    assert seen_records == [1]
    assert claim_row(db_session, claim_id).status is ClaimStatus.APPROVED
    [decision] = decisions(db_session, claim_id)
    assert decision.write_status is WriteStatus.PENDING
    assert records(db_session, claim_id) == []
    # The save node returned FAILED, so the graph ended without the fallback.
    assert app.graph.get_state(thread_config(claim_id)).next == ()
    assert app_log.events("review.resume_fallback") == []
    [outcome] = app_log.events("review.save_outcome")
    assert outcome.event_data == {"outcome": "failed", "error_type": "OperationalError"}
    _assert_no_marker_in_logs(app_log)

    page = app.client.get(f"/claims/{claim_id}")
    assert page.status_code == 200
    assert SAVE_NOT_FINISHED in page.text
    assert f'action="/claims/{claim_id}/save"' in page.text
    assert FAIL_MARKER not in page.text

    # Once the database is back, Retry finishes the save.
    monkeypatch.undo()
    retry = app.client.post(f"/claims/{claim_id}/save", follow_redirects=False)
    assert retry.status_code == 303
    assert claim_row(db_session, claim_id).status is ClaimStatus.SAVED
    assert len(records(db_session, claim_id)) == 1


def test_retry_writes_the_stored_payload_once_even_after_a_field_edit(
    intake: IntakeFactory, db_session: Session, app_log: LogCollector
) -> None:
    claim_id, app, client = _approved_with_a_failed_save(intake)
    [decision] = decisions(db_session, claim_id)
    assert decision.payload is not None
    approved_name = decision.payload["reporter_name"]
    db_session.execute(
        update(ExtractedField)
        .where(
            ExtractedField.claim_id == claim_id,
            ExtractedField.field_name == FieldName.REPORTER_NAME.value,
        )
        .values(value="Edited After Approval")
    )
    db_session.flush()

    # The approved page shows the decision's payload: what Retry will write.
    approved_page = app.client.get(f"/claims/{claim_id}").text
    assert "Edited After Approval" not in approved_page
    assert approved_name is not None and approved_name in approved_page
    assert not any(key.startswith("f_") for key in Page(approved_page).controls)

    retry = app.client.post(f"/claims/{claim_id}/save", follow_redirects=False)
    assert retry.status_code == 303
    assert retry.headers["location"] == f"/claims/{claim_id}"

    assert claim_row(db_session, claim_id).status is ClaimStatus.SAVED
    [decision] = decisions(db_session, claim_id)
    assert decision.write_status is WriteStatus.WRITTEN
    [record] = records(db_session, claim_id)
    assert record.payload == decision.payload
    assert record.payload["reporter_name"] == approved_name
    assert record.payload_hash == decision.payload_hash
    assert record.idempotency_key == str(decision.id)
    assert client.write_calls == 2

    saved_page = app.client.get(f"/claims/{claim_id}").text
    assert SAVED_TITLE in saved_page
    assert "Edited After Approval" not in saved_page

    # A second Retry on a saved claim writes nothing more.
    again = app.client.post(f"/claims/{claim_id}/save", follow_redirects=False)
    assert again.status_code == 303
    assert client.write_calls == 2
    assert len(records(db_session, claim_id)) == 1
    outcomes = [r.event_data["outcome"] for r in app_log.events("review.save_outcome")]
    assert outcomes == ["failed", "saved", "already_saved"]
    _assert_no_marker_in_logs(app_log)
