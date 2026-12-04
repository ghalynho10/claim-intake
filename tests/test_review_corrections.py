"""Corrections and form refusals through the HTML routes, against real Postgres
(spec 0005, AC-2, AC-9)."""

import uuid
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from claim_intake.db.states import ClaimStatus, LogAction, ReviewStatus, ValueOrigin
from claim_intake.fields import FieldName
from claim_intake.ui.pages import short_id
from conftest import LogCollector
from page_parser import Page
from review_helpers import (
    claim_row,
    decisions,
    field_rows,
    log_rows,
    make_pending_claim,
    page_form,
    records,
)

SECRET = "Zx9-distinctive-value"


def _post(client: TestClient, claim_id: uuid.UUID, form: dict[str, str]) -> int:
    return client.post(f"/claims/{claim_id}/approve", data=form, follow_redirects=False).status_code


def test_changed_fields_are_corrected_and_logged_without_values(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id, "Dana Reviewer")
    form["f_policy_number"] = "  P-200  "
    form["f_vehicle_year"] = "2019"
    form["f_loss_date"] = " 2026-01-02 "  # unchanged once trimmed

    assert _post(no_graph_client, claim_id, form) == 303

    rows = field_rows(db_session, claim_id)
    policy, year = rows[FieldName.POLICY_NUMBER], rows[FieldName.VEHICLE_YEAR]
    assert (policy.value, policy.proposed_value) == ("P-200", "P-100")
    assert (year.value, year.proposed_value) == ("2019", None)
    for row in (policy, year):
        assert row.value_origin is ValueOrigin.HUMAN_ENTERED
        assert row.review_status is ReviewStatus.CORRECTED
    others = [
        r for n, r in rows.items() if n not in {FieldName.POLICY_NUMBER, FieldName.VEHICLE_YEAR}
    ]
    assert {r.review_status for r in others} == {ReviewStatus.APPROVED}
    assert {r.value_origin for r in others} == {ValueOrigin.MODEL_PROPOSED}
    assert rows[FieldName.LOSS_DATE].value == "2026-01-02"

    logs = log_rows(db_session, claim_id)
    corrected = [log for log in logs if log.action is LogAction.FIELD_CORRECTED]
    assert sorted(log.field_name or "" for log in corrected) == ["policy_number", "vehicle_year"]
    for log in corrected:
        assert log.reviewer_name == "Dana Reviewer"
        assert log.claim_version == 1
        assert log.decision_id is None
    assert [log.action for log in logs].count(LogAction.CLAIM_APPROVED) == 1

    [decision] = decisions(db_session, claim_id)
    assert decision.payload is not None
    assert decision.payload["policy_number"] == "P-200"
    assert decision.payload["vehicle_year"] == "2019"
    [record] = records(db_session, claim_id)
    assert record.payload == decision.payload


def test_an_unchanged_form_corrects_nothing(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    assert _post(no_graph_client, claim_id, page_form(no_graph_client, claim_id)) == 303
    logs = log_rows(db_session, claim_id)
    assert [log.action for log in logs] == [LogAction.CLAIM_APPROVED]


def _snapshot(db_session: Session, claim_id: uuid.UUID) -> object:
    rows = field_rows(db_session, claim_id)
    return (
        claim_row(db_session, claim_id).status,
        sorted((n.value, r.value, r.value_origin, r.review_status) for n, r in rows.items()),
        len(decisions(db_session, claim_id)),
        len(log_rows(db_session, claim_id)),
        len(records(db_session, claim_id)),
    )


@pytest.mark.parametrize(
    ("changes", "target"),
    [
        ({"reviewer_name": "   "}, "reviewer_name"),
        ({"reviewer_name": "n" * 101}, "reviewer_name"),
        ({"f_policy_number": ""}, "f_policy_number"),
        ({"f_loss_description": SECRET * 60}, "f_loss_description"),
        ({"f_loss_date": SECRET + "\x00"}, "f_loss_date"),
        ({"f_injuries_reported": SECRET}, "f_injuries_reported"),
        ({"f_reporter_relationship": "Self"}, "f_reporter_relationship"),
        ({"f_police_report_filed": "maybe"}, "f_police_report_filed"),
        ({"f_vehicle_make": None}, "f_vehicle_make"),
    ],
)
def test_a_refused_form_is_422_stores_nothing_and_echoes_no_value_in_messages(
    no_graph_client: TestClient,
    db_session: Session,
    app_log: LogCollector,
    changes: dict[str, str | None],
    target: str,
) -> None:
    claim_id = make_pending_claim(db_session)
    form: dict[str, str] = page_form(no_graph_client, claim_id, "Dana")
    for key, value in changes.items():
        if value is None:
            del form[key]
        else:
            form[key] = value
    before = _snapshot(db_session, claim_id)

    response = no_graph_client.post(f"/claims/{claim_id}/approve", data=form)

    assert response.status_code == 422
    assert _snapshot(db_session, claim_id) == before
    assert claim_row(db_session, claim_id).status is ClaimStatus.PENDING_REVIEW
    page = Page(response.text)
    assert [href for href, _ in page.summary_links] == [f"#{target}"]
    assert target in page.controls
    assert page.controls[target].attrs.get("aria-invalid") == "true"
    for _, text in page.summary_links:
        assert SECRET not in text
    assert SECRET not in page.text_by_id.get(f"{target}-error", "")
    for record in app_log.records:
        assert SECRET not in record.getMessage()
        assert SECRET not in str(getattr(record, "event_data", ""))


def test_a_repeated_field_key_is_refused(no_graph_client: TestClient, db_session: Session) -> None:
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    items = [*form.items(), ("f_loss_time", "15:00")]
    response = no_graph_client.post(
        f"/claims/{claim_id}/approve",
        content=urlencode(items).encode(),
        headers={"content-type": "application/x-www-form-urlencoded"},
    )
    assert response.status_code == 422
    assert [href for href, _ in Page(response.text).summary_links] == ["#f_loss_time"]
    assert decisions(db_session, claim_id) == []


def test_a_refused_form_shows_the_typed_values_again(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id, "")
    form["f_loss_location"] = "12 Elm Street, Springfield, IL"

    response = no_graph_client.post(f"/claims/{claim_id}/approve", data=form)

    assert response.status_code == 422
    page = Page(response.text)
    assert page.controls["f_loss_location"].value == "12 Elm Street, Springfield, IL"
    assert page.summary_links == [("#reviewer_name", "Reviewer name: enter your name")]
    title = f"<title>Error: Claim {short_id(claim_id)} | Claim intake</title>"
    assert response.text.count(title) == 1


def test_a_closed_claim_is_409_before_the_form_is_checked(
    no_graph_client: TestClient, db_session: Session
) -> None:
    """The order is fixed: 404, then 409, then 422."""
    claim_id = make_pending_claim(db_session)
    no_graph_client.post(f"/claims/{claim_id}/approve", data=page_form(no_graph_client, claim_id))
    response = no_graph_client.post(f"/claims/{claim_id}/approve", data={"reviewer_name": ""})
    assert response.status_code == 409
