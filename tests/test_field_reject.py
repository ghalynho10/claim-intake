"""Rejecting one found field inside the approval, against real Postgres
(spec 0008, AC-6 to AC-9)."""

import re
import threading
import uuid
from collections.abc import Iterator
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from claim_intake.db.review import NotPendingReview, approve_claim
from claim_intake.db.states import (
    ClaimStatus,
    EvidenceStatus,
    LogAction,
    ReviewStatus,
    ValueOrigin,
)
from claim_intake.fields import FieldName
from claim_intake.payload import payload_hash
from claim_intake.ui.labels import FIELD_LABELS
from conftest import LogCollector
from page_parser import Page
from review_helpers import (
    FOUND,
    claim_row,
    decisions,
    delete_claim,
    field_rows,
    log_rows,
    make_pending_claim,
    page_form,
    records,
)

POLICY = FieldName.POLICY_NUMBER
RELATIONSHIP = FieldName.REPORTER_RELATIONSHIP


def _post(client: TestClient, claim_id: uuid.UUID, form: dict[str, str]) -> int:
    return client.post(f"/claims/{claim_id}/approve", data=form, follow_redirects=False).status_code


def _snapshot(db_session: Session, claim_id: uuid.UUID) -> object:
    rows = field_rows(db_session, claim_id)
    return (
        claim_row(db_session, claim_id).status,
        sorted(
            (n.value, r.value, r.proposed_value, r.value_origin, r.review_status)
            for n, r in rows.items()
        ),
        len(decisions(db_session, claim_id)),
        len(log_rows(db_session, claim_id)),
        len(records(db_session, claim_id)),
    )


# --- the happy path (AC-6, AC-7) ---------------------------------------------


def test_a_text_and_a_choice_field_rejected_are_saved_empty_and_logged(
    no_graph_client: TestClient, db_session: Session, app_log: LogCollector
) -> None:
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id, "Dana Reviewer")
    form["reject_policy_number"] = "1"  # value left as it was
    form["reject_reporter_relationship"] = "1"
    form["f_reporter_relationship"] = ""  # value emptied
    form["f_vehicle_year"] = "2019"  # a correction beside the rejects

    assert _post(no_graph_client, claim_id, form) == 303

    rows = field_rows(db_session, claim_id)
    for name in (POLICY, RELATIONSHIP):
        row = rows[name]
        assert row.value is None
        assert row.proposed_value == FOUND[name][0]
        assert row.value_origin is ValueOrigin.HUMAN_ENTERED
        assert row.review_status is ReviewStatus.REJECTED
        assert row.evidence_status is EvidenceStatus.FOUND
    assert rows[FieldName.VEHICLE_YEAR].review_status is ReviewStatus.CORRECTED

    [decision] = decisions(db_session, claim_id)
    assert decision.payload is not None
    assert decision.payload["policy_number"] is None
    assert decision.payload["reporter_relationship"] is None
    assert decision.payload["vehicle_year"] == "2019"
    assert decision.payload["loss_date"] == FOUND[FieldName.LOSS_DATE][0]
    assert decision.payload_hash == payload_hash(decision.payload)
    [record] = records(db_session, claim_id)
    assert record.payload == decision.payload

    logs = log_rows(db_session, claim_id)
    rejected = [log for log in logs if log.action is LogAction.FIELD_REJECTED]
    assert sorted(log.field_name or "" for log in rejected) == [
        "policy_number",
        "reporter_relationship",
    ]
    for log in rejected:
        assert log.reviewer_name == "Dana Reviewer"
        assert log.claim_version == 1
        assert log.decision_id is None
    assert [log.action for log in logs].count(LogAction.FIELD_CORRECTED) == 1
    assert [log.action for log in logs].count(LogAction.CLAIM_APPROVED) == 1

    [event] = app_log.events("review.approved")
    assert event.event_data == {"corrected": 1, "rejected": 2}


def test_a_rejected_choice_field_left_unchanged_is_saved_empty(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    form["reject_injuries_reported"] = "1"

    assert _post(no_graph_client, claim_id, form) == 303

    row = field_rows(db_session, claim_id)[FieldName.INJURIES_REPORTED]
    assert (row.value, row.review_status) == (None, ReviewStatus.REJECTED)
    [decision] = decisions(db_session, claim_id)
    assert decision.payload is not None and decision.payload["injuries_reported"] is None


def test_a_rejected_field_ignores_a_submitted_value_and_is_not_a_correction(
    db_session: Session,
) -> None:
    # covers: spec 0008 AC-6, AC-7 (the form makes "tick and change" a 422, but
    # approve_claim itself must still save the field empty and log only the reject)
    claim_id = make_pending_claim(db_session)

    approval = approve_claim(
        db_session, claim_id, "Dana", {POLICY: "P-200"}, {POLICY}, seen_version=1
    )

    assert (approval.corrected, approval.rejected) == ([], [POLICY])
    row = field_rows(db_session, claim_id)[POLICY]
    assert (row.value, row.review_status) == (None, ReviewStatus.REJECTED)
    assert row.proposed_value == FOUND[POLICY][0]
    actions = [log.action for log in log_rows(db_session, claim_id)]
    assert actions.count(LogAction.FIELD_REJECTED) == 1
    assert LogAction.FIELD_CORRECTED not in actions


def test_a_reject_key_naming_no_field_is_ignored(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    form["reject_not_a_field"] = "1"

    assert _post(no_graph_client, claim_id, form) == 303
    assert LogAction.FIELD_REJECTED not in [log.action for log in log_rows(db_session, claim_id)]


def test_approve_claim_refuses_to_reject_a_field_that_is_not_found(db_session: Session) -> None:
    """The form makes this unreachable; the function still rolls everything back."""
    claim_id = make_pending_claim(db_session)
    before = _snapshot(db_session, claim_id)

    with pytest.raises(ValueError), db_session.begin_nested():
        approve_claim(db_session, claim_id, "Dana", {}, {FieldName.VEHICLE_YEAR}, seen_version=1)

    assert _snapshot(db_session, claim_id) == before
    assert claim_row(db_session, claim_id).status is ClaimStatus.PENDING_REVIEW


# --- the lost race (AC-7) ----------------------------------------------------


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


def test_an_approval_that_loses_the_status_guard_writes_no_reject_row(
    engine: Engine, committed_claim: uuid.UUID
) -> None:
    barrier = threading.Barrier(2)
    results: list[str] = []
    lock = threading.Lock()

    def approve(name: str) -> None:
        with Session(engine) as session:
            barrier.wait()
            try:
                with session.begin():
                    approve_claim(session, committed_claim, name, {}, {POLICY}, seen_version=1)
                outcome = "approved"
            except NotPendingReview:
                outcome = "refused"
        with lock:
            results.append(outcome)

    threads = [threading.Thread(target=approve, args=(n,)) for n in ("Dana", "Eli")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert sorted(results) == ["approved", "refused"]
    with Session(engine) as session:
        [decision] = decisions(session, committed_claim)
        rejected = [
            log
            for log in log_rows(session, committed_claim)
            if log.action is LogAction.FIELD_REJECTED
        ]
        assert [log.reviewer_name for log in rejected] == [decision.reviewer_name]


# --- refused forms (AC-8, AC-9) ----------------------------------------------


@pytest.mark.parametrize(
    ("changes", "target", "message"),
    [
        (
            {"reject_policy_number": "1", "f_policy_number": "P-200"},
            "f_policy_number",
            "Policy number: change the value or reject it, not both",
        ),
        (
            {"reject_injuries_reported": "1", "f_injuries_reported": "yes"},
            "f_injuries_reported",
            "Injuries reported: change the value or reject it, not both",
        ),
        (
            {"reject_vehicle_year": "1"},
            "f_vehicle_year",
            "Vehicle year: there is nothing to reject",
        ),
        (
            {"reject_vehicle_year": "1", "f_vehicle_year": "2019"},
            "f_vehicle_year",
            "Vehicle year: there is nothing to reject",
        ),
        (
            {"reject_policy_number": "on"},
            "f_policy_number",
            "Policy number: the reject box was not sent as expected, submit the page again",
        ),
    ],
)
def test_a_bad_reject_is_422_and_writes_nothing(
    no_graph_client: TestClient,
    db_session: Session,
    changes: dict[str, str],
    target: str,
    message: str,
) -> None:
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    form.update(changes)
    before = _snapshot(db_session, claim_id)

    response = no_graph_client.post(f"/claims/{claim_id}/approve", data=form)

    assert response.status_code == 422
    assert _snapshot(db_session, claim_id) == before
    page = Page(response.text)
    assert page.summary_links == [(f"#{target}", message)]
    assert page.controls[target].attrs.get("aria-invalid") == "true"
    assert page.text_by_id[f"{target}-error"] == f"Error: {message}"


def test_a_ticked_field_with_a_repeated_value_shows_one_error(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    items = [*form.items(), ("reject_policy_number", "1"), ("f_policy_number", "P-200")]

    response = no_graph_client.post(
        f"/claims/{claim_id}/approve",
        content=urlencode(items).encode(),
        headers={"content-type": "application/x-www-form-urlencoded"},
    )

    assert response.status_code == 422
    page = Page(response.text)
    assert page.summary_links == [
        (
            "#f_policy_number",
            "Policy number: the value was sent more than once, submit the page again",
        )
    ]
    assert response.text.count('id="f_policy_number-error"') == 1
    assert decisions(db_session, claim_id) == []


# --- the tick box and the decided page (AC-6, AC-8) --------------------------


def test_found_rows_carry_a_labelled_reject_box_and_other_rows_none(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    page = Page(no_graph_client.get(f"/claims/{claim_id}").text)

    for name in FieldName:
        box_id = f"reject_{name.value}"
        if name not in FOUND:
            assert box_id not in page.controls
            continue
        box = page.controls[box_id]
        assert box.attrs.get("type") == "checkbox"
        assert box.attrs.get("name") == box_id
        assert box.attrs.get("value") == "1"
        assert "checked" not in box.attrs
        assert box.attrs.get("aria-describedby") == f"f_{name.value}-evidence"
        # The visible text, then the field label for a screen reader only.
        assert page.label_for[box_id] == f"Wrong value, save this field empty: {FIELD_LABELS[name]}"


def test_a_refused_form_shows_the_ticks_again(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    form["reject_policy_number"] = "1"
    form["f_policy_number"] = "P-200"  # tick and change: refused
    form["reject_loss_date"] = "1"  # a valid tick, shown again too

    response = no_graph_client.post(f"/claims/{claim_id}/approve", data=form)

    assert response.status_code == 422
    page = Page(response.text)
    assert "checked" in page.controls["reject_policy_number"].attrs
    assert "checked" in page.controls["reject_loss_date"].attrs
    assert "checked" not in page.controls["reject_reporter_name"].attrs
    assert page.controls["f_policy_number"].value == "P-200"


def test_a_refused_claim_reject_shows_the_ticks_again_and_writes_nothing(
    no_graph_client: TestClient, db_session: Session
) -> None:
    # covers: spec 0008 AC-8 (the claim reject form shares the refill, so its 422
    # page keeps the reviewer's ticks too)
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id, reviewer="")
    form["reject_policy_number"] = "1"
    before = _snapshot(db_session, claim_id)

    response = no_graph_client.post(f"/claims/{claim_id}/reject", data=form)

    assert response.status_code == 422
    assert _snapshot(db_session, claim_id) == before
    page = Page(response.text)
    assert "checked" in page.controls["reject_policy_number"].attrs
    assert "checked" not in page.controls["reject_loss_date"].attrs


def test_the_decided_page_shows_a_rejected_field_empty_with_what_the_model_read(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id, "Dana Reyes")
    form["reject_reporter_name"] = "1"
    assert _post(no_graph_client, claim_id, form) == 303

    html = no_graph_client.get(f"/claims/{claim_id}").text

    items = re.findall(r'<div class="saved-item">(.*?)</div>', html, flags=re.DOTALL)
    by_label = {re.search(r"<dt>(.*?)</dt>", i).group(1): i for i in items}  # type: ignore[union-attr]
    reporter = by_label[FIELD_LABELS[FieldName.REPORTER_NAME]]
    assert '<span class="empty-value">Left empty</span>' in reporter
    assert "Rejected by you" in reporter
    assert "The model read: Ana Ruiz" in reporter
    assert "Corrected by you" not in reporter
    assert html.count("Rejected by you") == 1
