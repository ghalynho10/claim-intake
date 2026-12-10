"""The review pages' WCAG AA basics that code can check, and hostile text
(spec 0007, AC-9). Contrast lives in `test_review_css.py`. Keyboard only use,
a screen reader pass, reduced motion and the 360 and 1280 px widths are
checked by hand in `/check verify`."""

import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.orm import Session

from claim_intake.claims_system.client import PostgresClaimsSystem
from claim_intake.claims_system.fake import FailingClaimsSystem
from claim_intake.db.models import Claim
from claim_intake.db.review import approve_claim, mark_conflict
from claim_intake.db.states import ClaimStatus
from claim_intake.fields import FieldName
from claim_intake.ui.labels import FIELD_LABELS
from conftest import IntakeFactory
from page_parser import Page
from review_helpers import FOUND, UNITS, make_pending_claim, page_form

HOSTILE_LINE = "<script>alert('x')</script> {{ 7*7 }} {% raw %}"
HOSTILE_VALUE = "<img src=x onerror=alert(1)>{{ 7*7 }}"


def _assert_basics(html: str) -> Page:
    page = Page(html)
    assert page.lang == "en"
    assert page.mains == 1
    assert page.attrs_by_id["main"] is not None
    # Scripts are external files only; nothing inline.
    assert all(script.get("src") for script in page.scripts)
    # The skip link is the first link and points at main.
    first = page.links[0]
    assert first.attrs.get("href") == "#main"
    assert first.text == "Skip to main content"
    for control_id, control in page.controls.items():
        assert page.label_for.get(control_id), f"{control_id} has no label"
        assert control.attrs.get("name") == control_id
    # Every scrolling region can take focus and has a name.
    for _tag, attrs in page.all_attrs:
        if "table-box" in (attrs.get("class") or "").split() or (
            "email" in (attrs.get("class") or "").split()
        ):
            assert attrs.get("tabindex") == "0", attrs
            assert attrs.get("role") == "region"
            assert attrs.get("aria-labelledby") in page.text_by_id
    return page


def _pages(client: TestClient, claim_id: uuid.UUID) -> list[str]:
    """Every view of one claim, plus the queue and the message pages."""
    queue = client.get("/claims").text
    pending = client.get(f"/claims/{claim_id}").text
    refused = client.post(f"/claims/{claim_id}/approve", data={"reviewer_name": ""}).text
    client.post(f"/claims/{claim_id}/approve", data=page_form(client, claim_id))
    saved = client.get(f"/claims/{claim_id}").text
    conflict = client.post(f"/claims/{claim_id}/approve", data={"reviewer_name": "x"}).text
    missing = client.get(f"/claims/{uuid.uuid4()}").text
    return [queue, pending, refused, saved, conflict, missing]


def test_every_view_has_lang_one_main_a_skip_link_and_labelled_controls(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    for html in _pages(no_graph_client, claim_id):
        _assert_basics(html)


def test_the_other_screens_meet_the_same_basics(intake: IntakeFactory, db_session: Session) -> None:
    app = intake(claims_system=FailingClaimsSystem(PostgresClaimsSystem(), failures=1))
    claim_id = make_pending_claim(db_session)
    app.client.post(f"/claims/{claim_id}/approve", data=page_form(app.client, claim_id))
    approved = _assert_basics(app.client.get(f"/claims/{claim_id}").text)
    assert "Approved, save not finished" in approved.text_by_id["main"]

    for status in (ClaimStatus.FAILED, ClaimStatus.EXTRACTING, ClaimStatus.REJECTED):
        other = make_pending_claim(db_session)
        db_session.execute(update(Claim).where(Claim.id == other).values(status=status))
        db_session.flush()
        _assert_basics(app.client.get(f"/claims/{other}").text)


def test_the_error_summary_links_to_each_failing_box(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id, "")
    form["f_policy_number"] = ""
    form["f_injuries_reported"] = "Perhaps"

    response = no_graph_client.post(f"/claims/{claim_id}/approve", data=form)

    page = _assert_basics(response.text)
    targets = [href.removeprefix("#") for href, _ in page.summary_links]
    assert targets == ["f_policy_number", "f_injuries_reported", "reviewer_name"]
    for target in targets:
        assert target in page.controls
        assert page.text_by_id[f"{target}-error"].startswith("Error: ")
        assert page.controls[target].attrs.get("aria-invalid") == "true"
        described = page.controls[target].attrs.get("aria-describedby") or ""
        assert f"{target}-error" in described.split()
    assert page.text_by_id["error-summary-title"] == "There is a problem"
    summary = page.attrs_by_id["error-summary-title"]
    assert summary is not None


def test_status_is_written_as_text_and_the_pane_note_is_polite(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    page = _assert_basics(no_graph_client.get(f"/claims/{claim_id}").text)
    assert "Waiting for review" in page.text_by_id["main"]
    for name in FieldName:
        evidence = page.text_by_id[f"f_{name.value}-evidence"]
        expected = "Found in the document" if name in FOUND else "Not in the document"
        assert evidence == expected
    note = page.attrs_by_id["pane-note"]
    assert note.get("aria-live") == "polite"
    # Chips name the line they show, so a link read alone still makes sense.
    chips = [a for a in page.links if "chip" in a.classes()]
    assert chips
    for chip in chips:
        assert chip.attrs.get("aria-label") == f"Show line {chip.text} in the email"


@pytest.mark.parametrize("graph", [False, True])
def test_hostile_text_in_a_document_and_a_value_is_escaped(
    no_graph_client: TestClient,
    intake: IntakeFactory,
    db_session: Session,
    graph: bool,
) -> None:
    client = intake().client if graph else no_graph_client
    units = [*UNITS, HOSTILE_LINE]
    found = {**FOUND, FieldName.LOSS_DESCRIPTION: (HOSTILE_LINE, len(units) - 1)}
    claim_id = make_pending_claim(db_session, units=units, found=found)

    pending = client.get(f"/claims/{claim_id}").text
    page = _assert_basics(pending)
    assert page.lines[-1] == HOSTILE_LINE
    assert page.controls["f_loss_description"].value == HOSTILE_LINE
    assert "&lt;script&gt;" in pending
    # The exact line text above proves `{{ 7*7 }}` was shown, not evaluated.

    form = page_form(client, claim_id)
    form["f_vehicle_make"] = HOSTILE_VALUE
    refused = client.post(f"/claims/{claim_id}/approve", data={**form, "reviewer_name": ""})
    assert refused.status_code == 422
    assert "<img" not in refused.text
    assert Page(refused.text).controls["f_vehicle_make"].value == HOSTILE_VALUE

    assert client.post(f"/claims/{claim_id}/approve", data=form).status_code == 200
    saved = client.get(f"/claims/{claim_id}").text
    _assert_basics(saved)
    assert "<img" not in saved
    assert "&lt;img src=x onerror=alert(1)&gt;" in saved
    queue = client.get("/claims").text
    assert "<script>alert" not in queue


def test_every_reject_box_has_its_own_name_and_the_evidence_as_description(
    no_graph_client: TestClient, db_session: Session
) -> None:
    """Spec 0008: the visible label is the same on every row, so a hidden field
    label makes each box's name distinct; the description stays the evidence."""
    claim_id = make_pending_claim(db_session)
    page = _assert_basics(no_graph_client.get(f"/claims/{claim_id}").text)

    names = {}
    for name in FOUND:
        box_id = f"reject_{name.value}"
        names[box_id] = page.label_for[box_id]
        assert names[box_id] == f"Wrong value, save this field empty: {FIELD_LABELS[name]}"
        described = page.controls[box_id].attrs.get("aria-describedby")
        assert described == f"f_{name.value}-evidence"
        assert page.text_by_id[described] == "Found in the document"
    assert len(set(names.values())) == len(FOUND) >= 2


def test_the_page_version_error_page_meets_the_same_basics(
    no_graph_client: TestClient, db_session: Session
) -> None:
    """Spec 0009, AC-3: the 422 for a bad `claim_version` passes the same checks,
    and its summary link lands on the heading, which can take focus."""
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    form["claim_version"] = "not a number"

    response = no_graph_client.post(f"/claims/{claim_id}/approve", data=form)

    assert response.status_code == 422
    page = _assert_basics(response.text)
    [(href, text)] = page.summary_links
    assert text == "Page version: reload the page"
    target = page.attrs_by_id[href.removeprefix("#")]
    assert target.get("tabindex") == "-1"
    assert "claim_version" not in page.controls


def test_the_stale_page_meets_the_same_basics(
    no_graph_client: TestClient, db_session: Session
) -> None:
    """Spec 0009, AC-5: the stale 409 is a message page like the others."""
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    form["claim_version"] = "2"

    response = no_graph_client.post(f"/claims/{claim_id}/approve", data=form)

    assert response.status_code == 409
    page = _assert_basics(response.text)
    assert [a.attrs.get("href") for a in page.links if "btn" in a.classes()] == [
        f"/claims/{claim_id}",
        "/claims",
    ]


def test_the_conflict_page_meets_the_same_basics(
    no_graph_client: TestClient, db_session: Session
) -> None:
    """Spec 0009, AC-15: the conflict notice is words in an alert, no Retry."""
    claim_id = make_pending_claim(db_session)
    approval = approve_claim(db_session, claim_id, "Dana", {}, seen_version=1)
    mark_conflict(db_session, approval.decision_id)
    db_session.flush()

    page = _assert_basics(no_graph_client.get(f"/claims/{claim_id}").text)

    assert "cannot be saved" in page.text_by_id["main"]
    assert not any(b.attrs.get("type") == "submit" for b in page.buttons)
    assert page.forms == []
