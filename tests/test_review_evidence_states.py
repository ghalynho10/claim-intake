"""State rows and not proven rows on the review screen (spec 0011, AC-20 to AC-24).

Real Postgres and the real pages, through the no graph app. The claim's rows
come from a fake reply through the real parser (`make_states_claim`).
"""

import uuid

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from claim_intake.db.states import EvidenceStatus, ReviewStatus, UnprovenReason, ValueOrigin
from claim_intake.fields import CHOICE_VALUES, FieldName
from claim_intake.ui.pages import EVIDENCE_TEXT, NOT_GIVEN, UNPROVEN_TEXT
from page_parser import Page
from review_helpers import (
    STATE_ROWS,
    STATE_UNITS,
    UNITS,
    UNPROVEN_FIELD,
    field_rows,
    make_states_claim,
    page_form,
)
from test_review_a11y import _assert_basics


def _page(client: TestClient, claim_id: uuid.UUID) -> Page:
    response = client.get(f"/claims/{claim_id}")
    assert response.status_code == 200
    return Page(response.text)


def _classes(page: Page, element_id: str) -> list[str]:
    return (page.attrs_by_id[element_id].get("class") or "").split()


def test_the_claim_has_the_rows_the_tests_rely_on(db_session: Session) -> None:
    rows = field_rows(db_session, make_states_claim(db_session))
    for name, state in STATE_ROWS.items():
        assert rows[name].evidence_status is state
    assert rows[UNPROVEN_FIELD].unproven_reason is UnprovenReason.UNCITED_VALUE


def test_a_state_row_shows_its_status_its_cited_lines_and_an_empty_box(
    no_graph_client: TestClient, db_session: Session
) -> None:
    # covers: spec 0011 AC-22
    page = _page(no_graph_client, make_states_claim(db_session))
    for name, state in STATE_ROWS.items():
        key = f"f_{name.value}"
        assert page.text_by_id[f"{key}-evidence"] == EVIDENCE_TEXT[state]
        assert _classes(page, f"{key}-evidence") == ["badge", f"b-{state.value}"]
        numbers = [u + 1 for u in STATE_UNITS[name]]
        row = page.text_by_id[f"row-{key}"]
        assert (page.attrs_by_id[f"row-{key}"].get("data-cites") or "").split() == [
            f"line-{n}" for n in numbers
        ]
        # The chips and the phone detail list name each cited line.
        for n in numbers:
            assert UNITS[n - 1] in row
        assert "None" not in row.split()
        control = page.controls[key]
        assert control.value == ""
        if name in CHOICE_VALUES:
            # The empty "Not given" choice comes first, as on an absent row.
            assert control.options[0] == ""
            assert NOT_GIVEN in row
        # Only a found value can be rejected.
        assert f"reject_{name.value}" not in page.controls


def test_an_unproven_row_has_its_own_badge_class_and_text(
    no_graph_client: TestClient, db_session: Session
) -> None:
    # covers: spec 0011 AC-20, AC-24 (b-unproven), and a plain absent row unchanged
    page = _page(no_graph_client, make_states_claim(db_session))
    key = f"f_{UNPROVEN_FIELD.value}"
    assert page.text_by_id[f"{key}-evidence"] == UNPROVEN_TEXT
    assert _classes(page, f"{key}-evidence") == ["badge", "b-unproven"]
    assert page.controls[key].value == ""
    absent = "f_vehicle_year"
    assert page.text_by_id[f"{absent}-evidence"] == EVIDENCE_TEXT[EvidenceStatus.ABSENT]
    assert _classes(page, f"{absent}-evidence") == ["badge", "b-absent"]


def test_state_and_unproven_rows_name_their_words_badge_in_the_box_description(
    no_graph_client: TestClient, db_session: Session
) -> None:
    # covers: spec 0011 AC-24 (words, the shared badge id, aria-describedby)
    page = _page(no_graph_client, make_states_claim(db_session))
    for name in [*STATE_ROWS, UNPROVEN_FIELD]:
        key = f"f_{name.value}"
        assert page.text_by_id[f"{key}-evidence"].strip()
        described = (page.controls[key].attrs.get("aria-describedby") or "").split()
        assert described[-1] == f"{key}-evidence"


def test_the_states_page_meets_the_wcag_basics(
    no_graph_client: TestClient, db_session: Session
) -> None:
    # covers: spec 0011 AC-24 (labelled controls, landmarks, no inline script)
    _assert_basics(no_graph_client.get(f"/claims/{make_states_claim(db_session)}").text)


def test_a_typed_value_on_a_state_row_is_saved_as_a_correction(
    no_graph_client: TestClient, db_session: Session
) -> None:
    # covers: spec 0011 AC-23 (a text state row and a choice state row)
    claim_id = make_states_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    form["f_loss_date"] = "2026-01-02"
    form["f_police_report_filed"] = "yes"
    response = no_graph_client.post(
        f"/claims/{claim_id}/approve", data=form, follow_redirects=False
    )
    assert response.status_code == 303, response.text

    rows = field_rows(db_session, claim_id)
    for name, typed in [
        (FieldName.LOSS_DATE, "2026-01-02"),
        (FieldName.POLICE_REPORT_FILED, "yes"),
    ]:
        row = rows[name]
        assert row.value == typed
        assert row.value_origin is ValueOrigin.HUMAN_ENTERED
        assert row.review_status is ReviewStatus.CORRECTED
        assert row.evidence_status is STATE_ROWS[name]
        assert row.proposed_value is None
    untouched = rows[FieldName.VEHICLE_MAKE]
    assert (untouched.value, untouched.review_status) == (None, ReviewStatus.APPROVED)


def test_a_typed_value_on_the_not_proven_row_is_saved_and_keeps_its_reason(
    no_graph_client: TestClient, db_session: Session
) -> None:
    # covers: spec 0011 AC-16, AC-17 (a reviewer value on an unproven absent row
    # passes both CHECKs: the row stays absent, so its reason stays legal)
    claim_id = make_states_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    form[f"f_{UNPROVEN_FIELD.value}"] = "Ana Ruiz"
    response = no_graph_client.post(
        f"/claims/{claim_id}/approve", data=form, follow_redirects=False
    )
    assert response.status_code == 303, response.text

    row = field_rows(db_session, claim_id)[UNPROVEN_FIELD]
    assert row.value == "Ana Ruiz"
    assert row.value_origin is ValueOrigin.HUMAN_ENTERED
    assert row.review_status is ReviewStatus.CORRECTED
    assert row.evidence_status is EvidenceStatus.ABSENT
    assert row.unproven_reason is UnprovenReason.UNCITED_VALUE
