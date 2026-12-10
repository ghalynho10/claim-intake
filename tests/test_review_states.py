"""Evidence states and the hand check flag on the review screen (spec 0008, AC-2 to AC-5).

Real Postgres and the real pages, through the no graph app.
"""

import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.orm import Session

from claim_intake.db.models import ExtractedField
from claim_intake.db.states import ClaimStatus, EvidenceStatus
from claim_intake.fields import CHOICE_VALUES, CLOSE_LOOK_FIELDS, FieldName
from claim_intake.ui.pages import CLOSE_LOOK_TEXT, EVIDENCE_TEXT
from page_parser import Page
from review_helpers import FOUND, claim_row, make_pending_claim, page_form

# Fields the default claim leaves absent, seeded into the other three states.
SEEDED: dict[FieldName, EvidenceStatus] = {
    FieldName.VEHICLE_MAKE: EvidenceStatus.UNREADABLE,
    FieldName.OTHER_PARTY_NAME: EvidenceStatus.CONFLICTING,
    FieldName.POLICE_REPORT_FILED: EvidenceStatus.AMBIGUOUS,
}


def _page(client: TestClient, claim_id: uuid.UUID) -> Page:
    response = client.get(f"/claims/{claim_id}")
    assert response.status_code == 200
    return Page(response.text)


def _seed(session: Session, claim_id: uuid.UUID, states: dict[FieldName, EvidenceStatus]) -> None:
    for name, status in states.items():
        session.execute(
            update(ExtractedField)
            .where(ExtractedField.claim_id == claim_id, ExtractedField.field_name == name.value)
            .values(evidence_status=status)
        )
    session.flush()


def _expected(name: FieldName) -> EvidenceStatus:
    if name in SEEDED:
        return SEEDED[name]
    return EvidenceStatus.FOUND if name in FOUND else EvidenceStatus.ABSENT


def test_the_close_look_fields_are_the_three_choice_fields_in_contract_order() -> None:
    in_order = tuple(name for name in FieldName if name in CHOICE_VALUES)
    assert in_order == CLOSE_LOOK_FIELDS


def test_every_field_the_containment_check_skips_is_flagged() -> None:
    """The key invariant: no field is both unchecked and unflagged. The parser
    skips exactly the `CHOICE_VALUES` fields (pinned in test_evidence.py)."""
    assert set(CHOICE_VALUES) <= set(CLOSE_LOOK_FIELDS)


def test_every_row_shows_exactly_one_status_text_for_each_of_the_five_states(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    _seed(db_session, claim_id, SEEDED)
    page = _page(no_graph_client, claim_id)

    shown = set()
    for name in FieldName:
        key = f"f_{name.value}"
        row = page.text_by_id[f"row-{key}"]
        in_row = [text for text in EVIDENCE_TEXT.values() if text in row]
        assert in_row == [EVIDENCE_TEXT[_expected(name)]], name
        assert page.text_by_id[f"{key}-evidence"] == EVIDENCE_TEXT[_expected(name)]
        shown.add(_expected(name))
    assert shown == set(EvidenceStatus)


def test_check_by_hand_shows_on_found_close_look_fields_only(
    no_graph_client: TestClient, db_session: Session
) -> None:
    # The default claim finds two choice fields and leaves the third absent.
    claim_id = make_pending_claim(db_session)
    page = _page(no_graph_client, claim_id)

    flagged = {
        name for name in FieldName if CLOSE_LOOK_TEXT in page.text_by_id[f"row-f_{name.value}"]
    }
    assert flagged == {FieldName.REPORTER_RELATIONSHIP, FieldName.INJURIES_REPORTED}
    assert FieldName.POLICE_REPORT_FILED not in FOUND
    for name in flagged:
        key = f"f_{name.value}"
        assert page.text_by_id[f"{key}-check"] == CLOSE_LOOK_TEXT
        described = (page.controls[key].attrs.get("aria-describedby") or "").split()
        assert described == [f"{key}-check", f"{key}-evidence"]
    for name in set(FieldName) - flagged:
        key = f"f_{name.value}"
        assert f"{key}-check" not in page.attrs_by_id
        assert f"{key}-check" not in (page.controls[key].attrs.get("aria-describedby") or "")


@pytest.mark.parametrize(
    "status", [EvidenceStatus.UNREADABLE, EvidenceStatus.CONFLICTING, EvidenceStatus.AMBIGUOUS]
)
def test_a_close_look_field_that_is_not_found_is_not_flagged(
    no_graph_client: TestClient, db_session: Session, status: EvidenceStatus
) -> None:
    claim_id = make_pending_claim(db_session)
    _seed(db_session, claim_id, {FieldName.POLICE_REPORT_FILED: status})
    page = _page(no_graph_client, claim_id)
    assert CLOSE_LOOK_TEXT not in page.text_by_id["row-f_police_report_filed"]


def test_a_flagged_field_after_a_422_keeps_the_order_error_changed_check_evidence(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    form["f_reporter_relationship"] = "spouse"
    form["f_injuries_reported"] = ""
    response = no_graph_client.post(f"/claims/{claim_id}/approve", data=form)
    assert response.status_code == 422
    page = Page(response.text)

    changed = page.controls["f_reporter_relationship"].attrs.get("aria-describedby") or ""
    assert changed.split() == [
        "f_reporter_relationship-changed",
        "f_reporter_relationship-check",
        "f_reporter_relationship-evidence",
    ]
    error = page.controls["f_injuries_reported"].attrs.get("aria-describedby") or ""
    assert error.split() == [
        "f_injuries_reported-error",
        "f_injuries_reported-changed",
        "f_injuries_reported-check",
        "f_injuries_reported-evidence",
    ]


def test_approve_needs_nothing_for_a_flagged_field(
    no_graph_client: TestClient, db_session: Session
) -> None:
    """AC-5, a regression guard: the 19 values, the page's hidden version
    (spec 0009) and a name are enough."""
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    expected = {f"f_{name.value}" for name in FieldName} | {"reviewer_name", "claim_version"}
    assert set(form) == expected

    response = no_graph_client.post(
        f"/claims/{claim_id}/approve", data=form, follow_redirects=False
    )
    assert response.status_code == 303
    assert claim_row(db_session, claim_id).status in (ClaimStatus.APPROVED, ClaimStatus.SAVED)
