"""The page version on the review form (spec 0009, AC-1, AC-2, AC-3, AC-7,
AC-17): the hidden field, its strict parse rule and fixed 422, and the order
of the checks when the claim is not pending. Real Postgres, no model calls.

The stale cases, which need a version bump, are in `test_stale_approval.py`.
"""

import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.orm import Session

from claim_intake.db.models import Claim
from claim_intake.db.states import ClaimStatus
from claim_intake.fields import FieldName
from claim_intake.ui.forms import (
    VERSION_KEY,
    VERSION_TARGET,
    VERSION_TEXT,
    FormRejected,
    RejectForm,
    ReviewForm,
    field_key,
    parse_claim_version,
    parse_reject_form,
    parse_review_form,
)
from claim_intake.ui.pages import CONFLICT_TEXT, CONFLICT_TITLE
from page_parser import Page
from review_helpers import FOUND, make_pending_claim, page_form, written_state

# Each bad value as the form would send it: a list repeats the key, None drops it.
BAD_VERSIONS: list[list[str] | None] = [
    None,
    ["1", "1"],
    ["0"],
    ["-1"],
    ["+7"],
    [" 7"],
    ["7 "],
    ["7\n"],  # `int()` and a `$` anchored regex both accept it
    ["01"],
    ["1_0"],
    ["1.0"],
    [chr(0x0661)],  # ARABIC-INDIC DIGIT ONE
    [chr(0xFF11)],  # FULLWIDTH DIGIT ONE
    ["seven"],
    [""],
    ["2147483648"],
    ["9" * 40],
]


def _items(version: list[str] | None) -> list[tuple[str, str]]:
    """A valid form but for the version: the found values, the rest empty."""
    values = {name: FOUND[name][0] if name in FOUND else "" for name in FieldName}
    return [
        *((field_key(name), value) for name, value in values.items()),
        ("reviewer_name", "Dana"),
        *((VERSION_KEY, one) for one in version or []),
    ]


# --- the parse rule, pure (AC-2) ----------------------------------------------


@pytest.mark.parametrize("version", BAD_VERSIONS)
def test_a_bad_version_is_none(version: list[str] | None) -> None:
    # covers: spec 0009 AC-2
    assert parse_claim_version(_items(version)) is None


@pytest.mark.parametrize(("sent", "expected"), [("1", 1), ("42", 42), ("2147483647", 2147483647)])
def test_a_good_version_is_its_number(sent: str, expected: int) -> None:
    # covers: spec 0009 AC-2 (the top of the column's range still parses)
    assert parse_claim_version(_items([sent])) == expected
    review = parse_review_form(_items([sent]), set(FOUND), {})
    assert isinstance(review, ReviewForm) and review.claim_version == expected
    reject = parse_reject_form(_items([sent]))
    assert isinstance(reject, RejectForm) and reject.claim_version == expected


@pytest.mark.parametrize("version", BAD_VERSIONS)
def test_both_forms_give_the_fixed_error_first_and_never_refill_the_version(
    version: list[str] | None,
) -> None:
    """AC-3: one fixed message, targeting the heading, before any box error."""
    # covers: spec 0009 AC-2, AC-3
    for result in (
        parse_review_form(_items(version), set(FOUND), {}),
        parse_reject_form(_items(version)),
    ):
        assert isinstance(result, FormRejected)
        [error] = result.errors
        assert (error.target, error.text) == (VERSION_TARGET, VERSION_TEXT)
        assert VERSION_KEY not in result.refill


def test_the_version_error_comes_before_the_field_and_name_errors() -> None:
    # covers: spec 0009 AC-3
    items = [(k, v) for k, v in _items(None) if k != "reviewer_name"]
    items = [(k, "" if k == field_key(FieldName.POLICY_NUMBER) else v) for k, v in items]
    result = parse_review_form(items, set(FOUND), {})
    assert isinstance(result, FormRejected)
    assert [e.target for e in result.errors] == [
        VERSION_TARGET,
        field_key(FieldName.POLICY_NUMBER),
        "reviewer_name",
    ]


# --- the page (AC-1) ------------------------------------------------------------


def test_the_one_form_carries_the_claim_version_for_both_buttons(
    no_graph_client: TestClient, db_session: Session
) -> None:
    # covers: spec 0009 AC-1
    claim_id = make_pending_claim(db_session)
    html = no_graph_client.get(f"/claims/{claim_id}").text
    page = Page(html)

    # One form, one hidden version, holding the claim's version.
    assert len(page.forms) == 1
    assert page.hidden[VERSION_KEY] == ["1"]
    # Approve is the form's own action and Reject a `formaction` on a button
    # inside that form, so both send every input of it, the version included.
    [approve] = [b for b in page.buttons if b.attrs.get("value") == "approve"]
    [reject] = [b for b in page.buttons if b.attrs.get("value") == "reject"]
    assert page.forms[0].get("action") == f"/claims/{claim_id}/approve"
    assert approve.attrs.get("formaction") is None
    assert reject.attrs.get("formaction") == f"/claims/{claim_id}/reject"
    assert html.index("<form") < html.index('name="claim_version"') < html.index("</form>")
    assert html.index("<form") < html.index('value="reject"') < html.index("</form>")


# --- a bad version on a pending claim: the 422 (AC-2, AC-3) ---------------------


@pytest.mark.parametrize("action", ["approve", "reject"])
@pytest.mark.parametrize("version", BAD_VERSIONS)
def test_a_bad_version_is_a_422_and_nothing_is_written(
    no_graph_client: TestClient,
    db_session: Session,
    action: str,
    version: list[str] | None,
) -> None:
    # covers: spec 0009 AC-2, AC-3
    claim_id = make_pending_claim(db_session)
    form: dict[str, str | list[str]] = dict(page_form(no_graph_client, claim_id))
    del form[VERSION_KEY]
    if version is not None:
        form[VERSION_KEY] = version
    before = written_state(db_session, claim_id)

    response = no_graph_client.post(f"/claims/{claim_id}/{action}", data=form)

    assert response.status_code == 422
    assert written_state(db_session, claim_id) == before
    page = Page(response.text)
    assert page.summary_links[0] == (f"#{VERSION_TARGET}", VERSION_TEXT)
    # The page is drawn again at the claim's own version, never the sent one.
    assert page.hidden[VERSION_KEY] == ["1"]


def test_the_version_error_links_to_the_review_heading(
    no_graph_client: TestClient, db_session: Session
) -> None:
    """AC-3: a hidden input cannot take focus, so the link goes to the h1,
    which can (`tabindex="-1"`)."""
    # covers: spec 0009 AC-3
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    form[VERSION_KEY] = "x"

    page = Page(no_graph_client.post(f"/claims/{claim_id}/approve", data=form).text)

    heading = page.attrs_by_id[VERSION_TARGET]
    assert heading.get("tabindex") == "-1"
    assert page.text_by_id[VERSION_TARGET].startswith("Claim ")
    assert [href for href, _ in page.summary_links] == [f"#{VERSION_TARGET}"]


# --- not pending: the existing 409 (AC-7, AC-17) --------------------------------


def _set_status(session: Session, claim_id: uuid.UUID, status: ClaimStatus) -> None:
    session.execute(update(Claim).where(Claim.id == claim_id).values(status=status))
    session.flush()


@pytest.mark.parametrize("action", ["approve", "reject"])
@pytest.mark.parametrize("version", [None, ["1", "1"], ["seven"], ["2147483648"]])
def test_a_bad_version_on_a_claim_not_pending_is_the_not_pending_409(
    no_graph_client: TestClient,
    db_session: Session,
    action: str,
    version: list[str] | None,
) -> None:
    """AC-17: not the 422 and not the stale page."""
    # covers: spec 0009 AC-17
    claim_id = make_pending_claim(db_session)
    form: dict[str, str | list[str]] = dict(page_form(no_graph_client, claim_id))
    del form[VERSION_KEY]
    if version is not None:
        form[VERSION_KEY] = version
    _set_status(db_session, claim_id, ClaimStatus.EXTRACTING)
    before = written_state(db_session, claim_id)

    response = no_graph_client.post(f"/claims/{claim_id}/{action}", data=form)

    assert response.status_code == 409
    assert CONFLICT_TITLE in response.text and CONFLICT_TEXT in response.text
    assert written_state(db_session, claim_id) == before


@pytest.mark.parametrize("action", ["approve", "reject"])
@pytest.mark.parametrize("status", [ClaimStatus.APPROVED, ClaimStatus.SAVED, ClaimStatus.REJECTED])
def test_the_current_version_on_a_decided_claim_is_the_not_pending_409(
    no_graph_client: TestClient,
    db_session: Session,
    action: str,
    status: ClaimStatus,
) -> None:
    """AC-7: unchanged from spec 0007."""
    # covers: spec 0009 AC-7
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    _set_status(db_session, claim_id, status)
    before = written_state(db_session, claim_id)

    response = no_graph_client.post(f"/claims/{claim_id}/{action}", data=form)

    assert response.status_code == 409
    assert CONFLICT_TITLE in response.text
    assert f'href="/claims/{claim_id}"' in response.text
    assert written_state(db_session, claim_id) == before


def test_a_second_approval_at_the_same_version_is_the_not_pending_409(
    no_graph_client: TestClient, db_session: Session
) -> None:
    """AC-7: the decision that lost gets the not pending page, not the stale one."""
    # covers: spec 0009 AC-7
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    assert no_graph_client.post(f"/claims/{claim_id}/approve", data=form).status_code == 200

    second = no_graph_client.post(f"/claims/{claim_id}/reject", data=form)

    assert second.status_code == 409
    assert CONFLICT_TITLE in second.text
