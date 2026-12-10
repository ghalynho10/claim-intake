"""The claim pages (spec 0007, AC-2, AC-3, AC-5, AC-6, AC-7): the review screen's
markup contract, a screen for every status, the htmx wiring, and the error and
redirect answers. The repo has no browser tests, so behaviour a browser decides
(Enter, focus, the swap) is pinned here through the markup it relies on and
checked by hand in `/check verify`."""

import hashlib
import json
import re
import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from claim_intake.api.app import create_app
from claim_intake.claims_system.client import PostgresClaimsSystem
from claim_intake.claims_system.fake import FailingClaimsSystem
from claim_intake.config import Settings
from claim_intake.db.claims import FieldResult, create_claim, save_fields
from claim_intake.db.models import Claim, Document, ExtractedField
from claim_intake.db.states import ClaimStatus, DocumentKind, EvidenceStatus
from claim_intake.fields import CHOICE_VALUES, FieldName
from claim_intake.llm.fake import scripted_reply
from claim_intake.ui.labels import FIELD_GROUPS, FIELD_LABELS
from claim_intake.ui.pages import (
    ERROR_TEXT,
    ERROR_TEXT_NO_CLAIM,
    EVIDENCE_TEXT,
    EXTRACTING_TITLE,
    FAILED_TITLE,
    NOT_FOUND_TEXT,
    REJECT_WARNING,
    SAVE_NOT_FINISHED,
    SAVED_TEXT,
    STATIC_DIR,
    short_id,
)
from conftest import IntakeFactory, build_settings
from intake_helpers import dev_packet, packet_body, packet_lines
from page_parser import Page
from review_helpers import FOUND, UNITS, claim_row, decisions, make_pending_claim, page_form

FIELD_IDS = [f"f_{name.value}" for name in FieldName]
ATTENTION = [name for name in FieldName if name not in FOUND]


def _get(client: TestClient, claim_id: uuid.UUID) -> tuple[str, Page]:
    response = client.get(f"/claims/{claim_id}")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    return response.text, Page(response.text)


def _set_status(db_session: Session, claim_id: uuid.UUID, status: ClaimStatus) -> None:
    db_session.execute(update(Claim).where(Claim.id == claim_id).values(status=status))
    db_session.flush()


def _review_buttons(page: Page) -> list[dict[str, str | None]]:
    return [b.attrs for b in page.buttons]


# --- The review screen (AC-3) ----------------------------------------------------


def test_fields_in_groups_with_labels_values_and_evidence_words(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    html, page = _get(no_graph_client, claim_id)

    assert page.lines == UNITS
    assert [c for c in page.controls if c.startswith("f_")] == FIELD_IDS
    for title, _ in FIELD_GROUPS:
        assert f'<legend class="group-title">{title}</legend>' in html
    for name in FieldName:
        key = f"f_{name.value}"
        assert page.label_for[key] == FIELD_LABELS[name]
        evidence = page.text_by_id[f"{key}-evidence"]
        if name in FOUND:
            assert page.controls[key].value == FOUND[name][0]
            assert evidence == EVIDENCE_TEXT[EvidenceStatus.FOUND]
        else:
            assert page.controls[key].value == ""
            assert evidence == EVIDENCE_TEXT[EvidenceStatus.ABSENT]


def test_choice_fields_are_selects_with_an_empty_option_only_when_absent(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    _, page = _get(no_graph_client, claim_id)

    for name, words in CHOICE_VALUES.items():
        control = page.controls[f"f_{name.value}"]
        assert control.tag == "select"
        if name in FOUND:
            assert control.options == list(words)
            assert control.value == FOUND[name][0]
        else:
            assert control.options == ["", *words]
            assert control.value == ""
    assert page.controls["f_policy_number"].tag == "input"


def _claim_with_spans(
    session: Session, cited: dict[FieldName, tuple[str, list[tuple[int, int]]]]
) -> uuid.UUID:
    """A pending claim on `UNITS` whose found fields carry the given unit ranges."""
    claim_id = create_claim(
        session, kind=DocumentKind.EMAIL, text="\n".join(UNITS), source_ref=None, units=UNITS
    )
    document_id = session.execute(
        select(Document.id).where(Document.claim_id == claim_id)
    ).scalar_one()
    results = [
        FieldResult(name, *cited[name]) if name in cited else FieldResult(name, None, [])
        for name in FieldName
    ]
    save_fields(session, claim_id, document_id, results, len(UNITS))
    session.flush()
    return claim_id


def test_chips_link_to_each_cited_line_and_lines_print_who_cites_them(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = _claim_with_spans(
        db_session,
        {
            FieldName.REPORTER_NAME: ("Ana Ruiz", [(1, 3)]),
            FieldName.LOSS_DATE: ("2026-01-02", [(0, 1), (2, 3)]),
        },
    )
    html, page = _get(no_graph_client, claim_id)

    reporter = page.attrs_by_id["row-f_reporter_name"]
    assert reporter["data-cites"] == "line-2 line-3"
    assert reporter["data-note"] == "Reporter name cites lines 2 and 3"
    assert page.attrs_by_id["row-f_loss_date"]["data-note"] == "Loss date cites lines 1 and 3"
    assert page.attrs_by_id["row-f_policy_number"]["data-note"] == "Policy number cites no line"
    chips = [(a.attrs.get("href"), a.text) for a in page.links if "chip" in a.classes()]
    assert chips == [("#line-2", "2"), ("#line-3", "3"), ("#line-1", "1"), ("#line-3", "3")]
    for link in page.links:
        if (link.attrs.get("href") or "").startswith("#"):
            assert link.attrs.get("hx-boost") == "false", link.attrs
    assert page.text_by_id["line-1"].endswith("Cited by Loss date")
    assert page.text_by_id["line-2"].endswith("Cited by Reporter name")
    assert page.text_by_id["line-3"].endswith("Cited by Reporter name and Loss date")
    assert "Cited by" not in page.text_by_id["line-4"]
    # The phone citation opens in place with the cited text.
    assert "<summary>Lines 2, 3</summary>" in html
    assert UNITS[1] in html.split('id="row-f_reporter_name"')[1].split('class="row"')[0]


def test_next_field_to_check_walks_the_attention_fields_in_contract_order(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    html, page = _get(no_graph_client, claim_id)

    bar = next(a for a in page.links if "btn-link" in a.classes())
    assert bar.attrs["href"] == f"#row-f_{ATTENTION[0].value}"
    assert bar.text.startswith("Next field to check")
    assert f"{len(ATTENTION)} fields need attention" in html
    nexts = {link.attrs["href"] for link in page.links if "next-link" in link.classes()}
    assert nexts == {f"#row-f_{n.value}" for n in ATTENTION[1:]}
    last = html.split(f'id="row-f_{ATTENTION[-1].value}"')[1].split('class="row"')[0]
    assert "next-link" not in last
    for name in FOUND:
        row = html.split(f'id="row-f_{name.value}"')[1].split('class="row"')[0]
        assert "next-link" not in row


def test_with_nothing_to_check_the_bar_says_so_and_has_no_link(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    db_session.execute(
        update(ExtractedField)
        .where(ExtractedField.claim_id == claim_id)
        .values(evidence_status="found", proposed_value="x", value="x")
    )
    db_session.flush()
    html, page = _get(no_graph_client, claim_id)
    assert "No fields need attention" in html
    assert not any("next-link" in a.classes() or "btn-link" in a.classes() for a in page.links)


def test_the_bar_shows_id_status_name_box_reject_and_approve(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    html, page = _get(no_graph_client, claim_id)

    assert f'Claim <span class="mono">{short_id(claim_id)}</span>' in html
    assert '<span class="badge b-waiting">Waiting for review</span>' in html
    assert page.label_for["reviewer_name"].startswith("Reviewer name")
    assert '<summary class="btn btn-secondary">Reject this claim</summary>' in html
    assert REJECT_WARNING == "Nothing will be saved. This cannot be undone here."
    assert REJECT_WARNING in html
    assert html.index('details class="reject"') < html.index('value="approve"')


# --- The form's buttons (AC-5, AC-7) -----------------------------------------------


def test_the_first_submit_button_is_a_disabled_hidden_guard(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    _, page = _get(no_graph_client, claim_id)

    [form] = page.forms
    assert form["action"] == f"/claims/{claim_id}/approve"
    assert form["method"] == "post"
    guard, reject, approve = _review_buttons(page)
    assert guard.get("class") == "guard"
    assert guard.get("type") == "submit"
    assert "disabled" in guard and "hidden" in guard
    assert guard.get("aria-hidden") == "true"
    assert "name" not in guard and "formaction" not in guard
    assert reject["formaction"] == f"/claims/{claim_id}/reject"
    assert reject["value"] == "reject"
    assert approve["value"] == "approve"
    assert "formaction" not in approve
    for button in (reject, approve):
        assert button["type"] == "submit"
        assert "action" in (button.get("class") or "").split()
        assert "name" not in button
    texts = [b.text for b in page.buttons]
    assert texts[1:] == ["Reject claimRejecting…", "Approve all 19 valuesApproving…"]


@pytest.mark.parametrize("htmx", [False, True])
def test_a_posted_reject_reaches_the_reject_route_only(
    no_graph_client: TestClient, db_session: Session, htmx: bool
) -> None:
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id)
    headers = {"HX-Request": "true", "HX-Boosted": "true"} if htmx else {}

    response = no_graph_client.post(
        f"/claims/{claim_id}/reject", data=form, headers=headers, follow_redirects=False
    )

    assert response.status_code == 303
    assert response.headers["location"] == f"/claims/{claim_id}"
    assert claim_row(db_session, claim_id).status is ClaimStatus.REJECTED
    [decision] = decisions(db_session, claim_id)
    assert decision.outcome.value == "rejected"


@pytest.mark.parametrize("htmx", [False, True])
def test_approve_answers_the_same_with_and_without_htmx(
    no_graph_client: TestClient, db_session: Session, htmx: bool
) -> None:
    claim_id = make_pending_claim(db_session)
    headers = {"HX-Request": "true", "HX-Boosted": "true"} if htmx else {}
    refused = no_graph_client.post(
        f"/claims/{claim_id}/approve", data={"reviewer_name": ""}, headers=headers
    )
    assert refused.status_code == 422
    assert "htmx-config" in refused.text
    done = no_graph_client.post(
        f"/claims/{claim_id}/approve",
        data=page_form(no_graph_client, claim_id),
        headers=headers,
        follow_redirects=False,
    )
    assert done.status_code == 303
    assert done.headers["location"] == f"/claims/{claim_id}"


# --- The htmx layer (AC-7) -----------------------------------------------------------


def _htmx_config(page: Page) -> dict[str, object]:
    [meta] = [m for m in page.metas if m.get("name") == "htmx-config"]
    config: dict[str, object] = json.loads(meta["content"] or "")
    return config


def test_pages_boost_and_configure_htmx_without_inline_script(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    html, page = _get(no_graph_client, claim_id)

    assert '<body hx-boost="true">' in html
    config = _htmx_config(page)
    assert config["historyCacheSize"] == 0
    handling = config["responseHandling"]
    assert isinstance(handling, list)
    catch_all = [h for h in handling if h["code"] == "..."]
    assert catch_all == [{"code": "...", "swap": True}]
    assert [s.get("src") for s in page.scripts] == ["/static/htmx.min.js", "/static/review.js"]
    assert all("defer" in s for s in page.scripts)
    [form] = page.forms
    assert form["hx-push-url"] == "false"
    assert form["hx-disabled-elt"] == ".review-form button.action"


HX = {"HX-Request": "true"}


def _focus_targets(html: str) -> list[tuple[str, dict[str, str | None]]]:
    return [(tag, a) for tag, a in Page(html).all_attrs if "autofocus" in a]


@pytest.mark.parametrize("htmx", [False, True])
def test_the_h1_takes_focus_only_after_a_swap_and_the_error_summary_always(
    no_graph_client: TestClient, db_session: Session, htmx: bool
) -> None:
    """A full page load starts at the top, so the skip link is the first Tab
    stop (AC-9); after a swap focus goes to the h1 (AC-7). htmx sends
    `HX-Request` on its requests, on the GET it follows after a 303 and on a
    history restore. The error summary takes focus on every load."""
    headers = HX if htmx else {}
    claim_id = make_pending_claim(db_session)
    responses = {
        "queue": no_graph_client.get("/claims", headers=headers),
        "review": no_graph_client.get(f"/claims/{claim_id}", headers=headers),
        "not found": no_graph_client.get(f"/claims/{uuid.uuid4()}", headers=headers),
    }
    refused = no_graph_client.post(
        f"/claims/{claim_id}/approve", data={"reviewer_name": ""}, headers=headers
    )
    _set_status(db_session, claim_id, ClaimStatus.EXTRACTING)
    responses["claim bar"] = no_graph_client.get(f"/claims/{claim_id}", headers=headers)

    for name, response in responses.items():
        focused = _focus_targets(response.text)
        if htmx:
            assert [tag for tag, _ in focused] == ["h1"], name
            assert focused[0][1]["tabindex"] == "-1", name
        else:
            assert focused == [], name
        assert response.headers["vary"] == "HX-Request", name
    assert refused.status_code == 422
    [(_, summary)] = _focus_targets(refused.text)
    assert summary["class"] == "summary" and summary["tabindex"] == "-1"
    assert refused.headers["vary"] == "HX-Request"


@pytest.fixture
def server_error_client(
    settings: Settings, sessions: sessionmaker[Session]
) -> Iterator[TestClient]:
    app_settings = build_settings(settings.database_url, anthropic_api_key=None)
    app = create_app(app_settings, sessions=sessions, run_startup_sweep=False)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def test_every_error_page_has_fixed_text_the_htmx_meta_and_one_focus_target(
    server_error_client: TestClient, db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = server_error_client
    claim_id = make_pending_claim(db_session)
    # As htmx sends them, so each page names its one focus target after a swap.
    not_found = client.get(f"/claims/{uuid.uuid4()}", headers=HX)
    unknown_path = client.get("/claims/x/y/z", headers=HX)
    wrong_method = client.delete(f"/claims/{claim_id}", headers=HX)
    refused = client.post(f"/claims/{claim_id}/approve", data={"reviewer_name": ""}, headers=HX)
    _set_status(db_session, claim_id, ClaimStatus.SAVED)
    conflict = client.post(f"/claims/{claim_id}/reject", data={"reviewer_name": "Dana"}, headers=HX)

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Ana Ruiz secret value")

    monkeypatch.setattr("claim_intake.ui.router.read_review", broken)
    crashed = client.get(f"/claims/{claim_id}", headers=HX)

    expected = [
        (not_found, 404),
        (unknown_path, 404),
        (wrong_method, 404),
        (refused, 422),
        (conflict, 409),
        (crashed, 500),
    ]
    for response, code in expected:
        assert response.status_code == code
        page = Page(response.text)
        assert "historyCacheSize" in json.dumps(_htmx_config(page))
        assert len([a for _, a in page.all_attrs if "autofocus" in a]) == 1
    assert NOT_FOUND_TEXT in unknown_path.text and NOT_FOUND_TEXT in wrong_method.text
    assert "Ana Ruiz secret value" not in crashed.text
    assert "Something went wrong" in crashed.text


def test_a_500_text_matches_its_buttons_with_and_without_a_claim(
    server_error_client: TestClient, db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a claim in the path the page sends you to the claim; with none,
    its text and its one button both send you to the queue."""
    claim_id = make_pending_claim(db_session)

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr("claim_intake.ui.router.read_review", broken)
    monkeypatch.setattr("claim_intake.ui.router.read_queue", broken)
    with_claim = server_error_client.get(f"/claims/{claim_id}")
    without_claim = server_error_client.get("/claims")

    def buttons(html: str) -> list[tuple[str, str | None]]:
        return [(a.text, a.attrs.get("href")) for a in Page(html).links if "btn" in a.classes()]

    assert with_claim.status_code == 500 and without_claim.status_code == 500
    assert ERROR_TEXT in with_claim.text and ERROR_TEXT_NO_CLAIM not in with_claim.text
    assert buttons(with_claim.text) == [
        ("Open the claim", f"/claims/{claim_id}"),
        ("Back to the claims queue", "/claims"),
    ]
    assert ERROR_TEXT_NO_CLAIM in without_claim.text and ERROR_TEXT not in without_claim.text
    assert buttons(without_claim.text) == [("Go to the claims queue", "/claims")]


def test_paths_outside_the_pages_keep_the_framework_answer(no_graph_client: TestClient) -> None:
    api = no_graph_client.get("/api/nope")
    assert api.status_code == 404
    assert api.json() == {"detail": "Not Found"}
    assert no_graph_client.get("/static/nope.js").status_code == 404
    assert "Claim not found" not in no_graph_client.get("/static/nope.js").text


@pytest.mark.parametrize("action", ["approve", "reject", "save"])
def test_a_get_of_an_action_path_goes_to_the_claim(
    no_graph_client: TestClient, db_session: Session, action: str
) -> None:
    claim_id = make_pending_claim(db_session)
    response = no_graph_client.get(f"/claims/{claim_id}/{action}", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == f"/claims/{claim_id}"
    missing = no_graph_client.get(f"/claims/{uuid.uuid4()}/{action}", follow_redirects=False)
    assert missing.status_code == 404
    assert no_graph_client.get(f"/claims/nope/{action}").status_code == 404


# --- A screen for every status (AC-2, AC-6) ----------------------------------------


def test_extracting_shows_the_document_and_check_again(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    _set_status(db_session, claim_id, ClaimStatus.EXTRACTING)
    html, page = _get(no_graph_client, claim_id)
    assert EXTRACTING_TITLE in html
    assert page.lines == UNITS
    check = next(a for a in page.links if a.text == "Check again")
    assert check.attrs["href"] == f"/claims/{claim_id}"
    assert page.forms == []


def test_failed_shows_the_document_and_a_notice(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = create_claim(
        db_session, kind=DocumentKind.EMAIL, text="Hi", source_ref=None, units=["Hi"]
    )
    _set_status(db_session, claim_id, ClaimStatus.FAILED)
    html, page = _get(no_graph_client, claim_id)
    assert FAILED_TITLE in html
    assert page.lines == ["Hi"]
    assert page.forms == []
    assert not any(a.text == "Check again" for a in page.links)


def test_approved_not_saved_shows_the_decision_payload_and_retry(
    intake: IntakeFactory, db_session: Session
) -> None:
    app = intake(claims_system=FailingClaimsSystem(PostgresClaimsSystem(), failures=1))
    claim_id = make_pending_claim(db_session)
    form = page_form(app.client, claim_id, "Dana Reyes")
    form["f_vehicle_year"] = "2019"
    app.client.post(f"/claims/{claim_id}/approve", data=form)

    html, page = _get(app.client, claim_id)
    assert SAVE_NOT_FINISHED in html
    assert "Approved by Dana Reyes" in html
    assert re.search(r'<time datetime="[\d-]+T[\d:]+Z">\d+ \w{3} \d{4}, \d\d:\d\d UTC</time>', html)
    [retry] = page.forms
    assert retry["action"] == f"/claims/{claim_id}/save"
    assert retry["hx-push-url"] == "false"
    assert [b.text for b in page.buttons] == ["Retry the saveSaving…"]
    assert html.count('class="saved-item"') == len(FieldName)
    assert "Corrected by you" in html and "The model left it empty." in html


def test_saved_shows_the_record_values_facts_and_corrections(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id, "Dana Reyes")
    form["f_reporter_name"] = "Ana R. Ruiz"
    no_graph_client.post(f"/claims/{claim_id}/approve", data=form)
    # A later edit of a field row never reaches the saved screen.
    db_session.execute(
        update(ExtractedField)
        .where(ExtractedField.claim_id == claim_id, ExtractedField.field_name == "policy_number")
        .values(value="Edited After Save")
    )
    db_session.flush()

    html, page = _get(no_graph_client, claim_id)

    assert SAVED_TEXT in html
    assert "Approved by Dana Reyes" in html
    assert "Claim version 1" in html
    assert re.search(r'Payload hash <code class="mono">[0-9a-f]{12}</code>', html)
    assert "Edited After Save" not in html
    items = re.findall(r'<div class="saved-item">(.*?)</div>', html, flags=re.DOTALL)
    assert len(items) == len(FieldName)
    by_label = {re.search(r"<dt>(.*?)</dt>", i).group(1): i for i in items}  # type: ignore[union-attr]
    reporter = by_label[FIELD_LABELS[FieldName.REPORTER_NAME]]
    assert "Ana R. Ruiz" in reporter
    assert "Corrected by you" in reporter
    assert "The model read: Ana Ruiz" in reporter
    assert "Corrected by you" not in by_label[FIELD_LABELS[FieldName.POLICY_NUMBER]]
    assert "Left empty" in by_label[FIELD_LABELS[FieldName.VEHICLE_YEAR]]
    assert page.forms == []


def test_rejected_shows_who_and_when_and_that_nothing_was_sent(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    no_graph_client.post(
        f"/claims/{claim_id}/reject", data={"reviewer_name": "Eli Moss", "claim_version": "1"}
    )
    html, page = _get(no_graph_client, claim_id)
    assert "Claim rejected" in html
    assert "Nothing was sent to the claims system." in html
    assert "Rejected by Eli Moss" in html
    assert re.search(r"<time datetime=", html)
    assert page.forms == []
    assert 'class="saved-item"' not in html


# --- 422: the typed values and "Changed by you" (AC-6) --------------------------------


def test_a_refused_form_marks_each_changed_field_with_the_model_value(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    form = page_form(no_graph_client, claim_id, "")
    form["f_reporter_name"] = "Anna Ruiz"
    form["f_policy_number"] = "  P-100  "  # only spaces differ: not a change
    form["f_vehicle_make"] = "Kia"

    page = Page(no_graph_client.post(f"/claims/{claim_id}/approve", data=form).text)

    for key, changed, model in [
        ("f_reporter_name", True, "The model read: Ana Ruiz"),
        ("f_vehicle_make", True, "The model left it empty."),
        ("f_policy_number", False, None),
        ("f_loss_date", False, None),
    ]:
        marker = page.attrs_by_id[f"{key}-changed"]
        described = (page.controls[key].attrs.get("aria-describedby") or "").split()
        if changed:
            assert "hidden" not in marker
            assert f"{key}-changed" in described
            assert model in page.text_by_id[f"{key}-changed"]
        else:
            assert "hidden" in marker
            assert f"{key}-changed" not in described
        assert described[-1] == f"{key}-evidence"
    assert page.controls["f_reporter_name"].attrs["data-model"] == "Ana Ruiz"
    assert page.controls["f_vehicle_make"].attrs["data-model"] == ""


# --- A packet posted through intake, and the static files ------------------------------


def test_page_for_a_posted_packet_shows_every_unit_in_order(intake: IntakeFactory) -> None:
    packet = dev_packet(0)
    app = intake(scripted_reply(packet_lines(packet)))
    body = app.client.post("/api/claims", json=packet_body(packet)).json()

    _, page = _get(app.client, uuid.UUID(body["id"]))

    units = [ln for ln in packet.documents[0].lines if ln.strip()]
    assert page.lines == [" ".join(u.split()) for u in units]
    for field in body["fields"]:
        assert page.controls[f"f_{field['name']}"].value == (field["value"] or "")


@pytest.mark.parametrize(
    ("path", "kind"), [("review.css", "text/css"), ("review.js", "javascript")]
)
def test_static_files_are_served(no_graph_client: TestClient, path: str, kind: str) -> None:
    response = no_graph_client.get(f"/static/{path}")
    assert response.status_code == 200
    assert kind in response.headers["content-type"]


def test_vendored_htmx_matches_its_recorded_version_and_hash(
    no_graph_client: TestClient,
) -> None:
    recorded = dict(
        line.split(": ", 1)
        for line in (STATIC_DIR / "htmx.version.txt").read_text(encoding="utf-8").splitlines()
        if ": " in line
    )
    served = no_graph_client.get("/static/htmx.min.js")
    assert served.status_code == 200
    assert hashlib.sha256(served.content).hexdigest() == recorded["sha256"]
    assert recorded["version"] == "2.0.11"
