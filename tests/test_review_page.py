"""The review page (spec 0005, AC-1, AC-10): the document's lines, the 19 fields
with value, evidence status and cited text, the status dependent views, and the
vendored static files."""

import hashlib
import re
import uuid
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.orm import Session

from claim_intake.db.models import Claim
from claim_intake.db.states import ClaimStatus
from claim_intake.fields import CHOICE_VALUES, FieldName
from claim_intake.llm.fake import scripted_reply
from claim_intake.ui.pages import STATIC_DIR, TEMPLATES_DIR
from conftest import IntakeFactory
from intake_helpers import dev_packet, packet_body, packet_lines
from page_parser import Page
from review_helpers import FOUND, UNITS, make_pending_claim, page_form

FIELD_IDS = [f"f_{name.value}" for name in FieldName]


def _page(client: TestClient, claim_id: uuid.UUID) -> Page:
    response = client.get(f"/claims/{claim_id}")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    return Page(response.text)


def _set_status(db_session: Session, claim_id: uuid.UUID, status: ClaimStatus) -> None:
    db_session.execute(update(Claim).where(Claim.id == claim_id).values(status=status))
    db_session.flush()


def test_pending_page_shows_lines_fields_status_and_cited_text(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    page = _page(no_graph_client, claim_id)

    assert page.lines == UNITS
    assert [c for c in page.controls if c.startswith("f_")] == FIELD_IDS
    for name in FieldName:
        key = f"f_{name.value}"
        control = page.controls[key]
        evidence = page.text_by_id[f"{key}-evidence"]
        assert page.label_for[key] == name.value.replace("_", " ")
        if name in FOUND:
            value, position = FOUND[name]
            assert control.value == value
            assert "Evidence: Found in the document" in evidence
            assert f"Line {position + 1}: {UNITS[position]}" in evidence
        else:
            assert control.value == ""
            assert evidence == "Evidence: Not in the document"


def test_choice_fields_are_selects_with_an_empty_option_only_when_absent(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    page = _page(no_graph_client, claim_id)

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


def test_page_for_a_posted_packet_shows_every_unit_in_order(intake: IntakeFactory) -> None:
    packet = dev_packet(0)
    app = intake(scripted_reply(packet_lines(packet)))
    response = app.client.post("/api/claims", json=packet_body(packet))
    body = response.json()

    page = _page(app.client, uuid.UUID(body["id"]))

    units = [ln for ln in packet.documents[0].lines if ln.strip()]
    assert page.lines == [" ".join(u.split()) for u in units]
    for field in body["fields"]:
        control = page.controls[f"f_{field['name']}"]
        assert control.value == (field["value"] or "")
        for cite in field["citations"]:
            assert " ".join(cite["text"].split()) in page.text_by_id[f"f_{field['name']}-evidence"]


def test_saved_page_shows_the_record_read_only(
    no_graph_client: TestClient, db_session: Session
) -> None:
    claim_id = make_pending_claim(db_session)
    no_graph_client.post(f"/claims/{claim_id}/approve", data=page_form(no_graph_client, claim_id))

    html = no_graph_client.get(f"/claims/{claim_id}").text
    page = Page(html)

    assert "Approved and saved to the claims system" in html
    assert page.text_by_id["record-title"] == "Saved record"
    assert "<dt>Claim version</dt><dd>1</dd>" in html
    assert re.search(r"<dt>Written at</dt><dd>\d{4}-\d\d-\d\dT", html)
    assert re.search(r"<dt>Payload hash</dt><dd><code>[0-9a-f]{12}</code></dd>", html)
    assert not any(c.startswith("f_") for c in page.controls)
    assert "P-100" in html
    assert "<form" not in html


def test_extracting_and_failed_claims_show_a_notice_and_no_form(
    no_graph_client: TestClient, db_session: Session
) -> None:
    for status, text in [
        (ClaimStatus.EXTRACTING, "Extracting: the fields are not ready yet"),
        (ClaimStatus.FAILED, "Extraction failed: there are no fields to review"),
    ]:
        claim_id = make_pending_claim(db_session)
        _set_status(db_session, claim_id, status)
        html = no_graph_client.get(f"/claims/{claim_id}").text
        assert text in html
        assert "<form" not in html


def test_static_css_is_served(no_graph_client: TestClient) -> None:
    response = no_graph_client.get("/static/review.css")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/css")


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


def test_no_template_loads_htmx_or_marks_text_safe() -> None:
    """HTMX stays unused until feature 7, and nothing bypasses autoescape."""
    for template in Path(TEMPLATES_DIR).glob("*.html"):
        source = template.read_text(encoding="utf-8")
        assert "htmx" not in source
        assert "|safe" not in source.replace(" ", "")
        assert "autoescape false" not in source
        assert "<script" not in source


def test_a_missing_static_file_is_404(no_graph_client: TestClient) -> None:
    assert no_graph_client.get("/static/nope.js").status_code == 404
