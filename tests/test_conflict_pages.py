"""A save that can never succeed, as the reviewer and the clerk see it
(spec 0009, AC-15, AC-16, AC-18): the claim page says it needs an engineer and
offers no Retry, the queue says so too, and a Retry POST tries no save. The
status words say it as well, on the badge and in the queue (AC-19).
Real Postgres, the fake model client, no paid calls."""

import re
import uuid

from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.orm import Session

from claim_intake.claims_system.client import NewRecord, PostgresClaimsSystem
from claim_intake.claims_system.fake import FailingClaimsSystem
from claim_intake.db.models import Claim
from claim_intake.db.review import approve_claim, mark_conflict
from claim_intake.db.states import ClaimStatus, WriteStatus
from claim_intake.fields import FieldName
from claim_intake.payload import build_payload, payload_hash
from claim_intake.ui.pages import (
    CLAIM_STATUS_TEXT,
    CONFLICT_STATUS_TEXT,
    QUEUE_ATTENTION_TEXT,
    QUEUE_CONFLICT_TEXT,
    SAVE_NOT_FINISHED,
    SAVE_NOT_FINISHED_TITLE,
    WRITE_CONFLICT_TEXT,
    WRITE_CONFLICT_TITLE,
    claim_status_text,
    queue_attention_text,
)
from conftest import IntakeFactory, LogCollector
from page_parser import Page
from review_helpers import claim_row, decisions, make_pending_claim, page_form, records

RETRY_WORDS = "Retry sends those same values"


def _approved(db_session: Session, *, conflict: bool) -> uuid.UUID:
    """An approved claim whose save has not happened, its decision in
    `conflict` or still `pending`."""
    claim_id = make_pending_claim(db_session)
    approval = approve_claim(db_session, claim_id, "Dana", {}, seen_version=1)
    if conflict:
        mark_conflict(db_session, approval.decision_id)
    db_session.flush()
    return claim_id


def _notice(html: str) -> tuple[str, dict[str, str | None]]:
    page = Page(html)
    [notice] = [
        attrs for _tag, attrs in page.all_attrs if "notice" in (attrs.get("class") or "").split()
    ]
    return page.text_by_id["main"], notice


# --- the claim page (AC-15) -------------------------------------------------------


def test_a_conflict_says_it_needs_an_engineer_and_offers_no_retry(
    no_graph_client: TestClient, db_session: Session
) -> None:
    # covers: spec 0009 AC-15
    claim_id = _approved(db_session, conflict=True)

    html = no_graph_client.get(f"/claims/{claim_id}").text

    main, notice = _notice(html)
    assert WRITE_CONFLICT_TITLE in main and WRITE_CONFLICT_TEXT in main
    # The failed save notice's class and role.
    assert notice.get("class") == "notice b-unsaved"
    assert notice.get("role") == "alert"
    assert SAVE_NOT_FINISHED_TITLE not in html
    assert SAVE_NOT_FINISHED not in html and RETRY_WORDS not in html
    assert f'action="/claims/{claim_id}/save"' not in html
    assert "Retry the save" not in html


def test_a_pending_save_still_offers_retry(
    no_graph_client: TestClient, db_session: Session
) -> None:
    """The contrast case: a save that did not finish still gets Retry."""
    # covers: spec 0009 AC-15 (the contrast)
    claim_id = _approved(db_session, conflict=False)

    html = no_graph_client.get(f"/claims/{claim_id}").text

    assert SAVE_NOT_FINISHED in html and RETRY_WORDS in html
    assert f'action="/claims/{claim_id}/save"' in html
    assert WRITE_CONFLICT_TITLE not in html


def test_an_approval_whose_save_conflicts_lands_on_the_conflict_page(
    no_graph_client: TestClient, db_session: Session
) -> None:
    """End to end through the route: the claim version already has a record
    under another key, so the save after the approval ends in `conflict`."""
    # covers: spec 0009 AC-14, AC-15
    claim_id = make_pending_claim(db_session)
    other = build_payload(dict.fromkeys(FieldName, "someone else's value"))
    squatter = NewRecord(claim_id, 1, other, payload_hash(other), "another-key")
    PostgresClaimsSystem().write(db_session, squatter)
    db_session.flush()

    response = no_graph_client.post(
        f"/claims/{claim_id}/approve",
        data=page_form(no_graph_client, claim_id),
        follow_redirects=False,
    )

    assert response.status_code == 303
    assert claim_row(db_session, claim_id).status is ClaimStatus.APPROVED
    [decision] = decisions(db_session, claim_id)
    assert decision.write_status is WriteStatus.CONFLICT
    assert len(records(db_session, claim_id)) == 1
    html = no_graph_client.get(f"/claims/{claim_id}").text
    assert WRITE_CONFLICT_TITLE in html and "Retry the save" not in html


# --- the retry route (AC-18) --------------------------------------------------------


def test_retry_on_a_conflict_tries_no_save(
    intake: IntakeFactory, db_session: Session, app_log: LogCollector
) -> None:
    # covers: spec 0009 AC-18
    client = FailingClaimsSystem(PostgresClaimsSystem(), failures=0)
    app = intake(claims_system=client)
    claim_id = _approved(db_session, conflict=True)

    response = app.client.post(f"/claims/{claim_id}/save", follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == f"/claims/{claim_id}"
    assert client.write_calls == 0
    assert [r.event_data for r in app_log.events("review.save_outcome")] == [
        {"outcome": "conflict"}
    ]
    assert records(db_session, claim_id) == []
    [decision] = decisions(db_session, claim_id)
    assert decision.write_status is WriteStatus.CONFLICT


def test_retry_on_a_pending_save_still_saves(intake: IntakeFactory, db_session: Session) -> None:
    # covers: spec 0009 AC-18 (the contrast)
    client = FailingClaimsSystem(PostgresClaimsSystem(), failures=0)
    app = intake(claims_system=client)
    claim_id = _approved(db_session, conflict=False)

    response = app.client.post(f"/claims/{claim_id}/save", follow_redirects=False)

    assert response.status_code == 303
    assert client.write_calls == 1
    assert claim_row(db_session, claim_id).status is ClaimStatus.SAVED


# --- the queue (AC-16) ----------------------------------------------------------------


def _queue_row(html: str, claim_id: uuid.UUID) -> str:
    return html[html.index(f"/claims/{claim_id}") :].split("</tr>")[0]


def test_the_queue_labels_a_conflict_and_keeps_save_to_retry_for_the_rest(
    no_graph_client: TestClient, db_session: Session
) -> None:
    # covers: spec 0009 AC-16
    conflicted = _approved(db_session, conflict=True)
    pending = _approved(db_session, conflict=False)

    html = no_graph_client.get("/claims").text

    assert f'<td class="attention">{QUEUE_CONFLICT_TEXT}</td>' in _queue_row(html, conflicted)
    retry = QUEUE_ATTENTION_TEXT[ClaimStatus.APPROVED]
    assert f'<td class="attention">{retry}</td>' in _queue_row(html, pending)
    assert QUEUE_CONFLICT_TEXT not in _queue_row(html, pending)


def _badge(html: str) -> tuple[str, str]:
    """The claim bar badge's text and its class list (one badge per page)."""
    [(classes, text)] = re.findall(r'<span class="(badge [^"]*)">([^<]*)</span>', html)
    return text, classes


def test_the_status_words_say_a_conflict_on_the_badge_and_in_the_queue(
    no_graph_client: TestClient, db_session: Session
) -> None:
    # covers: spec 0009 AC-19
    conflicted = _approved(db_session, conflict=True)
    pending = _approved(db_session, conflict=False)
    others = {status: make_pending_claim(db_session) for status in _UNCHANGED}
    for status, claim_id in others.items():
        db_session.execute(update(Claim).where(Claim.id == claim_id).values(status=status))
    db_session.flush()

    queue = no_graph_client.get("/claims").text

    unsaved = CLAIM_STATUS_TEXT[ClaimStatus.APPROVED]
    for claim_id, words in ((conflicted, CONFLICT_STATUS_TEXT), (pending, unsaved)):
        page = no_graph_client.get(f"/claims/{claim_id}").text
        assert _badge(page) == (words, "badge b-unsaved")
        cell = f'<span class="status s-unsaved">{words}</span>'
        assert cell in _queue_row(queue, claim_id)
    assert CONFLICT_STATUS_TEXT not in _queue_row(queue, pending)
    for status, claim_id in others.items():
        page = no_graph_client.get(f"/claims/{claim_id}").text
        assert _badge(page)[0] == CLAIM_STATUS_TEXT[status]
        assert f">{CLAIM_STATUS_TEXT[status]}</span>" in _queue_row(queue, claim_id)
    # Only an approved claim in conflict gets the new words.
    for status in ClaimStatus:
        for write_status in (None, *WriteStatus):
            expected = (
                CONFLICT_STATUS_TEXT
                if (status, write_status) == (ClaimStatus.APPROVED, WriteStatus.CONFLICT)
                else CLAIM_STATUS_TEXT[status]
            )
            assert claim_status_text(status, write_status) == expected


# Each status the claim page draws its own way: `saved` and `rejected` on the
# decided page, `pending_review` on the review page, `extracting` and `failed`
# on the notice page, so every `claim_header` call site is drawn once.
_UNCHANGED = (
    ClaimStatus.SAVED,
    ClaimStatus.REJECTED,
    ClaimStatus.PENDING_REVIEW,
    ClaimStatus.EXTRACTING,
    ClaimStatus.FAILED,
)


def test_the_conflict_label_needs_an_approved_claim() -> None:
    # covers: spec 0009 AC-16
    assert queue_attention_text(ClaimStatus.APPROVED, 0, WriteStatus.CONFLICT) == (
        QUEUE_CONFLICT_TEXT
    )
    assert queue_attention_text(ClaimStatus.APPROVED, 0, WriteStatus.PENDING) == "Save to retry"
    assert queue_attention_text(ClaimStatus.APPROVED, 0, None) == "Save to retry"
    assert queue_attention_text(ClaimStatus.SAVED, 0, WriteStatus.WRITTEN) == "Decided"
