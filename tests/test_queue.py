"""The claims queue (spec 0007, AC-1) and the `updated_at` it orders by, on real
Postgres. Each test first removes every claim inside its own rolled back
transaction, so counts and order see only what the test made."""

import re
import uuid
from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient
from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from claim_intake.claims_system.client import PostgresClaimsSystem
from claim_intake.db.claims import create_claim
from claim_intake.db.models import Claim, ExtractedField
from claim_intake.db.queue import CLOSED_LIMIT, read_queue
from claim_intake.db.review import approve_claim, reject_claim
from claim_intake.db.states import ClaimStatus, DocumentKind
from claim_intake.fields import FieldName
from claim_intake.graph.save import save_approved
from claim_intake.ui.pages import short_id
from review_helpers import FOUND, claim_row, delete_claim, make_pending_claim

T0 = datetime(2026, 6, 13, 12, 0, tzinfo=UTC)


def _clear(session: Session) -> None:
    for claim_id in session.execute(select(Claim.id)).scalars().all():
        delete_claim(session, claim_id)
    session.flush()


def _claim(
    session: Session,
    status: ClaimStatus,
    *,
    created: datetime = T0,
    updated: datetime = T0,
    fields: bool = True,
) -> uuid.UUID:
    if fields:
        claim_id = make_pending_claim(session)
    else:
        claim_id = create_claim(
            session, kind=DocumentKind.EMAIL, text="Hello", source_ref=None, units=["Hello"]
        )
    session.execute(
        update(Claim)
        .where(Claim.id == claim_id)
        .values(status=status, created_at=created, updated_at=updated)
    )
    session.flush()
    return claim_id


def _ids_in_order(html: str) -> tuple[list[str], list[str]]:
    """The claim links of the Needs action table and of the Closed table."""
    needs, _, closed = html.partition('id="closed-title"')
    pattern = r'class="claim-link" href="/claims/([0-9a-f-]{36})"'
    return re.findall(pattern, needs), re.findall(pattern, closed)


def test_groups_and_order(no_graph_client: TestClient, db_session: Session) -> None:
    _clear(db_session)
    later = _claim(db_session, ClaimStatus.PENDING_REVIEW, created=T0 + timedelta(minutes=5))
    older = _claim(db_session, ClaimStatus.PENDING_REVIEW, created=T0)
    retry = _claim(db_session, ClaimStatus.APPROVED, created=T0 - timedelta(days=1))
    reading = _claim(
        db_session, ClaimStatus.EXTRACTING, created=T0 - timedelta(days=2), fields=False
    )
    saved = _claim(db_session, ClaimStatus.SAVED, updated=T0 + timedelta(hours=1))
    rejected = _claim(db_session, ClaimStatus.REJECTED, updated=T0 + timedelta(hours=3))
    failed = _claim(db_session, ClaimStatus.FAILED, updated=T0 + timedelta(hours=2), fields=False)

    response = no_graph_client.get("/claims")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    needs, closed = _ids_in_order(response.text)
    assert needs == [str(older), str(later), str(retry), str(reading)]
    assert closed == [str(rejected), str(failed), str(saved)]
    assert re.search(r'Needs action <span class="count">4</span>', response.text)
    assert re.search(r'Closed <span class="count">3</span>', response.text)
    assert "Showing the latest" not in response.text


def test_closed_ties_break_on_id_newest_first(db_session: Session) -> None:
    _clear(db_session)
    a = _claim(db_session, ClaimStatus.SAVED, fields=False)
    b = _claim(db_session, ClaimStatus.SAVED, fields=False)
    queue = read_queue(db_session)
    assert [row.id for row in queue.closed] == sorted([a, b], reverse=True)


def test_closed_shows_the_latest_25_of_n(no_graph_client: TestClient, db_session: Session) -> None:
    _clear(db_session)
    made = [
        _claim(db_session, ClaimStatus.FAILED, updated=T0 + timedelta(minutes=i), fields=False)
        for i in range(CLOSED_LIMIT + 2)
    ]

    html = no_graph_client.get("/claims").text

    _, closed = _ids_in_order(html)
    assert closed == [str(c) for c in reversed(made)][:CLOSED_LIMIT]
    assert re.search(r'Closed <span class="count">27</span>', html)
    assert "Showing the latest 25 of 27" in html
    queue = read_queue(db_session)
    assert (len(queue.closed), queue.closed_total) == (25, 27)


def test_each_row_shows_id_time_reporter_status_and_attention(
    no_graph_client: TestClient, db_session: Session
) -> None:
    _clear(db_session)
    pending = _claim(db_session, ClaimStatus.PENDING_REVIEW, created=datetime(2026, 6, 13, 20, 9))
    no_reporter = _claim(db_session, ClaimStatus.FAILED, fields=False)

    html = no_graph_client.get("/claims").text

    row = html[html.index(f"/claims/{pending}") :].split("</tr>")[0]
    assert f'<span class="sr-only">Claim </span>{short_id(pending)}</a>' in row
    assert '<time datetime="2026-06-13T20:09:00Z">13 Jun, 20:09</time>' in row
    assert f"<td>{FOUND[FieldName.REPORTER_NAME][0]}</td>" in row
    assert '<span class="status s-waiting">Waiting for review</span>' in row
    attention = len(FieldName) - len(FOUND)
    assert f'<td class="attention">{attention} fields</td>' in row
    other = html[html.index(f"/claims/{no_reporter}") :].split("</tr>")[0]
    assert '<td class="quiet">Not given</td>' in other
    assert "Extraction failed: there are no fields to review" in other
    assert '<td class="quiet">No fields</td>' in other
    assert "Received (UTC)" in html


def test_the_reporter_is_the_current_value_after_a_correction(db_session: Session) -> None:
    _clear(db_session)
    claim_id = make_pending_claim(db_session)
    approve_claim(
        db_session, claim_id, "Dana", {FieldName.REPORTER_NAME: "Ana R. Ruiz"}, seen_version=1
    )
    [row] = read_queue(db_session).needs_action
    assert row.reporter_name == "Ana R. Ruiz"
    assert row.status is ClaimStatus.APPROVED


def test_attention_counts_every_field_whose_evidence_is_not_found(db_session: Session) -> None:
    _clear(db_session)
    claim_id = make_pending_claim(db_session)
    db_session.execute(
        update(ExtractedField)
        .where(
            ExtractedField.claim_id == claim_id,
            ExtractedField.field_name == FieldName.VEHICLE_YEAR.value,
        )
        .values(evidence_status="conflicting")
    )
    [row] = read_queue(db_session).needs_action
    assert row.attention == len(FieldName) - len(FOUND)


def test_empty_tables_have_their_own_message(
    no_graph_client: TestClient, db_session: Session
) -> None:
    _clear(db_session)
    html = no_graph_client.get("/claims").text
    assert "Nothing needs action." in html
    assert "No closed claims yet." in html
    assert re.search(r'Needs action <span class="count">0</span>', html)
    assert re.search(r'Closed <span class="count">0</span>', html)
    assert "<table" not in html


def test_the_home_page_redirects_to_the_queue(no_graph_client: TestClient) -> None:
    response = no_graph_client.get("/", follow_redirects=False)
    assert response.status_code == 302
    assert response.headers["location"] == "/claims"


# --- updated_at moves on every status change (AC-1, AC-4) -------------------------

OLD = datetime(2000, 1, 1, tzinfo=UTC)


def _age(session: Session, claim_id: uuid.UUID) -> None:
    session.execute(update(Claim).where(Claim.id == claim_id).values(updated_at=OLD))
    session.flush()


def test_approve_save_and_reject_each_move_updated_at(
    db_session: Session, sessions: sessionmaker[Session]
) -> None:
    approved = make_pending_claim(db_session)
    _age(db_session, approved)
    approve_claim(db_session, approved, "Dana", {}, seen_version=1)
    db_session.flush()
    assert claim_row(db_session, approved).updated_at > OLD

    _age(db_session, approved)
    db_session.commit()  # releases the savepoint, so the save's session sees it
    save_approved(sessions, PostgresClaimsSystem(), approved)
    row = claim_row(db_session, approved)
    assert row.status is ClaimStatus.SAVED
    assert row.updated_at > OLD

    rejected = make_pending_claim(db_session)
    _age(db_session, rejected)
    reject_claim(db_session, rejected, "Dana", seen_version=1)
    db_session.flush()
    assert claim_row(db_session, rejected).updated_at > OLD
