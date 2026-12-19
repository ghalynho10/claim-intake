"""Storing, reading and showing model evidence states and not proven fields
(spec 0011, AC-15 to AC-20).

Real Postgres, the real claim read and the real review page.
"""

import importlib.util
import json
import re
import uuid
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select, text
from sqlalchemy.orm import Session

from claim_intake.db.claims import FieldResult, create_claim, read_claim, save_fields
from claim_intake.db.models import Citation, ClaimDecision, Document, ExtractedField
from claim_intake.db.review import approve_claim
from claim_intake.db.states import (
    DocumentKind,
    EvidenceStatus,
    ReviewStatus,
    UnprovenReason,
    ValueOrigin,
)
from claim_intake.fields import FieldName
from claim_intake.graph.extract import FINISHED_KEYS
from claim_intake.llm.client import ModelCallError
from claim_intake.llm.fake import scripted_reply, state_line
from claim_intake.ui.pages import EVIDENCE_TEXT, UNPROVEN_TEXT
from conftest import ChainFactory, IntakeFactory, LogCollector, Violates
from intake_helpers import dev_packet, packet_body, packet_lines
from page_parser import Page

MIGRATION = Path(__file__).resolve().parent.parent / "migrations" / "versions"
REASON_CHECK = "ck_extracted_field_unproven_reason"
ONLY_ABSENT_CHECK = "ck_extracted_field_unproven_only_absent"
MAKE = FieldName.VEHICLE_MAKE

_INSERT = text(
    "INSERT INTO extracted_field "
    "(claim_id, field_name, proposed_value, value, evidence_status, value_origin, "
    "review_status, unproven_reason) "
    "VALUES (:claim_id, 'f', :value, :value, :status, 'model_proposed', 'pending', :reason)"
)


def _migration_0004() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "migration_0004", MIGRATION / "0004_unproven_reason.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _insert(session: Session, claim_id: uuid.UUID, status: str, reason: str | None) -> None:
    value = "v" if status == "found" else None
    session.execute(
        _INSERT, {"claim_id": claim_id, "value": value, "status": status, "reason": reason}
    )


# --- AC-17: the column and its two CHECKs ------------------------------------------


def test_the_reason_enum_migration_0004_and_the_catalog_agree(engine: Engine) -> None:
    # covers: spec 0011 AC-17 (the seven words, both pinned CHECK names)
    migration = _migration_0004()
    words = [reason.value for reason in UnprovenReason]
    assert len(words) == 7
    assert list(migration.VALUES) == words
    assert migration.REASON_CHECK == REASON_CHECK
    assert migration.ONLY_ABSENT_CHECK == ONLY_ABSENT_CHECK
    with engine.connect() as conn:
        definitions = dict(
            conn.execute(
                text(
                    "SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conname IN (:a, :b)"
                ),
                {"a": REASON_CHECK, "b": ONLY_ABSENT_CHECK},
            ).all()
        )
        nullable = conn.execute(
            text(
                "SELECT is_nullable FROM information_schema.columns "
                "WHERE table_name = 'extracted_field' AND column_name = 'unproven_reason'"
            )
        ).scalar_one()
    assert set(definitions) == {REASON_CHECK, ONLY_ABSENT_CHECK}
    assert re.findall(r"'([a-z_]+)'::", definitions[REASON_CHECK]) == words
    assert nullable == "YES"


@pytest.mark.parametrize("reason", list(UnprovenReason))
def test_an_absent_row_takes_any_of_the_seven_reasons(
    db_session: Session, claim_chain: ChainFactory, reason: UnprovenReason
) -> None:
    _insert(db_session, claim_chain().claim.id, "absent", reason.value)
    db_session.flush()


@pytest.mark.parametrize("status", [s.value for s in EvidenceStatus if s != "absent"])
def test_the_database_refuses_a_reason_on_a_row_that_is_not_absent(
    db_session: Session, claim_chain: ChainFactory, violates: Violates, status: str
) -> None:
    # covers: spec 0011 AC-17 (a reason only on an absent row)
    claim_id = claim_chain().claim.id
    with violates(ONLY_ABSENT_CHECK):
        _insert(db_session, claim_id, status, UnprovenReason.UNCITED_VALUE.value)


def test_the_database_refuses_a_word_outside_the_seven(
    db_session: Session, claim_chain: ChainFactory, violates: Violates
) -> None:
    # covers: spec 0011 AC-17 (the reason CHECK)
    claim_id = claim_chain().claim.id
    with violates(REASON_CHECK):
        _insert(db_session, claim_id, "absent", "empty_value")


# --- AC-16 and AC-19: save and read the reason ---------------------------------------


def _save(session: Session, results: dict[FieldName, FieldResult]) -> uuid.UUID:
    units = ["I drive a Kia.", "Policy number: P-1"]
    claim_id = create_claim(
        session, kind=DocumentKind.EMAIL, text="\n".join(units), source_ref=None, units=units
    )
    document_id = session.execute(
        select(Document.id).where(Document.claim_id == claim_id)
    ).scalar_one()
    rows = [results.get(name, FieldResult(name, None, [])) for name in FieldName]
    save_fields(session, claim_id, document_id, rows, len(units))
    session.flush()
    return claim_id


def test_save_fields_writes_the_reason_on_an_unproven_row_only(db_session: Session) -> None:
    # covers: spec 0011 AC-16
    claim_id = _save(
        db_session,
        {
            MAKE: FieldResult(MAKE, None, [], unproven=UnprovenReason.UNCITED_VALUE),
            FieldName.POLICY_NUMBER: FieldResult(FieldName.POLICY_NUMBER, "P-1", [(1, 2)]),
        },
    )
    rows = {
        FieldName(row.field_name): row
        for row in db_session.execute(
            select(ExtractedField).where(ExtractedField.claim_id == claim_id)
        ).scalars()
    }
    assert rows[MAKE].evidence_status is EvidenceStatus.ABSENT
    assert rows[MAKE].unproven_reason is UnprovenReason.UNCITED_VALUE
    assert rows[MAKE].proposed_value is None and rows[MAKE].value is None
    assert rows[FieldName.POLICY_NUMBER].unproven_reason is None
    plain = [name for name in FieldName if name not in (MAKE, FieldName.POLICY_NUMBER)]
    assert all(rows[name].unproven_reason is None for name in plain)

    view = {field.name: field for field in read_claim(db_session, claim_id).fields}
    assert view[MAKE].unproven_reason is UnprovenReason.UNCITED_VALUE
    assert view[FieldName.POLICY_NUMBER].unproven_reason is None


def test_save_fields_refuses_a_reason_on_a_found_result(db_session: Session) -> None:
    result = FieldResult(MAKE, "Kia", [(0, 1)], unproven=UnprovenReason.UNCITED_VALUE)
    with pytest.raises(ValueError, match="no unproven reason"):
        _save(db_session, {MAKE: result})


# --- The thin thread: an uncited value from the reply to the screen ------------------


def test_an_uncited_value_reaches_the_claim_read_and_the_screen_as_not_proven(
    intake: IntakeFactory, db_session: Session
) -> None:
    # covers: spec 0011 AC-8, AC-16, AC-19, AC-20 (end to end, fake reply)
    packet = dev_packet(0)
    lines = [
        replace(line, cites=()) if line.name == MAKE.value else line
        for line in packet_lines(packet)
    ]
    assert next(line for line in lines if line.name == MAKE.value).value is not None
    app = intake(scripted_reply(lines))
    response = app.client.post("/api/claims", json=packet_body(packet))
    assert response.status_code == 201, response.text
    body = response.json()

    by_name = {field["name"]: field for field in body["fields"]}
    assert all("unproven_reason" in field for field in body["fields"])
    assert by_name[MAKE.value]["evidence_status"] == "absent"
    assert by_name[MAKE.value]["unproven_reason"] == "uncited_value"
    assert by_name[MAKE.value]["value"] is None
    others = [field for name, field in by_name.items() if name != MAKE.value]
    assert all(field["unproven_reason"] is None for field in others)

    page = Page(app.client.get(f"/claims/{body['id']}").text)
    assert page.text_by_id[f"f_{MAKE.value}-evidence"] == UNPROVEN_TEXT
    # pkt-001 leaves the policy number out: a plain absent row keeps its words.
    assert by_name["policy_number"]["unproven_reason"] is None
    assert page.text_by_id["f_policy_number-evidence"] == EVIDENCE_TEXT[EvidenceStatus.ABSENT]


@pytest.mark.parametrize("reason", list(UnprovenReason))
def test_every_reason_shows_the_one_not_proven_sentence(
    no_graph_client: TestClient, db_session: Session, reason: UnprovenReason
) -> None:
    # covers: spec 0011 AC-20 (whatever the reason) and AC-21's removal
    claim_id = _save(db_session, {MAKE: FieldResult(MAKE, None, [], unproven=reason)})
    page = Page(no_graph_client.get(f"/claims/{claim_id}").text)
    assert page.text_by_id[f"f_{MAKE.value}-evidence"] == UNPROVEN_TEXT
    assert page.text_by_id["f_policy_number-evidence"] == EVIDENCE_TEXT[EvidenceStatus.ABSENT]
    assert UNPROVEN_TEXT not in EVIDENCE_TEXT.values()


# --- AC-15: a state row and its citations --------------------------------------------

STATES = [EvidenceStatus.CONFLICTING, EvidenceStatus.AMBIGUOUS, EvidenceStatus.UNREADABLE]


def _rows(session: Session, claim_id: uuid.UUID) -> dict[FieldName, ExtractedField]:
    session.expire_all()
    return {
        FieldName(row.field_name): row
        for row in session.execute(
            select(ExtractedField).where(ExtractedField.claim_id == claim_id)
        ).scalars()
    }


@pytest.mark.parametrize("state", STATES)
def test_save_fields_stores_a_state_with_one_citation_row_per_span(
    db_session: Session, state: EvidenceStatus
) -> None:
    # covers: spec 0011 AC-15
    claim_id = _save(db_session, {MAKE: FieldResult(MAKE, None, [(1, 2), (0, 1)], state=state)})
    row = _rows(db_session, claim_id)[MAKE]
    assert row.evidence_status is state
    assert (row.proposed_value, row.value, row.unproven_reason) == (None, None, None)
    assert row.value_origin is ValueOrigin.MODEL_PROPOSED
    assert row.review_status is ReviewStatus.PENDING
    cites = db_session.execute(
        select(Citation.start_position, Citation.end_position)
        .where(Citation.field_id == row.id)
        .order_by(Citation.start_position)
    ).all()
    assert [tuple(c) for c in cites] == [(0, 1), (1, 2)]

    view = {f.name: f for f in read_claim(db_session, claim_id).fields}[MAKE]
    assert view.evidence_status is state
    assert [(c.start_position, c.end_position) for c in view.citations] == [(0, 1), (1, 2)]


def test_no_database_rule_ties_citations_to_found_rows(engine: Engine) -> None:
    """AC-15: "absent has no citation" lives in code (spec 0004), never in the
    database, so a state row's citations need no constraint change."""
    with engine.connect() as conn:
        checks = set(
            conn.execute(
                text(
                    "SELECT con.conname FROM pg_constraint con "
                    "JOIN pg_class c ON c.oid = con.conrelid "
                    "WHERE c.relname IN ('citation', 'extracted_field') AND con.contype = 'c'"
                )
            ).scalars()
        )
        # Every CHECK on the two tables, by name: none reads the citation rows.
        assert checks == {
            "ck_extracted_field_evidence_status",
            "ck_extracted_field_value_origin",
            "ck_extracted_field_review_status",
            "ck_extracted_field_found_has_value",
            REASON_CHECK,
            ONLY_ABSENT_CHECK,
            "ck_citation_start_min",
            "ck_citation_range",
        }
        triggers = conn.execute(
            text(
                "SELECT count(*) FROM pg_trigger t JOIN pg_class c ON c.oid = t.tgrelid "
                "WHERE c.relname IN ('citation', 'extracted_field') AND NOT t.tgisinternal"
            )
        ).scalar_one()
    assert triggers == 0


@pytest.mark.parametrize(
    "result",
    [
        FieldResult(MAKE, None, [], state=EvidenceStatus.AMBIGUOUS),
        FieldResult(MAKE, "Kia", [(0, 1)], state=EvidenceStatus.AMBIGUOUS),
        FieldResult(
            MAKE,
            None,
            [(0, 1)],
            state=EvidenceStatus.AMBIGUOUS,
            unproven=UnprovenReason.UNCITED_VALUE,
        ),
        FieldResult(MAKE, None, [(0, 1)], state=EvidenceStatus.FOUND),
    ],
)
def test_save_fields_refuses_a_state_that_breaks_the_invariants(
    db_session: Session, result: FieldResult
) -> None:
    with pytest.raises(ValueError):
        _save(db_session, {MAKE: result})


def test_a_cited_conflicting_answer_reaches_the_claim_read_with_its_lines(
    intake: IntakeFactory,
) -> None:
    # covers: spec 0011 AC-1, AC-15 (end to end, fake reply)
    packet = dev_packet(0)
    lines = packet_lines(packet)
    date = next(line for line in lines if line.name == FieldName.LOSS_DATE.value)
    other = next(line for line in lines if line.name == FieldName.REPORTER_NAME.value)
    cites = [*date.cites, *other.cites]
    assert len({c.start for c in cites}) >= 2
    lines = [
        state_line(line.name, EvidenceStatus.CONFLICTING, cites)
        if line.name == FieldName.LOSS_DATE.value
        else line
        for line in lines
    ]
    body = intake(scripted_reply(lines)).client.post("/api/claims", json=packet_body(packet)).json()
    field = next(f for f in body["fields"] if f["name"] == FieldName.LOSS_DATE.value)
    assert field["evidence_status"] == "conflicting"
    assert field["value"] is None and field["unproven_reason"] is None
    assert sorted(c["start_position"] for c in field["citations"]) == sorted(
        {c.start for c in cites}
    )


# --- AC-18: approving a state row is approving an absent row -------------------------


@pytest.mark.parametrize("state", STATES)
def test_approving_a_state_row_matches_approving_an_absent_row(
    db_session: Session, state: EvidenceStatus
) -> None:
    # covers: spec 0011 AC-18 (payload, hash, review status, value origin)
    shared = {FieldName.POLICY_NUMBER: FieldResult(FieldName.POLICY_NUMBER, "P-1", [(1, 2)])}
    with_state = _save(db_session, {**shared, MAKE: FieldResult(MAKE, None, [(0, 1)], state=state)})
    with_absent = _save(db_session, shared)

    decided = {}
    for claim_id in (with_state, with_absent):
        approval = approve_claim(db_session, claim_id, "Dana", {}, seen_version=1)
        decision = db_session.get_one(ClaimDecision, approval.decision_id)
        row = _rows(db_session, claim_id)[MAKE]
        decided[claim_id] = (
            decision.payload,
            decision.payload_hash,
            row.review_status,
            row.value_origin,
            row.value,
        )
    assert decided[with_state] == decided[with_absent]
    assert decided[with_state][2] is ReviewStatus.APPROVED
    assert decided[with_state][3] is ValueOrigin.MODEL_PROPOSED


# --- AC-25: the finished event's counts and the new drop reasons ----------------------


def test_the_finished_event_counts_every_ending_and_sums_to_19(
    intake: IntakeFactory, extract_log: LogCollector
) -> None:
    # covers: spec 0011 AC-25 (an accepted attempt), and the new drop reasons
    packet = dev_packet(0)
    lines = packet_lines(packet)
    by_name = {line.name: line for line in lines}
    two = [*by_name["loss_date"].cites, *by_name["reporter_name"].cites]
    changed = {
        "loss_date": state_line("loss_date", EvidenceStatus.CONFLICTING, two),
        "loss_time": state_line("loss_time", EvidenceStatus.AMBIGUOUS, by_name["loss_time"].cites),
        "vehicle_make": state_line(
            "vehicle_make", EvidenceStatus.UNREADABLE, by_name["vehicle_make"].cites
        ),
        "vehicle_model": state_line(
            "vehicle_model", EvidenceStatus.CONFLICTING, by_name["vehicle_model"].cites[:1]
        ),
        "driver_name": replace(by_name["driver_name"], cites=()),
    }
    lines = [changed.get(line.name, line) for line in lines]
    body = intake(scripted_reply(lines)).client.post("/api/claims", json=packet_body(packet)).json()

    [finished] = extract_log.events("extraction.finished")
    data = finished.event_data
    assert list(data) == ["status", *FINISHED_KEYS]
    # pkt-001 finds 15 and leaves 4 out; 3 named states, 2 dropped answers.
    assert data == {
        "status": "pending_review",
        "found": 10,
        "absent_plain": 4,
        "unreadable": 1,
        "conflicting": 1,
        "ambiguous": 1,
        "unproven": 2,
    }
    assert sum(data[key] for key in FINISHED_KEYS) == 19
    dropped = [r.event_data for r in extract_log.events("citation.dropped")]
    assert {"field": "vehicle_model", "reason": "state_without_citation"} in dropped
    assert {"field": "driver_name", "reason": "uncited_value"} in dropped
    # Counts and names only: no claim text or value reaches the log.
    values = {line.value for line in packet_lines(packet) if line.value}
    logged = json.dumps([finished.event_data, *dropped])
    assert not any(value in logged for value in values if len(value) >= 4)
    assert body["status"] == "pending_review"


def test_the_failed_event_carries_the_same_keys_at_zero(
    intake: IntakeFactory, extract_log: LogCollector
) -> None:
    # covers: spec 0011 AC-25 (the failed claim event)
    packet = dev_packet(0)
    body = (
        intake(ModelCallError("APIConnectionError"))
        .client.post("/api/claims", json=packet_body(packet))
        .json()
    )
    assert body["status"] == "failed"
    [finished] = extract_log.events("extraction.finished")
    assert finished.event_data == {"status": "failed", **dict.fromkeys(FINISHED_KEYS, 0)}
