"""`POST /api/claims` end to end with the fake model client and real Postgres.

Covers the happy path on pkt-001 (AC-1, AC-2) and the review pause (AC-7).
"""

import uuid
from dataclasses import replace
from typing import Any

from langgraph.types import Command
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from claim_intake.db.models import Document, EvidenceUnit, ExtractedField
from claim_intake.fields import FieldName
from claim_intake.graph.flow import thread_config
from claim_intake.llm.fake import ScriptedLine, scripted_reply
from claim_intake.units import split_units
from conftest import Intake, IntakeFactory, LogCollector
from intake_helpers import dev_packet, expected_positions, packet_body, packet_lines

PKT_001_ABSENT = {
    FieldName.POLICY_NUMBER,
    FieldName.VEHICLE_YEAR,
    FieldName.OTHER_PARTY_VEHICLE,
    FieldName.POLICE_REPORT_NUMBER,
}


def _post_pkt_001(intake: IntakeFactory) -> tuple[uuid.UUID, dict[str, Any], Intake]:
    packet = dev_packet(0)
    app = intake(scripted_reply(packet_lines(packet)))
    response = app.client.post("/api/claims", json=packet_body(packet))
    assert response.status_code == 201, response.text
    body = response.json()
    return uuid.UUID(body["id"]), body, app


def test_pkt_001_gives_a_pending_claim_with_cited_fields(
    intake: IntakeFactory, db_session: Session
) -> None:
    packet = dev_packet(0)
    claim_id, body, app = _post_pkt_001(intake)
    text = packet_body(packet)["text"]

    assert body["status"] == "pending_review"
    assert body["version"] == 1
    fields = body["fields"]
    assert [f["name"] for f in fields] == [f.value for f in FieldName]

    # AC-1: the document as received, one unit per non blank line, 19 field rows.
    document = db_session.execute(
        select(Document).where(Document.claim_id == claim_id)
    ).scalar_one()
    assert document.text == text
    assert document.kind.value == "email"
    assert document.source_ref == "pkt-001/doc-1"
    units = (
        db_session.execute(
            select(EvidenceUnit.text)
            .where(EvidenceUnit.document_id == document.id)
            .order_by(EvidenceUnit.position)
        )
        .scalars()
        .all()
    )
    assert (
        list(units) == split_units(text) == [ln for ln in packet.documents[0].lines if ln.strip()]
    )
    count = db_session.execute(
        select(func.count()).where(ExtractedField.claim_id == claim_id)
    ).scalar_one()
    assert count == 19

    # AC-2: found fields hold a value and a citation on an expected unit; the rest
    # are absent with nothing.
    expected = expected_positions(packet)
    scripted = {line.name: line.value for line in packet_lines(packet)}
    for field in fields:
        name = FieldName(field["name"])
        if name in PKT_001_ABSENT:
            assert field == {
                "name": name.value,
                "evidence_status": "absent",
                "value": None,
                "unproven_reason": None,
                "citations": [],
            }
            continue
        assert field["evidence_status"] == "found"
        assert field["value"] == scripted[name.value]
        assert field["citations"]
        for cite in field["citations"]:
            assert cite["start_position"] in expected[name]
            assert cite["end_position"] == cite["start_position"] + 1
            assert cite["document_id"] == str(document.id)
            assert cite["text"] == units[cite["start_position"]]

    assert app.fake.calls == 1
    assert app.fake.received == [split_units(text)]


def test_relationship_comes_back_as_the_choice_word(intake: IntakeFactory) -> None:
    _, body, _ = _post_pkt_001(intake)
    relationship = next(f for f in body["fields"] if f["name"] == "reporter_relationship")
    assert relationship["value"] == "child"


def test_claim_is_paused_in_review_under_its_id(intake: IntakeFactory) -> None:
    claim_id, _, app = _post_pkt_001(intake)
    state = app.graph.get_state(thread_config(claim_id))
    assert state.next == ("review",)
    assert [i.value for i in state.interrupts] == [{"claim_id": str(claim_id)}]
    assert state.values == {"claim_id": str(claim_id)}


def test_resume_makes_no_model_call_and_ends(intake: IntakeFactory) -> None:
    claim_id, _, app = _post_pkt_001(intake)
    app.graph.invoke(Command(resume={"approved": True}), thread_config(claim_id))
    assert app.fake.calls == 1
    state = app.graph.get_state(thread_config(claim_id))
    assert state.next == ()
    assert state.interrupts == ()


def test_second_invoke_on_a_claim_past_extracting_makes_no_call(intake: IntakeFactory) -> None:
    claim_id, _, app = _post_pkt_001(intake)
    app.graph.invoke({"claim_id": str(claim_id)}, thread_config(claim_id), durability="sync")
    assert app.fake.calls == 1


def test_a_node_log_line_carries_the_claim_id(
    intake: IntakeFactory, extract_log: LogCollector
) -> None:
    """The node runs on a LangGraph worker thread; the claim id context must follow it."""
    claim_id, _, _ = _post_pkt_001(intake)
    finished = extract_log.events("extraction.finished")
    assert len(finished) == 1
    assert getattr(finished[0], "claim_id", None) == str(claim_id)
    assert finished[0].event_data == {
        "status": "pending_review",
        "found": 15,
        "absent_plain": 4,
        "unreadable": 0,
        "conflicting": 0,
        "ambiguous": 0,
        "unproven": 0,
    }


def test_every_extraction_log_line_carries_the_request_and_claim_ids(
    intake: IntakeFactory, extract_log: LogCollector
) -> None:
    """The request id the caller sent follows the work into the graph's thread,
    on every line, drops included."""
    packet = dev_packet(0)
    lines = [
        replace(line, value="mother") if line.name == "reporter_relationship" else line
        for line in packet_lines(packet)
    ]
    app = intake(scripted_reply(lines))
    response = app.client.post(
        "/api/claims", json=packet_body(packet), headers={"X-Request-ID": "req-intake-1"}
    )
    assert response.headers["X-Request-ID"] == "req-intake-1"
    claim_id = response.json()["id"]

    names = {r.getMessage() for r in extract_log.records}
    assert {"extraction.attempt", "citation.dropped", "extraction.finished"} <= names
    for record in extract_log.records:
        assert getattr(record, "request_id", None) == "req-intake-1", record.getMessage()
        assert getattr(record, "claim_id", None) == claim_id, record.getMessage()


def test_the_document_is_stored_exactly_as_received(
    intake: IntakeFactory, db_session: Session
) -> None:
    """Value sourcing: kind, text and source_ref byte for byte; units count only
    non blank lines and keep their spaces, with no carriage return."""
    text = "Claim form  \r\n\r\nInsured: Kim Lee \r\n   \r\n\tVehicle: Kia\r\n"
    source_ref = "upload/7  "
    app = intake(scripted_reply([ScriptedLine(f.value, None) for f in FieldName]))
    response = app.client.post(
        "/api/claims", json={"text": text, "kind": "form", "source_ref": source_ref}
    )
    assert response.status_code == 201, response.text
    claim_id = uuid.UUID(response.json()["id"])

    document = db_session.execute(
        select(Document).where(Document.claim_id == claim_id)
    ).scalar_one()
    assert (document.kind.value, document.text, document.source_ref) == ("form", text, source_ref)
    assert document.claim_version == 1
    units = db_session.execute(
        select(EvidenceUnit.position, EvidenceUnit.text)
        .where(EvidenceUnit.document_id == document.id)
        .order_by(EvidenceUnit.position)
    ).all()
    assert [tuple(u) for u in units] == [
        (0, "Claim form  "),
        (1, "Insured: Kim Lee "),
        (2, "\tVehicle: Kia"),
    ]
    assert app.fake.received == [["Claim form  ", "Insured: Kim Lee ", "\tVehicle: Kia"]]
