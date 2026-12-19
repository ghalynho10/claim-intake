"""Storing, reading and showing model evidence states and not proven fields
(spec 0011, AC-15 to AC-20).

Real Postgres, the real claim read and the real review page.
"""

import importlib.util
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
from claim_intake.db.models import Document, ExtractedField
from claim_intake.db.states import DocumentKind, EvidenceStatus, UnprovenReason
from claim_intake.fields import FieldName
from claim_intake.llm.fake import scripted_reply
from claim_intake.ui.pages import EVIDENCE_TEXT, UNPROVEN_TEXT
from conftest import ChainFactory, IntakeFactory, Violates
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
