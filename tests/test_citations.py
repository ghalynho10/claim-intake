"""Citation checks and value rules (spec 0004, AC-2 and AC-3).

The pure checks run on plain JSON; the mapping and log tests go through
`POST /api/claims` with the fake model client and real Postgres.
"""

import json
import uuid
from dataclasses import replace

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, sessionmaker

from claim_intake.db.claims import (
    ClaimNotExtracting,
    FieldResult,
    create_claim,
    fail_if_extracting,
    load_extraction_input,
    read_claim,
    save_fields,
)
from claim_intake.db.models import Citation, Claim, Document, ExtractedField
from claim_intake.db.states import (
    ClaimStatus,
    DocumentKind,
    EvidenceStatus,
    ReviewStatus,
    UnprovenReason,
    ValueOrigin,
)
from claim_intake.fields import FieldName
from claim_intake.llm.client import JsonObject
from claim_intake.llm.fake import Cite, ScriptedLine, scripted_reply
from claim_intake.llm.parse import Drop, ParsedField, Span, check_citation, parse_reply
from claim_intake.logging import JsonFormatter
from claim_intake.units import split_units
from conftest import IntakeFactory, LogCollector
from intake_helpers import dev_packet, packet_body, packet_lines

# Every unit names the make the tests cite, so a cited "Kia" passes the
# containment check (spec 0008) and these tests stay about citations.
UNITS = [f"Line {i} of the Kia document." for i in range(10)]


def _one(name: FieldName, value: str, *cites: Cite) -> tuple[ParsedField, tuple[Drop, ...]]:
    """Parse a reply where only `name` has a value; every other field is absent."""
    lines = [
        ScriptedLine(f.value, value, cites) if f == name else ScriptedLine(f.value, None)
        for f in FieldName
    ]
    parsed = parse_reply(scripted_reply(lines).raw, UNITS)
    return next(f for f in parsed.fields if f.name == name), parsed.drops


MAKE = FieldName.VEHICLE_MAKE


@pytest.mark.parametrize(
    ("cite", "reason"),
    [
        (Cite(3, 4, UNITS[3], type="char_location"), "wrong_type"),
        (Cite(3, 4, UNITS[3], document_index=1), "wrong_document"),
        (Cite(3, 4, UNITS[3], document_index=True), "wrong_document"),
        (Cite(9, 11, UNITS[9]), "bad_range"),
        (Cite(3, 3, ""), "bad_range"),
        (Cite(-1, 1, UNITS[0]), "bad_range"),
        (Cite(3, 4, UNITS[4]), "text_mismatch"),
    ],
)
def test_a_failed_check_drops_the_citation_with_its_reason(cite: Cite, reason: str) -> None:
    # covers: spec 0011 AC-11 (every citation failed: not proven, one field drop)
    field, drops = _one(MAKE, "Kia", cite)
    assert field == ParsedField(MAKE, unproven=UnprovenReason.ALL_CITATIONS_DROPPED)
    assert drops == (Drop(MAKE, reason), Drop(MAKE, "all_citations_dropped"))


def test_checks_run_in_spec_order() -> None:
    """A citation wrong in every way reports only the first check it fails."""
    cite = Cite(9, 3, "nothing like it", document_index=2, type="char_location")
    assert check_citation(cite.to_json(), UNITS) == "wrong_type"
    cite = replace(cite, type="content_block_location")
    assert check_citation(cite.to_json(), UNITS) == "wrong_document"
    cite = replace(cite, document_index=0)
    assert check_citation(cite.to_json(), UNITS) == "bad_range"
    cite = replace(cite, start=2)
    assert check_citation(cite.to_json(), UNITS) == "text_mismatch"


@pytest.mark.parametrize(
    "patch",
    [
        {"start_block_index": "3"},
        {"end_block_index": None},
        {"start_block_index": 3.0},
    ],
)
def test_block_indexes_must_be_whole_numbers(patch: JsonObject) -> None:
    cite = Cite(3, 4, UNITS[3]).to_json() | patch
    assert check_citation(cite, UNITS) == "bad_range"


def test_missing_cited_text_is_a_mismatch() -> None:
    cite = Cite(3, 4, UNITS[3]).to_json()
    del cite["cited_text"]
    assert check_citation(cite, UNITS) == "text_mismatch"


def test_a_bad_citation_beside_a_good_one_leaves_the_field_found() -> None:
    field, drops = _one(MAKE, "Kia", Cite(3, 4, "wrong"), Cite(5, 6, UNITS[5]))
    assert field == ParsedField(MAKE, "Kia", (Span(5, 6),))
    assert drops == (Drop(MAKE, "text_mismatch"),)


def test_a_whitespace_only_difference_is_kept() -> None:
    field, drops = _one(MAKE, "Kia", Cite(3, 4, "  Line 3 of\tthe Kia\ndocument. "))
    assert field.citations == (Span(3, 4),)
    assert drops == ()


@pytest.mark.parametrize("join", ["\n", " ", ""])
def test_a_multi_block_range_matches_however_the_api_joins_it(join: str) -> None:
    field, drops = _one(MAKE, "Kia", Cite(3, 5, join.join(UNITS[3:5])))
    assert field.citations == (Span(3, 5),)
    assert drops == ()


def test_repeated_citations_are_kept_once_and_ordered() -> None:
    field, _ = _one(
        MAKE,
        "Kia",
        Cite(5, 6, UNITS[5]),
        Cite(3, 5, "\n".join(UNITS[3:5])),
        Cite(3, 4, UNITS[3]),
        Cite(5, 6, UNITS[5]),
    )
    assert field.citations == (Span(3, 4), Span(3, 5), Span(5, 6))


@pytest.mark.parametrize(
    ("name", "written", "stored"),
    [
        (FieldName.REPORTER_RELATIONSHIP, "Child", "child"),
        (FieldName.REPORTER_RELATIONSHIP, "SELF", "self"),
        (FieldName.INJURIES_REPORTED, "Yes", "yes"),
        (FieldName.POLICE_REPORT_FILED, "no", "no"),
        (FieldName.VEHICLE_MAKE, "KIA", "KIA"),
    ],
)
def test_choice_values_are_lowercased_and_others_kept_as_written(
    name: FieldName, written: str, stored: str
) -> None:
    field, _ = _one(name, written, Cite(3, 4, UNITS[3]))
    assert field.value == stored


@pytest.mark.parametrize(
    ("name", "written"),
    [
        (FieldName.REPORTER_RELATIONSHIP, "mother"),
        (FieldName.REPORTER_RELATIONSHIP, "the policyholder's child"),
        (FieldName.INJURIES_REPORTED, "none"),
        (FieldName.POLICE_REPORT_FILED, "true"),
    ],
)
def test_a_choice_value_outside_its_list_is_absent(name: FieldName, written: str) -> None:
    # covers: spec 0011 AC-10
    field, drops = _one(name, written, Cite(3, 4, UNITS[3]))
    assert field == ParsedField(name, unproven=UnprovenReason.NOT_ALLOWED_VALUE)
    assert drops == (Drop(name, "not_allowed_value"),)


# --- the storage guard (db.claims.save_fields) -------------------------------
#
# The database checks only a citation's start, so `save_fields` is the last
# line against a range past the document or a short field list.


def _new_claim(sessions: sessionmaker[Session], units: list[str]) -> tuple[uuid.UUID, uuid.UUID]:
    with sessions.begin() as session:
        claim_id = create_claim(
            session, kind=DocumentKind.EMAIL, text="\n".join(units), source_ref=None, units=units
        )
        document_id = load_extraction_input(session, claim_id).document_id
    return claim_id, document_id


def _results(**found: FieldResult) -> list[FieldResult]:
    return [found.get(f.value, FieldResult(f, None, [])) for f in FieldName]


def _status(sessions: sessionmaker[Session], claim_id: uuid.UUID) -> ClaimStatus:
    with sessions() as session:
        return read_claim(session, claim_id).status


@pytest.mark.parametrize("end", [4, 5])
def test_a_range_past_the_document_is_never_stored(
    sessions: sessionmaker[Session], end: int
) -> None:
    claim_id, document_id = _new_claim(sessions, UNITS[:3])
    results = _results(vehicle_make=FieldResult(MAKE, "Kia", [(2, end)]))
    with pytest.raises(ValueError, match="outside the document"), sessions.begin() as session:
        save_fields(session, claim_id, document_id, results, unit_count=3)
    # The whole write rolled back: no field rows and the claim still extracting.
    assert _status(sessions, claim_id) is ClaimStatus.EXTRACTING
    with sessions() as session:
        assert read_claim(session, claim_id).fields == []


@pytest.mark.parametrize(
    "names",
    [
        list(FieldName)[:-1],
        [*FieldName, FieldName.VEHICLE_MAKE],
        [*list(FieldName)[:-1], FieldName.VEHICLE_MAKE],
    ],
)
def test_save_fields_needs_exactly_one_result_per_field(
    sessions: sessionmaker[Session], names: list[FieldName]
) -> None:
    claim_id, document_id = _new_claim(sessions, UNITS[:3])
    results = [FieldResult(name, None, []) for name in names]
    with pytest.raises(ValueError, match="one result per field"), sessions.begin() as session:
        save_fields(session, claim_id, document_id, results, unit_count=3)
    assert _status(sessions, claim_id) is ClaimStatus.EXTRACTING


def test_a_value_without_a_range_is_stored_absent_with_nothing(
    sessions: sessionmaker[Session],
) -> None:
    """AC-2 at the storage layer: no citation means no value either."""
    claim_id, document_id = _new_claim(sessions, UNITS[:3])
    results = _results(
        vehicle_make=FieldResult(MAKE, "Kia", []),
        vehicle_model=FieldResult(FieldName.VEHICLE_MODEL, "Optima", [(1, 2), (1, 2), (0, 1)]),
    )
    with sessions.begin() as session:
        save_fields(session, claim_id, document_id, results, unit_count=3)

    with sessions() as session:
        view = read_claim(session, claim_id)
        rows = {
            row.field_name: row
            for row in session.execute(
                select(ExtractedField).where(ExtractedField.claim_id == claim_id)
            ).scalars()
        }
    assert view.status is ClaimStatus.PENDING_REVIEW
    make = rows[MAKE.value]
    assert (make.evidence_status, make.value, make.proposed_value) == (
        EvidenceStatus.ABSENT,
        None,
        None,
    )
    by_name = {f.name: f for f in view.fields}
    assert by_name[MAKE].citations == []
    # A repeated range is stored once, in order.
    model = by_name[FieldName.VEHICLE_MODEL]
    assert [(c.start_position, c.end_position) for c in model.citations] == [(0, 1), (1, 2)]
    assert rows[FieldName.VEHICLE_MODEL.value].proposed_value == "Optima"
    assert {(r.value_origin, r.review_status) for r in rows.values()} == {
        (ValueOrigin.MODEL_PROPOSED, ReviewStatus.PENDING)
    }


def test_saving_fields_never_moves_a_claim_out_of_failed(
    sessions: sessionmaker[Session],
) -> None:
    """The move to review is conditional on `extracting`, like the failure
    update, and a failed claim never gains field rows."""
    claim_id, document_id = _new_claim(sessions, UNITS[:3])
    with sessions.begin() as session:
        assert fail_if_extracting(session, claim_id) is True
        assert fail_if_extracting(session, claim_id) is False
    results = _results(vehicle_make=FieldResult(MAKE, "Kia", [(0, 1)]))
    with pytest.raises(ClaimNotExtracting), sessions.begin() as session:
        save_fields(session, claim_id, document_id, results, unit_count=3)
    assert _status(sessions, claim_id) is ClaimStatus.FAILED
    assert _field_rows(sessions, claim_id) == 0


def _field_rows(sessions: sessionmaker[Session], claim_id: uuid.UUID) -> int:
    with sessions() as session:
        return session.execute(
            select(func.count())
            .select_from(ExtractedField)
            .where(ExtractedField.claim_id == claim_id)
        ).scalar_one()


@pytest.mark.parametrize("status", [ClaimStatus.PENDING_REVIEW, ClaimStatus.FAILED])
def test_a_claim_not_extracting_gets_no_field_rows_or_citations(
    sessions: sessionmaker[Session], status: ClaimStatus
) -> None:
    """The status update matching no row rolls the whole write back."""
    claim_id, document_id = _new_claim(sessions, UNITS[:3])
    with sessions.begin() as session:
        session.execute(update(Claim).where(Claim.id == claim_id).values(status=status))
    results = _results(vehicle_make=FieldResult(MAKE, "Kia", [(0, 1)]))
    with pytest.raises(ClaimNotExtracting), sessions.begin() as session:
        save_fields(session, claim_id, document_id, results, unit_count=3)
    assert _status(sessions, claim_id) is status
    assert _field_rows(sessions, claim_id) == 0
    with sessions() as session:
        cites = session.execute(
            select(func.count())
            .select_from(Citation)
            .join(ExtractedField, Citation.field_id == ExtractedField.id)
            .where(ExtractedField.claim_id == claim_id)
        ).scalar_one()
    assert cites == 0


# --- through the endpoint ----------------------------------------------------


def _pkt_001_with(**changed: ScriptedLine) -> tuple[list[ScriptedLine], list[str]]:
    packet = dev_packet(0)
    lines = [changed.get(line.name, line) for line in packet_lines(packet)]
    return lines, split_units(packet_body(packet)["text"])


def test_api_block_indexes_map_to_this_claims_document_and_units(
    intake: IntakeFactory, db_session: Session
) -> None:
    """The mapping test: `document_index` 0 is the claim's one document, and
    block indexes are unit positions, end excluded. A two unit range comes back
    as its unit texts joined with a newline; a repeat is stored once."""
    packet = dev_packet(0)
    base = {line.name: line for line in packet_lines(packet)}
    contact = base["reporter_contact"]
    [first] = contact.cites
    p = first.start
    units = split_units(packet_body(packet)["text"])
    wide = Cite(p, p + 2, units[p] + "\n" + units[p + 1])
    lines, _ = _pkt_001_with(reporter_contact=replace(contact, cites=[wide, first, first]))

    app = intake(scripted_reply(lines))
    body = app.client.post("/api/claims", json=packet_body(packet)).json()
    claim_id = uuid.UUID(body["id"])
    document_id = db_session.execute(
        select(Document.id).where(Document.claim_id == claim_id)
    ).scalar_one()

    field = next(f for f in body["fields"] if f["name"] == "reporter_contact")
    assert field["citations"] == [
        {
            "document_id": str(document_id),
            "start_position": p,
            "end_position": p + 1,
            "text": units[p],
        },
        {
            "document_id": str(document_id),
            "start_position": p,
            "end_position": p + 2,
            "text": units[p] + "\n" + units[p + 1],
        },
    ]


def test_each_drop_logs_one_event_with_field_and_reason_and_no_text(
    intake: IntakeFactory, extract_log: LogCollector
) -> None:
    packet = dev_packet(0)
    base = {line.name: line for line in packet_lines(packet)}
    make = base["vehicle_make"]
    moved = [replace(c, document_index=1) for c in make.cites]
    lines, units = _pkt_001_with(
        vehicle_make=replace(make, cites=moved),
        reporter_relationship=replace(base["reporter_relationship"], value="mother"),
    )

    app = intake(scripted_reply(lines))
    body = app.client.post("/api/claims", json=packet_body(packet)).json()
    claim_id = body["id"]
    by_name = {f["name"]: f for f in body["fields"]}
    assert by_name["vehicle_make"]["evidence_status"] == "absent"
    assert by_name["reporter_relationship"]["evidence_status"] == "absent"

    dropped = extract_log.events("citation.dropped")
    # Field order, as the parser walks `FieldName`.
    assert [r.event_data for r in dropped] == [
        {"field": "reporter_relationship", "reason": "not_allowed_value"},
        *({"field": "vehicle_make", "reason": "wrong_document"} for _ in moved),
        {"field": "vehicle_make", "reason": "all_citations_dropped"},
    ]
    formatter = JsonFormatter()
    for record in dropped:
        line = json.loads(formatter.format(record))
        assert line["claim_id"] == claim_id
        text = json.dumps(line)
        assert "mother" not in text
        assert not any(unit in text for unit in units if len(unit) >= 8)


def test_a_cited_absent_line_logs_each_dropped_citation_without_text(
    intake: IntakeFactory, extract_log: LogCollector
) -> None:
    """AC-3 covers citations on a line that gives no value, not only failed checks."""
    packet = dev_packet(0)
    make = {line.name: line for line in packet_lines(packet)}["vehicle_make"]
    assert make.cites
    lines, units = _pkt_001_with(vehicle_make=replace(make, value="absent"))

    app = intake(scripted_reply(lines))
    body = app.client.post("/api/claims", json=packet_body(packet)).json()
    by_name = {f["name"]: f for f in body["fields"]}
    assert by_name["vehicle_make"]["evidence_status"] == "absent"

    dropped = [r.event_data for r in extract_log.events("citation.dropped")]
    assert dropped == [{"field": "vehicle_make", "reason": "absent_value"} for _ in make.cites]
    formatter = JsonFormatter()
    for record in extract_log.events("citation.dropped"):
        text = json.dumps(json.loads(formatter.format(record)))
        assert not any(unit in text for unit in units if len(unit) >= 8)
