"""The containment check: a text field's value must appear in its cited text (spec 0008).

The pure check runs on plain JSON; the storage test goes through `POST /api/claims`
with the fake model client and real Postgres.
"""

import json
import uuid
from dataclasses import replace

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from claim_intake.db.models import Citation, ExtractedField
from claim_intake.db.states import EvidenceStatus, ReviewStatus, UnprovenReason, ValueOrigin
from claim_intake.fields import CHOICE_VALUES, CLOSE_LOOK_FIELDS, FieldName
from claim_intake.llm.fake import Cite, ScriptedLine, scripted_reply
from claim_intake.llm.parse import Drop, ParsedField, Span, parse_reply, value_in_citation
from claim_intake.logging import JsonFormatter
from claim_intake.units import split_units
from conftest import IntakeFactory, LogCollector
from intake_helpers import dev_packet, packet_body, packet_lines

UNITS = [
    "Subject: rear ended on Elm Street",
    "My car is a Kia",
    "Rio, bought last year.",
    "The other driver drove off.",
]
MAKE = FieldName.VEHICLE_MAKE
MODEL = FieldName.VEHICLE_MODEL


def _one(name: FieldName, value: str, *cites: Cite) -> tuple[ParsedField, tuple[Drop, ...]]:
    """Parse a reply where only `name` has a value; every other field is absent."""
    lines = [
        ScriptedLine(f.value, value, cites) if f == name else ScriptedLine(f.value, None)
        for f in FieldName
    ]
    parsed = parse_reply(scripted_reply(lines).raw, UNITS)
    return next(f for f in parsed.fields if f.name == name), parsed.drops


def _cite(start: int, end: int) -> Cite:
    return Cite(start, end, "\n".join(UNITS[start:end]))


# --- the pure check ----------------------------------------------------------


def test_a_value_in_its_cited_unit_is_contained() -> None:
    assert value_in_citation("Kia", [Span(1, 2)], UNITS)


def test_a_value_on_another_line_is_not_contained() -> None:
    assert not value_in_citation("Kia", [Span(0, 1)], UNITS)


@pytest.mark.parametrize(
    ("value", "span"),
    [
        ("KIA", Span(1, 2)),
        ("kia", Span(1, 2)),
        ("Elm  street", Span(0, 1)),
        ("elmstreet", Span(0, 1)),
    ],
)
def test_case_and_whitespace_are_ignored(value: str, span: Span) -> None:
    assert value_in_citation(value, [span], UNITS)


@pytest.mark.parametrize("space", ["\u00a0", "\u2009", "\t", "\u3000"])
def test_unicode_spaces_on_either_side_are_ignored(space: str) -> None:
    # covers: spec 0008 AC-1 (whitespace deleted on both sides; a non breaking or thin
    # space in an email must not demote a value the cited line holds)
    units = [f"Parked on Elm{space}Street"]
    assert value_in_citation("Elm Street", [Span(0, 1)], units)
    assert value_in_citation(f"Elm{space}Street", [Span(0, 1)], ["Parked on Elm Street"])


def test_a_value_split_across_one_two_unit_span_is_contained() -> None:
    assert value_in_citation("Kia Rio", [Span(1, 3)], UNITS)


def test_a_value_split_across_two_spans_in_order_is_contained() -> None:
    assert value_in_citation("Kia Rio", [Span(1, 2), Span(2, 3)], UNITS)


def test_a_plain_substring_matches_inside_a_longer_word() -> None:
    """The stated tradeoff: a short value can match inside a word on its line."""
    assert value_in_citation("Ki", [Span(1, 2)], UNITS)


# --- in the parser (AC-1, AC-2) ----------------------------------------------


def test_a_text_value_its_citation_does_not_contain_is_absent_with_one_drop() -> None:
    # covers: spec 0011 AC-9
    field, drops = _one(MAKE, "Honda", _cite(1, 2))
    assert field == ParsedField(MAKE, unproven=UnprovenReason.VALUE_NOT_IN_CITATION)
    assert drops == (Drop(MAKE, "value_not_in_citation"),)


def test_two_valid_citations_that_both_miss_record_one_drop() -> None:
    field, drops = _one(MAKE, "Honda", _cite(0, 1), _cite(3, 4))
    assert field == ParsedField(MAKE, unproven=UnprovenReason.VALUE_NOT_IN_CITATION)
    assert drops == (Drop(MAKE, "value_not_in_citation"),)


def test_a_value_found_in_any_cited_span_stays_found() -> None:
    field, drops = _one(MAKE, "Kia", _cite(0, 1), _cite(1, 2))
    assert field == ParsedField(MAKE, "Kia", (Span(0, 1), Span(1, 2)))
    assert drops == ()


def test_a_value_split_across_two_cited_units_stays_found() -> None:
    field, drops = _one(MODEL, "kia rio", _cite(1, 2), _cite(2, 3))
    assert field == ParsedField(MODEL, "kia rio", (Span(1, 2), Span(2, 3)))
    assert drops == ()


def test_only_valid_citations_are_searched() -> None:
    """A citation that fails its own check does not lend its text to the value."""
    bad = Cite(1, 2, "not what the unit says")
    field, drops = _one(MAKE, "Kia", bad, _cite(0, 1))
    assert field == ParsedField(MAKE, unproven=UnprovenReason.VALUE_NOT_IN_CITATION)
    assert drops == (Drop(MAKE, "text_mismatch"), Drop(MAKE, "value_not_in_citation"))


def test_a_failed_citation_check_alone_records_no_containment_drop() -> None:
    field, drops = _one(MAKE, "Honda", Cite(1, 2, "wrong"))
    assert field == ParsedField(MAKE, unproven=UnprovenReason.ALL_CITATIONS_DROPPED)
    assert drops == (Drop(MAKE, "text_mismatch"), Drop(MAKE, "all_citations_dropped"))


@pytest.mark.parametrize("name", list(CHOICE_VALUES))
def test_a_choice_value_not_in_its_cited_text_stays_found(name: FieldName) -> None:
    word = CHOICE_VALUES[name][0]
    assert word not in "".join(UNITS[3:4]).lower().split()
    field, drops = _one(name, word, _cite(3, 4))
    assert field == ParsedField(name, word, (Span(3, 4),))
    assert drops == ()


def _uncontained_value(name: FieldName) -> str:
    return CHOICE_VALUES[name][0] if name in CHOICE_VALUES else "Zanzibar"


def test_the_checked_fields_are_exactly_those_outside_choice_values() -> None:
    """Every field whose value is not in its cited text is absent, except the choice fields."""
    skipped = set()
    for name in FieldName:
        field, _ = _one(name, _uncontained_value(name), _cite(3, 4))
        if field.found:
            skipped.add(name)
    assert skipped == set(CHOICE_VALUES)
    # No field is both unchecked and unflagged (spec 0008, Key invariants).
    assert skipped <= set(CLOSE_LOOK_FIELDS)


# --- through the endpoint (AC-1) ---------------------------------------------


def test_a_mismatched_citation_stores_an_absent_field_with_no_citations(
    intake: IntakeFactory, extract_log: LogCollector, db_session: Session
) -> None:
    packet = dev_packet(0)
    base = {line.name: line for line in packet_lines(packet)}
    make = base["vehicle_make"]
    assert make.cites
    units = split_units(packet_body(packet)["text"])
    # A unit that does not hold the make: the citation is valid, the value is not in it.
    other = next(
        i for i, unit in enumerate(units) if make.value and make.value.lower() not in unit.lower()
    )
    moved = replace(make, cites=[Cite(other, other + 1, units[other])])
    lines = [moved if line.name == "vehicle_make" else line for line in packet_lines(packet)]

    app = intake(scripted_reply(lines))
    body = app.client.post("/api/claims", json=packet_body(packet)).json()
    claim_id = uuid.UUID(body["id"])

    row = db_session.execute(
        select(ExtractedField).where(
            ExtractedField.claim_id == claim_id, ExtractedField.field_name == "vehicle_make"
        )
    ).scalar_one()
    assert row.evidence_status == EvidenceStatus.ABSENT
    assert row.value is None and row.proposed_value is None
    assert row.value_origin == ValueOrigin.MODEL_PROPOSED
    assert row.review_status == ReviewStatus.PENDING
    cites = db_session.execute(
        select(func.count()).select_from(Citation).where(Citation.field_id == row.id)
    ).scalar_one()
    assert cites == 0

    dropped = extract_log.events("citation.dropped")
    assert [r.event_data for r in dropped] == [
        {"field": "vehicle_make", "reason": "value_not_in_citation"}
    ]
    text = json.dumps(json.loads(JsonFormatter().format(dropped[0])))
    assert make.value is not None and make.value not in text
    assert not any(unit in text for unit in units if len(unit) >= 8)
