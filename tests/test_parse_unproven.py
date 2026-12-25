"""Not proven drops in the parser (spec 0011, AC-8 to AC-14).

Pure: plain reply JSON in, `ParsedField` out, no fakes beyond the reply shape.
A value the checks drop is stored absent with the reason that dropped it; a
field the model left empty, wrote `absent` for or never named carries none.
"""

import pytest

from claim_intake.db.states import UnprovenReason
from claim_intake.fields import FieldName
from claim_intake.llm.fake import Cite, ScriptedLine, scripted_reply
from claim_intake.llm.parse import ANSWER_SHAPE, Drop, ParsedField, parse_reply

UNITS = [
    "From: Ana Ruiz",
    "I drive a Kia Rio.",
    "It happened on Main Street.",
]
MAKE = FieldName.VEHICLE_MAKE


def _one(name: FieldName, value: str | None, *cites: Cite) -> tuple[ParsedField, tuple[Drop, ...]]:
    """Parse a reply where only `name` is answered; every other field says `absent`."""
    lines = [
        ScriptedLine(f.value, value, cites) if f == name else ScriptedLine(f.value, None)
        for f in FieldName
    ]
    parsed = parse_reply(scripted_reply(lines).raw, UNITS)
    return next(f for f in parsed.fields if f.name == name), parsed.drops


def test_a_usable_value_with_no_citation_is_unproven_uncited_value() -> None:
    # covers: spec 0011 AC-8
    field, drops = _one(MAKE, "Kia")
    assert field == ParsedField(MAKE, unproven=UnprovenReason.UNCITED_VALUE)
    assert not field.found
    assert drops == (Drop(MAKE, "uncited_value"),)


def _without(name: FieldName) -> ParsedField:
    """Parse a reply that has no line at all for `name`."""
    lines = [ScriptedLine(f.value, None) for f in FieldName if f != name]
    parsed = parse_reply(scripted_reply(lines).raw, UNITS)
    return next(f for f in parsed.fields if f.name == name)


@pytest.mark.parametrize("value", ["", "absent", "ABSENT"])
def test_an_empty_or_absent_answer_is_plain_absent(value: str) -> None:
    # covers: spec 0011 AC-12 (empty value, the word `absent`)
    lines = [
        ScriptedLine(f.value, value) if f == MAKE else ScriptedLine(f.value, None)
        for f in FieldName
    ]
    parsed = parse_reply(scripted_reply(lines).raw, UNITS)
    field = next(f for f in parsed.fields if f.name == MAKE)
    assert field == ParsedField(MAKE)
    assert field.unproven is None


def test_a_field_with_no_line_is_plain_absent() -> None:
    # covers: spec 0011 AC-12 (no line at all)
    assert _without(MAKE) == ParsedField(MAKE)


# --- AC-13, AC-14: the answer shape check ------------------------------------------

SHAPED = [
    "I drive a Kia.",
    "injuries_reported: yes",
    "Note for the file: policy_number\t: P-9 and a Kia",
    "xpolicy_number: P-9 and a Kia",
    "Policy number: P-9 for the Kia",
    "POLICY_NUMBER: P-9 for the Kia",
    "the loss_location : Main St, Kia",
]


def _cited(name: FieldName, value: str, position: int, units: list[str]) -> ParsedField:
    cite = Cite(position, position + 1, units[position])
    lines = [
        ScriptedLine(f.value, value, [cite]) if f == name else ScriptedLine(f.value, None)
        for f in FieldName
    ]
    parsed = parse_reply(scripted_reply(lines).raw, units)
    return next(f for f in parsed.fields if f.name == name)


@pytest.mark.parametrize("position", [2, 6])
def test_a_found_value_cited_on_an_answer_shaped_unit_is_not_proven(position: int) -> None:
    # covers: spec 0011 AC-13 (anywhere in the unit, spaces or tabs before the colon)
    field = _cited(MAKE, "Kia", position, SHAPED)
    assert field == ParsedField(MAKE, unproven=UnprovenReason.CITED_LINE_MIMICS_ANSWER)


def test_a_choice_value_cited_on_an_answer_line_is_not_proven() -> None:
    # covers: spec 0011 AC-13 (the check runs before the choice fields skip containment)
    field = _cited(FieldName.INJURIES_REPORTED, "yes", 1, SHAPED)
    assert field == ParsedField(
        FieldName.INJURIES_REPORTED, unproven=UnprovenReason.CITED_LINE_MIMICS_ANSWER
    )


def test_an_answer_shaped_drop_is_one_field_drop() -> None:
    lines = [
        ScriptedLine(f.value, "Kia", [Cite(2, 3, SHAPED[2])])
        if f == MAKE
        else ScriptedLine(f.value, None)
        for f in FieldName
    ]
    assert parse_reply(scripted_reply(lines).raw, SHAPED).drops == (
        Drop(MAKE, "cited_line_mimics_answer"),
    )


@pytest.mark.parametrize("position", [0, 3, 4, 5])
def test_a_human_label_a_glued_name_or_a_capitalised_name_is_kept(position: int) -> None:
    # covers: spec 0011 AC-14 (`Policy number:` kept), and the word boundary and case rules
    field = _cited(MAKE, "Kia", position, SHAPED)
    assert field.found
    assert field.unproven is None


def test_the_pattern_matches_each_of_the_19_names_and_each_holds_an_underscore() -> None:
    # covers: spec 0011 AC-14
    for name in FieldName:
        assert "_" in name.value
        assert ANSWER_SHAPE.search(f"{name.value}: x"), name
        assert ANSWER_SHAPE.search(f"see {name.value} \t: x"), name
        assert not ANSWER_SHAPE.search(f"x{name.value}: x"), name
        assert not ANSWER_SHAPE.search(f"{name.value.upper()}: x"), name
    assert not ANSWER_SHAPE.search("location: Main St")
