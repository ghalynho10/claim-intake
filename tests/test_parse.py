"""Parsing a model reply into fields: line structure and citation attachment (AC-2).

Pure functions on plain JSON, so no database, no fakes beyond reply builders.
"""

import pytest

from claim_intake.fields import FieldName
from claim_intake.llm.client import JsonObject
from claim_intake.llm.fake import Cite, ScriptedLine, reply_content, scripted_reply
from claim_intake.llm.parse import Drop, ParsedReply, Span, parse_reply
from intake_helpers import spike_fixture

# Every unit names the make the tests cite, so a cited "Kia" passes the
# containment check (spec 0008) and these tests stay about citations.
UNITS = [f"Line {i} of the Kia document." for i in range(10)]


def _all_absent_except(**lines: ScriptedLine) -> list[ScriptedLine]:
    return [lines.get(f.value, ScriptedLine(f.value, None)) for f in FieldName]


def _parse(lines: list[ScriptedLine], units: list[str] = UNITS) -> ParsedReply:
    return parse_reply(scripted_reply(lines).raw, units)


def _field(parsed: ParsedReply, name: FieldName) -> tuple[str | None, tuple[Span, ...]]:
    field = next(f for f in parsed.fields if f.name == name)
    return field.value, field.citations


def _raw(*blocks: JsonObject) -> JsonObject:
    return {"content": list(blocks), "stop_reason": "end_turn"}


def _cite(start: int, end: int) -> JsonObject:
    return Cite(start, end, " ".join(UNITS[start:end])).to_json()


def test_spike_reply_shape_parses_to_its_fields() -> None:
    """A real reply: field names in uncited blocks, each value alone in a cited block."""
    units, raw = spike_fixture()
    parsed = parse_reply(raw, units)

    assert [f.name for f in parsed.fields] == list(FieldName)
    absent = {f.name for f in parsed.fields if not f.found}
    assert absent == {
        FieldName.POLICY_NUMBER,
        FieldName.VEHICLE_YEAR,
        FieldName.OTHER_PARTY_VEHICLE,
        FieldName.POLICE_REPORT_NUMBER,
    }
    assert _field(parsed, FieldName.REPORTER_NAME) == ("Tariq Whitfield", (Span(20, 21),))
    assert _field(parsed, FieldName.REPORTER_CONTACT) == ("555-0141", (Span(18, 19),))
    assert _field(parsed, FieldName.VEHICLE_MODEL) == ("Tiguan", (Span(11, 12),))
    assert parsed.field_lines == 19
    assert parsed.ignored_lines == 0
    assert parsed.drops == ()


def test_scripted_reply_copies_the_spike_shape() -> None:
    lines = _all_absent_except(reporter_name=ScriptedLine("reporter_name", "A B", [Cite(2, 3, "")]))
    blocks = reply_content(lines)
    assert blocks[0] == {"text": "policy_number: absent\nreporter_name: ", "type": "text"}
    assert blocks[1]["text"] == "A B" and blocks[1]["citations"]
    assert isinstance(blocks[2]["text"], str) and blocks[2]["text"].startswith(
        "\nreporter_contact: absent\n"
    )


def test_missing_line_is_absent() -> None:
    lines = [ln for ln in _all_absent_except() if ln.name != "loss_date"]
    assert _field(_parse(lines), FieldName.LOSS_DATE) == (None, ())


def test_duplicate_line_is_absent_even_when_both_are_cited() -> None:
    raw = _raw(
        {"text": "loss_time: ", "type": "text"},
        {"text": "9:05 PM", "type": "text", "citations": [_cite(1, 2)]},
        {"text": "\nloss_time: ", "type": "text"},
        {"text": "21:05", "type": "text", "citations": [_cite(2, 3)]},
    )
    parsed = parse_reply(raw, UNITS)
    assert _field(parsed, FieldName.LOSS_TIME) == (None, ())
    # Each citation on either repeated line is dropped and logged (AC-3).
    assert parsed.drops == (
        Drop(FieldName.LOSS_TIME, "repeated_field"),
        Drop(FieldName.LOSS_TIME, "repeated_field"),
    )


@pytest.mark.parametrize(
    ("cited", "reason"),
    [
        (" ", "empty_value"),
        ("absent", "absent_value"),
        ("ABSENT", "absent_value"),
    ],
)
def test_a_citation_on_an_empty_or_absent_value_is_dropped_with_its_reason(
    cited: str, reason: str
) -> None:
    raw = _raw(
        {"text": "loss_date:", "type": "text"},
        {"text": cited, "type": "text", "citations": [_cite(1, 2), _cite(2, 3)]},
    )
    parsed = parse_reply(raw, UNITS)
    assert _field(parsed, FieldName.LOSS_DATE) == (None, ())
    assert parsed.drops == (Drop(FieldName.LOSS_DATE, reason), Drop(FieldName.LOSS_DATE, reason))


def test_a_missing_line_drops_nothing() -> None:
    lines = [ln for ln in _all_absent_except() if ln.name != "loss_date"]
    assert _parse(lines).drops == ()


def test_empty_value_and_absent_value_are_absent() -> None:
    raw = _raw(
        {"text": "loss_date: \nloss_time: absent\nvehicle_make: ABSENT", "type": "text"},
    )
    parsed = parse_reply(raw, UNITS)
    for name in (FieldName.LOSS_DATE, FieldName.LOSS_TIME, FieldName.VEHICLE_MAKE):
        assert _field(parsed, name) == (None, ())


def test_uncited_value_is_absent_and_dropped_as_uncited() -> None:
    lines = _all_absent_except(vehicle_make=ScriptedLine("vehicle_make", "Kia"))
    parsed = _parse(lines)
    assert _field(parsed, FieldName.VEHICLE_MAKE) == (None, ())
    assert parsed.drops == (Drop(FieldName.VEHICLE_MAKE, "uncited_value"),)


def test_a_cited_value_whose_citations_all_fail_is_not_uncited() -> None:
    """Each citation's own reason, then one field drop that says every one
    failed (spec 0011, AC-11); never `uncited_value`."""
    lines = _all_absent_except(
        vehicle_make=ScriptedLine("vehicle_make", "Kia", [Cite(3, 4, "wrong text")])
    )
    assert _parse(lines).drops == (
        Drop(FieldName.VEHICLE_MAKE, "text_mismatch"),
        Drop(FieldName.VEHICLE_MAKE, "all_citations_dropped"),
    )


def test_a_not_allowed_choice_is_not_also_uncited() -> None:
    lines = _all_absent_except(
        injuries_reported=ScriptedLine("injuries_reported", "maybe"),
    )
    assert _parse(lines).drops == (Drop(FieldName.INJURIES_REPORTED, "not_allowed_value"),)


def test_decorated_name_forms_are_ignored_and_counted() -> None:
    raw = _raw(
        {"text": "Here are the fields:\n**vehicle_make**: ", "type": "text"},
        {"text": "Kia", "type": "text", "citations": [_cite(3, 4)]},
        {"text": "\n- vehicle_model: Optima\nVehicle_Year: 2009", "type": "text"},
    )
    parsed = parse_reply(raw, UNITS)
    assert all(not f.found for f in parsed.fields)
    assert parsed.field_lines == 0
    assert parsed.ignored_lines == 4


def test_block_overlapping_two_field_lines_loses_its_citations() -> None:
    raw = _raw(
        {"text": "vehicle_make: ", "type": "text"},
        {"text": "Kia\nvehicle_model: Optima", "type": "text", "citations": [_cite(3, 4)]},
    )
    parsed = parse_reply(raw, UNITS)
    assert _field(parsed, FieldName.VEHICLE_MAKE) == (None, ())
    assert _field(parsed, FieldName.VEHICLE_MODEL) == (None, ())
    # Both lines are left with a value and no citation, and both are true (spec 0006).
    assert parsed.drops == (
        Drop(None, "ambiguous_block"),
        Drop(FieldName.VEHICLE_MAKE, "uncited_value"),
        Drop(FieldName.VEHICLE_MODEL, "uncited_value"),
    )


def test_block_overlapping_no_field_line_loses_its_citations() -> None:
    raw = _raw(
        {"text": "vehicle_make: Kia\n", "type": "text"},
        {"text": "\n", "type": "text", "citations": [_cite(3, 4)]},
        {"text": "Some remark", "type": "text", "citations": [_cite(4, 5)]},
    )
    parsed = parse_reply(raw, UNITS)
    assert _field(parsed, FieldName.VEHICLE_MAKE) == (None, ())
    assert parsed.drops == (
        Drop(None, "ambiguous_block"),
        Drop(None, "ambiguous_block"),
        Drop(FieldName.VEHICLE_MAKE, "uncited_value"),
    )


def test_cited_block_with_surrounding_newlines_attaches_to_its_line() -> None:
    raw = _raw(
        {"text": "vehicle_make:", "type": "text"},
        {"text": " Kia\n", "type": "text", "citations": [_cite(3, 4)]},
        {"text": "vehicle_model: absent", "type": "text"},
    )
    assert _field(parse_reply(raw, UNITS), FieldName.VEHICLE_MAKE) == ("Kia", (Span(3, 4),))


def test_thinking_blocks_are_skipped() -> None:
    raw = _raw(
        {"type": "thinking", "thinking": "vehicle_make: Ford", "signature": "x"},
        {"type": "redacted_thinking", "data": "abc"},
        {"text": "vehicle_make: ", "type": "text"},
        {"text": "Kia", "type": "text", "citations": [_cite(3, 4)]},
    )
    parsed = parse_reply(raw, UNITS)
    assert _field(parsed, FieldName.VEHICLE_MAKE) == ("Kia", (Span(3, 4),))
    assert parsed.field_lines == 1


def test_parse_takes_only_plain_json() -> None:
    assert parse_reply({}, UNITS).field_lines == 0
    assert parse_reply({"content": "not a list"}, UNITS).field_lines == 0
