"""Not proven drops in the parser (spec 0011, AC-8 to AC-14).

Pure: plain reply JSON in, `ParsedField` out, no fakes beyond the reply shape.
A value the checks drop is stored absent with the reason that dropped it; a
field the model left empty, wrote `absent` for or never named carries none.
"""

from claim_intake.db.states import UnprovenReason
from claim_intake.fields import FieldName
from claim_intake.llm.fake import Cite, ScriptedLine, scripted_reply
from claim_intake.llm.parse import Drop, ParsedField, parse_reply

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
