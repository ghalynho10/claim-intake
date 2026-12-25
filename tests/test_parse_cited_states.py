"""An uncited state word before cited evidence (spec 0011, amendment
2026-12-21, AC-39 to AC-43): one parametrized test per criterion, one case
per named shape.

The real model writes `loss_date: conflicting ` uncited, then the evidence
in cited blocks. Each case builds the field line block by block, so the
test controls exactly which characters are cited. Pure: plain reply JSON in,
`ParsedField` out.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import pytest

from claim_intake.db.states import EvidenceStatus, UnprovenReason
from claim_intake.fields import FieldName
from claim_intake.llm.client import JsonObject
from claim_intake.llm.fake import Cite, ScriptedLine, make_reply, reply_content
from claim_intake.llm.parse import Drop, ParsedField, ParsedReply, Span, parse_reply

UNITS = [
    "The crash was on 3 May.",
    "Later in the email: it was 5 May.",
    "The driver was J. Smith.",
    "~~~ smudged ~~~",
]
DATE = FieldName.LOSS_DATE
DRIVER = FieldName.DRIVER_NAME
POLICE = FieldName.POLICE_REPORT_FILED
CONFLICTING = EvidenceStatus.CONFLICTING
AMBIGUOUS = EvidenceStatus.AMBIGUOUS
UNREADABLE = EvidenceStatus.UNREADABLE
NO_CITATION = UnprovenReason.STATE_WITHOUT_CITATION

# One piece of a field line after its colon: plain text is uncited, a pair is
# a cited block with its citations.
Segment = str | tuple[str, Sequence[Cite]]


def _cite(position: int) -> Cite:
    return Cite(position, position + 1, UNITS[position])


C0, C1, C2, C3 = (_cite(i) for i in range(4))


@dataclass(frozen=True)
class Shape:
    """One case: the field, its line after `name:`, and what parsing gives."""

    name: FieldName
    segments: Sequence[Segment]
    field: ParsedField
    drops: tuple[Drop, ...] = ()
    head: Segment | None = None  # replaces the uncited `name:` that opens the line
    extra: Sequence[ScriptedLine] = ()  # more lines after it, for a repeated field


def _block(segment: Segment) -> JsonObject:
    if isinstance(segment, str):
        return {"text": segment, "type": "text"}
    text, cites = segment
    return {"citations": [cite.to_json() for cite in cites], "text": text, "type": "text"}


def _parse(shape: Shape) -> ParsedReply:
    """A reply holding the shape's line first, every other field `absent`."""
    head = shape.head if shape.head is not None else f"{shape.name.value}:"
    content = [_block(head), *(_block(s) for s in shape.segments)]
    rest = [ScriptedLine(f.value, None) for f in FieldName if f is not shape.name]
    tail = reply_content([*shape.extra, *rest])
    assert len(tail) == 1 or shape.extra, "the rest of the reply is one uncited block"
    first = tail[0]["text"]
    assert isinstance(first, str)
    content.append({**tail[0], "text": "\n" + first})
    content.extend(tail[1:])
    return parse_reply(make_reply(content).raw, UNITS)


def _check(shape: Shape) -> None:
    parsed = _parse(shape)
    assert next(f for f in parsed.fields if f.name is shape.name) == shape.field
    assert parsed.drops == shape.drops


def _value_path(reason: UnprovenReason, name: FieldName = DATE) -> tuple[ParsedField, tuple[Drop]]:
    return ParsedField(name, unproven=reason), (Drop(name, reason.value),)


# --- AC-39: the accepted shape ---------------------------------------------------------

ACCEPTED = {
    "word, then two cited blocks with one space between": Shape(
        DATE,
        [" conflicting ", ("3 May", [C0]), " ", ("5 May", [C1])],
        ParsedField(DATE, citations=(Span(0, 1), Span(1, 2)), state=CONFLICTING),
    ),
    "word, then one cited block with two citations": Shape(
        DATE,
        [" conflicting ", ("3 May or 5 May", [C0, C1])],
        ParsedField(DATE, citations=(Span(0, 1), Span(1, 2)), state=CONFLICTING),
    ),
    "two cited blocks with nothing between": Shape(
        DATE,
        [" conflicting ", ("3 May", [C0]), ("5 May", [C1])],
        ParsedField(DATE, citations=(Span(0, 1), Span(1, 2)), state=CONFLICTING),
    ),
    "no space between the word and the cited text": Shape(
        DATE,
        [" conflicting", ("3 May", [C0]), " ", ("5 May", [C1])],
        ParsedField(DATE, citations=(Span(0, 1), Span(1, 2)), state=CONFLICTING),
    ),
    "the word case folded": Shape(
        DRIVER,
        [" Ambiguous ", ("J. Smith", [C2])],
        ParsedField(DRIVER, citations=(Span(2, 3),), state=AMBIGUOUS),
    ),
    "the word in capitals": Shape(
        DATE,
        [" UNREADABLE ", ("smudged", [C3])],
        ParsedField(DATE, citations=(Span(3, 4),), state=UNREADABLE),
    ),
    "spaces after the last cited block": Shape(
        DRIVER,
        [" ambiguous ", ("J. Smith", [C2]), "   "],
        ParsedField(DRIVER, citations=(Span(2, 3),), state=AMBIGUOUS),
    ),
    "a newline closing the last cited block": Shape(
        DRIVER,
        [" ambiguous ", ("J. Smith\n", [C2])],
        ParsedField(DRIVER, citations=(Span(2, 3),), state=AMBIGUOUS),
    ),
    "a cited block spilling onto a line that is not a field line": Shape(
        DRIVER,
        [" ambiguous ", ("J. Smith\nsee the second page", [C2])],
        ParsedField(DRIVER, citations=(Span(2, 3),), state=AMBIGUOUS),
    ),
    "a whitespace only cited block after the word keeps its citations": Shape(
        DRIVER,
        [" ambiguous ", (" ", [C3]), ("J. Smith", [C2])],
        ParsedField(DRIVER, citations=(Span(2, 3), Span(3, 4)), state=AMBIGUOUS),
    ),
    "a cited block before the word is not the state's": Shape(
        DRIVER,
        [" ambiguous ", ("J. Smith", [C2])],
        ParsedField(DRIVER, citations=(Span(2, 3),), state=AMBIGUOUS),
        (Drop(DRIVER, "before_state_word"),),
        head=(f"{DRIVER.value}:", [C0]),
    ),
    # The state check runs before the choice check, so a choice field in the
    # new shape is a state, not a refused word (AC-39 holds for every field).
    "a choice field in the new shape": Shape(
        POLICE,
        [" ambiguous ", ("yes", [C0])],
        ParsedField(POLICE, citations=(Span(0, 1),), state=AMBIGUOUS),
    ),
    "a tab between the word and the cited text": Shape(
        DATE,
        [" conflicting\t", ("3 May", [C0]), "\t", ("5 May", [C1])],
        ParsedField(DATE, citations=(Span(0, 1), Span(1, 2)), state=CONFLICTING),
    ),
    "an indented line with a space before its colon": Shape(
        DRIVER,
        [" ambiguous ", ("J. Smith", [C2])],
        ParsedField(DRIVER, citations=(Span(2, 3),), state=AMBIGUOUS),
        head=f"  {DRIVER.value} :",
    ),
    "a whitespace only cited block before the word is not the state's": Shape(
        DATE,
        [(" ", [C3]), "conflicting ", ("3 May", [C0]), " ", ("5 May", [C1])],
        ParsedField(DATE, citations=(Span(0, 1), Span(1, 2)), state=CONFLICTING),
        (Drop(DATE, "before_state_word"),),
    ),
    "a cited block from an earlier line that ends at the colon is not the state's": Shape(
        DRIVER,
        [" ambiguous ", ("J. Smith", [C2])],
        ParsedField(DRIVER, citations=(Span(2, 3),), state=AMBIGUOUS),
        (Drop(DRIVER, "before_state_word"),),
        head=(f"Here are the fields\n{DRIVER.value}:", [C0]),
    ),
}


@pytest.mark.parametrize("shape", list(ACCEPTED.values()), ids=list(ACCEPTED))
def test_an_uncited_state_word_before_cited_evidence_is_that_state(shape: Shape) -> None:
    # covers: spec 0011 AC-39
    _check(shape)


# --- AC-40: shapes that take the value path --------------------------------------------

_NOT_IN = _value_path(UnprovenReason.VALUE_NOT_IN_CITATION)
REJECTED = {
    "uncited text between cited blocks": Shape(
        DATE, [" conflicting ", ("3 May", [C0]), " and ", ("5 May", [C1])], *_NOT_IN
    ),
    "a trailing full stop": Shape(
        DATE, [" conflicting ", ("3 May", [C0]), " ", ("5 May", [C1]), "."], *_NOT_IN
    ),
    "a trailing bracket": Shape(DATE, [" conflicting ", ("3 May", [C0]), ")"], *_NOT_IN),
    "a hedge word before the state word": Shape(
        DATE, [" probably conflicting ", ("3 May", [C0]), " ", ("5 May", [C1])], *_NOT_IN
    ),
    "two state words": Shape(
        DATE, [" conflicting ambiguous ", ("3 May", [C0]), " ", ("5 May", [C1])], *_NOT_IN
    ),
    "a colon next to the word": Shape(
        DATE, [" conflicting: ", ("3 May", [C0]), " ", ("5 May", [C1])], *_NOT_IN
    ),
    "a dash next to the word": Shape(
        DATE, [" conflicting - ", ("3 May", [C0]), " ", ("5 May", [C1])], *_NOT_IN
    ),
    "a comma next to the word": Shape(
        DATE, [" conflicting, ", ("3 May", [C0]), " ", ("5 May", [C1])], *_NOT_IN
    ),
    "the state word partly cited": Shape(
        DATE, [" confl", ("icting", [C0]), " ", ("5 May", [C1])], *_NOT_IN
    ),
    "absent before cited text": Shape(DATE, [" absent ", ("3 May", [C0])], *_NOT_IN),
    "the state word inside a longer cited block": Shape(
        DATE, [" ", ("conflicting 3 May", [C0]), " ", ("5 May", [C1])], *_NOT_IN
    ),
    "only a whitespace block is cited": Shape(
        DRIVER,
        [" ambiguous", (" ", [C2]), " J. Smith"],
        *_value_path(UnprovenReason.VALUE_NOT_IN_CITATION, DRIVER),
    ),
    "a choice field keeps the choice check": Shape(
        POLICE,
        [" conflicting ", ("yes", [C0]), "."],
        *_value_path(UnprovenReason.NOT_ALLOWED_VALUE, POLICE),
    ),
}


@pytest.mark.parametrize("shape", list(REJECTED.values()), ids=list(REJECTED))
def test_other_mixes_of_state_word_and_cited_text_take_the_value_path(shape: Shape) -> None:
    # covers: spec 0011 AC-40 (today's reasons on the value path, so no state)
    _check(shape)


# --- AC-41: the citation checks and a repeated field -----------------------------------

CHECKED = {
    "every citation fails: state_without_citation, not all_citations_dropped": Shape(
        DATE,
        [" conflicting ", ("3 May", [Cite(0, 1, "wrong")]), " ", ("5 May", [Cite(9, 10, "x")])],
        ParsedField(DATE, unproven=NO_CITATION),
        (
            Drop(DATE, "text_mismatch"),
            Drop(DATE, "bad_range"),
            Drop(DATE, "state_without_citation"),
        ),
    ),
    "a valid span with an invalid one in one block keeps the valid span": Shape(
        DRIVER,
        [" ambiguous ", ("J. Smith", [Cite(2, 3, "wrong"), C2])],
        ParsedField(DRIVER, citations=(Span(2, 3),), state=AMBIGUOUS),
        (Drop(DRIVER, "text_mismatch"),),
    ),
    "a valid span with an invalid one across blocks keeps the valid spans": Shape(
        DATE,
        [" conflicting ", ("3 May", [C0]), " ", ("5 May", [C1, Cite(1, 2, "wrong")])],
        ParsedField(DATE, citations=(Span(0, 1), Span(1, 2)), state=CONFLICTING),
        (Drop(DATE, "text_mismatch"),),
    ),
    "a repeated field line in the new shape stays repeated_field": Shape(
        DATE,
        [" conflicting ", ("3 May", [C0]), " ", ("5 May", [C1])],
        ParsedField(DATE, unproven=UnprovenReason.REPEATED_FIELD),
        (Drop(DATE, "repeated_field"), Drop(DATE, "repeated_field")),
        extra=[ScriptedLine(DATE.value, "5 May")],
    ),
    # Today's attach rule decides a spilling block (AC-39): one that runs onto
    # the next field line overlaps two field lines and loses its citations, so
    # nothing on this line is cited and the line is an uncited value.
    "a cited block spilling onto the next field line loses its citations": Shape(
        DRIVER,
        [" ambiguous ", (f"J. Smith\n{DATE.value}: absent", [C2])],
        ParsedField(DRIVER, unproven=UnprovenReason.UNCITED_VALUE),
        (Drop(None, "ambiguous_block"), Drop(DRIVER, "uncited_value")),
    ),
}


@pytest.mark.parametrize("shape", list(CHECKED.values()), ids=list(CHECKED))
def test_the_new_shape_takes_the_citation_and_repeat_checks(shape: Shape) -> None:
    # covers: spec 0011 AC-41
    _check(shape)


# --- AC-42: an uncited state word with nothing cited -----------------------------------

UNCITED = {
    "a lone uncited state word": Shape(
        DATE,
        [" conflicting"],
        ParsedField(DATE, unproven=NO_CITATION),
        (Drop(DATE, "state_without_citation"),),
    ),
    "an uncited state word then an uncited value": Shape(
        DATE, [" conflicting 2026-03-01"], *_value_path(UnprovenReason.UNCITED_VALUE)
    ),
    "an uncited state word then an uncited name": Shape(
        DRIVER,
        [" ambiguous J. Smith"],
        *_value_path(UnprovenReason.UNCITED_VALUE, DRIVER),
    ),
}


@pytest.mark.parametrize("shape", list(UNCITED.values()), ids=list(UNCITED))
def test_an_uncited_state_word_with_nothing_cited(shape: Shape) -> None:
    # covers: spec 0011 AC-42
    _check(shape)


# --- AC-43: uncited conflicting needs two units ----------------------------------------

TWO_UNITS = {
    "one cited block on one unit": Shape(
        DATE,
        [" conflicting ", ("3 May", [C0])],
        ParsedField(DATE, unproven=NO_CITATION),
        (Drop(DATE, "state_without_citation"),),
    ),
    "two cited blocks on the same unit": Shape(
        DATE,
        [" conflicting ", ("3 May", [C0]), " ", ("on 3 May", [C0])],
        ParsedField(DATE, unproven=NO_CITATION),
        (Drop(DATE, "state_without_citation"),),
    ),
    "two cited blocks, one citation failing": Shape(
        DATE,
        [" conflicting ", ("3 May", [C0]), " ", ("5 May", [Cite(1, 2, "wrong")])],
        ParsedField(DATE, unproven=NO_CITATION),
        (Drop(DATE, "text_mismatch"), Drop(DATE, "state_without_citation")),
    ),
    "one span over two units is two units": Shape(
        DATE,
        [" conflicting ", ("3 May, then 5 May", [Cite(0, 2, "\n".join(UNITS[0:2]))])],
        ParsedField(DATE, citations=(Span(0, 2),), state=CONFLICTING),
    ),
}


@pytest.mark.parametrize("shape", list(TWO_UNITS.values()), ids=list(TWO_UNITS))
def test_an_uncited_conflicting_needs_two_cited_units(shape: Shape) -> None:
    # covers: spec 0011 AC-43 (AC-2 holds for the new shape)
    _check(shape)
