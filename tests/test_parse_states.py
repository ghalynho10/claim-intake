"""Evidence states in the parser (spec 0011, AC-1 to AC-7), and the fake's
state lines that drive them.

Pure: plain reply JSON in, `ParsedField` out.
"""

import pytest

from claim_intake.db.states import EvidenceStatus, UnprovenReason
from claim_intake.fields import CHOICE_VALUES, FieldName
from claim_intake.llm.fake import Cite, ScriptedLine, make_reply, reply_content, state_line
from claim_intake.llm.parse import (
    RESERVED_WORDS,
    STATE_WORDS,
    Drop,
    ParsedField,
    ParsedReply,
    Span,
    parse_reply,
)

UNITS = [
    "The crash was on 3 May.",
    "Later in the email: it was 5 May.",
    "The driver was J. Smith.",
    "~~~ smudged ~~~",
]
DATE = FieldName.LOSS_DATE
STATES = [EvidenceStatus.CONFLICTING, EvidenceStatus.AMBIGUOUS, EvidenceStatus.UNREADABLE]


def _cite(position: int) -> Cite:
    return Cite(position, position + 1, UNITS[position])


@pytest.mark.parametrize("state", STATES)
def test_the_fake_writes_a_state_word_in_the_real_reply_shape(state: EvidenceStatus) -> None:
    content = reply_content([state_line(DATE.value, state, [_cite(0), _cite(1)])])
    assert content[0] == {"text": f"{DATE.value}: ", "type": "text"}
    assert content[1]["text"] == state.value
    citations = content[1]["citations"]
    assert isinstance(citations, list)
    assert [c["start_block_index"] for c in citations] == [0, 1]


def test_the_fake_writes_an_uncited_state_word_inline() -> None:
    content = reply_content([state_line(DATE.value, EvidenceStatus.AMBIGUOUS)])
    assert content == [{"text": f"{DATE.value}: ambiguous", "type": "text"}]


@pytest.mark.parametrize("state", [EvidenceStatus.FOUND, EvidenceStatus.ABSENT])
def test_the_fake_refuses_found_or_absent_as_a_state(state: EvidenceStatus) -> None:
    with pytest.raises(ValueError, match="state line"):
        state_line(DATE.value, state)


def _parse(*lines: ScriptedLine) -> ParsedReply:
    """A reply holding these lines, every other field saying `absent`."""
    named = {line.name for line in lines}
    rest = [ScriptedLine(f.value, None) for f in FieldName if f.value not in named]
    return parse_reply(make_reply(reply_content([*lines, *rest])).raw, UNITS)


def _field(parsed: ParsedReply, name: FieldName = DATE) -> ParsedField:
    return next(f for f in parsed.fields if f.name == name)


# --- AC-1, AC-5: a cited state word is kept, without the containment test -----------


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("written", ["{}", "{upper}", "  {title}  "])
def test_a_cited_state_word_parses_as_that_state(state: EvidenceStatus, written: str) -> None:
    # covers: spec 0011 AC-1 (trimmed, case folded) and AC-5 (the word is not in the text)
    word = written.format(state.value, upper=state.value.upper(), title=state.value.title())
    assert all(state.value not in unit.lower() for unit in UNITS)
    field = _field(_parse(ScriptedLine(DATE.value, word, [_cite(0), _cite(1)])))
    assert field == ParsedField(DATE, citations=(Span(0, 1), Span(1, 2)), state=state)
    assert field.value is None and field.unproven is None and not field.found


@pytest.mark.parametrize("state", [EvidenceStatus.AMBIGUOUS, EvidenceStatus.UNREADABLE])
def test_ambiguous_or_unreadable_needs_only_one_cited_unit(state: EvidenceStatus) -> None:
    field = _field(_parse(state_line(DATE.value, state, [_cite(3)])))
    assert field == ParsedField(DATE, citations=(Span(3, 4),), state=state)


def test_a_state_drops_its_bad_citations_and_keeps_the_good_ones() -> None:
    parsed = _parse(
        state_line(DATE.value, EvidenceStatus.UNREADABLE, [Cite(3, 4, "wrong"), _cite(3)])
    )
    assert _field(parsed) == ParsedField(
        DATE, citations=(Span(3, 4),), state=EvidenceStatus.UNREADABLE
    )
    assert parsed.drops == (Drop(DATE, "text_mismatch"),)


@pytest.mark.parametrize("state", STATES)
def test_a_state_on_a_choice_field_is_a_state_not_a_refused_word(state: EvidenceStatus) -> None:
    name = FieldName.POLICE_REPORT_FILED
    field = _field(_parse(state_line(name.value, state, [_cite(0), _cite(1)])), name)
    assert field.state is state


# --- AC-2: conflicting needs two units -----------------------------------------------


def test_conflicting_with_one_unit_is_state_without_citation() -> None:
    # covers: spec 0011 AC-2
    parsed = _parse(state_line(DATE.value, EvidenceStatus.CONFLICTING, [_cite(0)]))
    assert _field(parsed) == ParsedField(DATE, unproven=UnprovenReason.STATE_WITHOUT_CITATION)
    assert parsed.drops == (Drop(DATE, "state_without_citation"),)


def test_conflicting_citing_one_unit_twice_is_still_one_unit() -> None:
    parsed = _parse(state_line(DATE.value, EvidenceStatus.CONFLICTING, [_cite(0), _cite(0)]))
    assert _field(parsed).unproven is UnprovenReason.STATE_WITHOUT_CITATION


def test_conflicting_with_one_span_over_two_units_is_kept() -> None:
    cite = Cite(0, 2, "\n".join(UNITS[0:2]))
    field = _field(_parse(state_line(DATE.value, EvidenceStatus.CONFLICTING, [cite])))
    assert field == ParsedField(DATE, citations=(Span(0, 2),), state=EvidenceStatus.CONFLICTING)


def test_conflicting_counts_only_units_of_valid_citations() -> None:
    parsed = _parse(
        state_line(DATE.value, EvidenceStatus.CONFLICTING, [_cite(0), Cite(1, 2, "wrong")])
    )
    assert _field(parsed).unproven is UnprovenReason.STATE_WITHOUT_CITATION
    assert parsed.drops == (Drop(DATE, "text_mismatch"), Drop(DATE, "state_without_citation"))


# --- AC-3: a state with no valid citation --------------------------------------------


@pytest.mark.parametrize("state", STATES)
def test_an_uncited_state_is_state_without_citation(state: EvidenceStatus) -> None:
    # covers: spec 0011 AC-3 (no citation)
    parsed = _parse(state_line(DATE.value, state))
    assert _field(parsed) == ParsedField(DATE, unproven=UnprovenReason.STATE_WITHOUT_CITATION)
    assert parsed.drops == (Drop(DATE, "state_without_citation"),)


@pytest.mark.parametrize("state", STATES)
def test_a_state_whose_citations_all_fail_is_state_without_citation(
    state: EvidenceStatus,
) -> None:
    # covers: spec 0011 AC-3 (no valid citation)
    parsed = _parse(state_line(DATE.value, state, [Cite(0, 1, "wrong"), Cite(9, 10, "x")]))
    assert _field(parsed).unproven is UnprovenReason.STATE_WITHOUT_CITATION
    assert parsed.drops == (
        Drop(DATE, "text_mismatch"),
        Drop(DATE, "bad_range"),
        Drop(DATE, "state_without_citation"),
    )


# --- AC-4: a state word with anything else is a value --------------------------------


@pytest.mark.parametrize("written", ["conflicting.", "Conflicting dates", "conflicting (see p2)"])
def test_a_state_word_with_more_text_is_a_value(written: str) -> None:
    # covers: spec 0011 AC-4 (takes the value checks: here, the containment test)
    field = _field(_parse(ScriptedLine(DATE.value, written, [_cite(0), _cite(1)])))
    assert field.state is None
    assert field == ParsedField(DATE, unproven=UnprovenReason.VALUE_NOT_IN_CITATION)


def test_a_state_word_with_more_text_found_in_its_citation_is_a_found_value() -> None:
    units = ["Dates: conflicting dates were given."]
    lines = [
        ScriptedLine(f.value, "Conflicting dates", [Cite(0, 1, units[0])])
        if f == DATE
        else ScriptedLine(f.value, None)
        for f in FieldName
    ]
    field = _field(parse_reply(make_reply(reply_content(lines)).raw, units))
    assert field == ParsedField(DATE, "Conflicting dates", (Span(0, 1),))


# --- AC-6: repeated lines ------------------------------------------------------------


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (state_line(DATE.value, EvidenceStatus.AMBIGUOUS, [Cite(0, 1, UNITS[0])]), None),
        (ScriptedLine(DATE.value, "3 May", [Cite(0, 1, UNITS[0])]), "5 May"),
        (state_line(DATE.value, EvidenceStatus.UNREADABLE), EvidenceStatus.UNREADABLE.value),
        (ScriptedLine(DATE.value, "absent"), "3 May"),
        (ScriptedLine(DATE.value, ""), EvidenceStatus.CONFLICTING.value),
    ],
)
def test_two_lines_for_one_field_are_a_repeated_field(
    first: ScriptedLine, second: str | None
) -> None:
    # covers: spec 0011 AC-6 (any mix of state and value lines)
    parsed = _parse(first, ScriptedLine(DATE.value, second))
    assert _field(parsed) == ParsedField(DATE, unproven=UnprovenReason.REPEATED_FIELD)


@pytest.mark.parametrize(("first", "second"), [("", None), ("absent", ""), (None, None)])
def test_repeated_lines_that_are_all_empty_or_absent_stay_plain_absent(
    first: str | None, second: str | None
) -> None:
    # covers: spec 0011 AC-6 (the exception)
    parsed = _parse(ScriptedLine(DATE.value, first), ScriptedLine(DATE.value, second))
    assert _field(parsed) == ParsedField(DATE)


# --- AC-7: the reserved words --------------------------------------------------------


def test_the_reserved_words_share_no_word_with_the_choice_values() -> None:
    # covers: spec 0011 AC-7
    assert set(RESERVED_WORDS) == {"absent", "conflicting", "ambiguous", "unreadable"}
    choice_words = {word for words in CHOICE_VALUES.values() for word in words}
    assert not set(RESERVED_WORDS) & choice_words
    assert set(STATE_WORDS.values()) == set(STATES)
