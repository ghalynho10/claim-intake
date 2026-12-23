"""Turning a model reply into 19 checked fields (spec 0004, Parsing and checking).

Pure functions over the reply's plain JSON: the real client, the fake and a
stored `raw_reply` all go through `parse_reply`. Nothing the model writes is
trusted: only known field names count, and a value is `found` only with a
citation that survives the checks. The model may instead name a state
(`conflicting`, `ambiguous`, `unreadable`), kept only with citations that pass
(spec 0011). Anything else is `absent`, with the reason when the model gave an
answer the checks dropped.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TypeGuard

from claim_intake.db.states import EvidenceStatus, RunOutcome, UnprovenReason
from claim_intake.fields import CHOICE_VALUES, FieldName
from claim_intake.llm.client import JsonObject

_FIELD_NAMES = {f.value: f for f in FieldName}
_ABSENT = "absent"
# The three states a model may name for a field, by their word (spec 0011).
STATE_WORDS: dict[str, EvidenceStatus] = {
    status.value: status
    for status in (EvidenceStatus.CONFLICTING, EvidenceStatus.AMBIGUOUS, EvidenceStatus.UNREADABLE)
}
# Words a field line may hold that are never a value. None of them may be a
# choice word, or a choice answer could read as a state (AC-7 pins it).
RESERVED_WORDS: tuple[str, ...] = (_ABSENT, *STATE_WORDS)
# A unit that reads like an answer line (`injuries_reported: yes`), the shape a
# planted line in a claim body would take to pose as the model's own answer.
# Every field name holds an underscore, so prose such as `location:` never
# matches, and the word boundary keeps `xpolicy_number:` out (AC-13, AC-14).
ANSWER_SHAPE = re.compile(
    r"\b(?:" + "|".join(re.escape(name.value) for name in FieldName) + r")[ \t]*:"
)
_CITATION_TYPE = "content_block_location"
# The request carries one document, so the API numbers it 0. The mapping test
# pins this to the claim's one document.
_DOCUMENT_INDEX = 0


@dataclass(frozen=True)
class Span:
    """A cited unit range, `[start, end)` in unit positions."""

    start: int
    end: int


@dataclass(frozen=True)
class ParsedField:
    """One field after parsing: a value with its citations, a state with its
    citations, or nothing (spec 0011).

    At most one of `value`, `state` and `unproven` is set. `state` is only
    `conflicting`, `ambiguous` or `unreadable`. `unproven` names why a value
    the model gave was dropped; a plain absent field has none.
    """

    name: FieldName
    value: str | None = None
    citations: tuple[Span, ...] = ()
    state: EvidenceStatus | None = None
    unproven: UnprovenReason | None = None

    @property
    def found(self) -> bool:
        return self.value is not None and bool(self.citations)


@dataclass(frozen=True)
class Drop:
    """A citation or value the checks threw away, with the reason (no text)."""

    field: FieldName | None
    reason: str


@dataclass(frozen=True)
class ParsedReply:
    """The 19 fields in `FieldName` order, plus counts for the attempt log."""

    fields: tuple[ParsedField, ...]
    field_lines: int
    ignored_lines: int
    drops: tuple[Drop, ...] = ()


@dataclass(frozen=True)
class _Block:
    """A cited text block given to a line: `[start, end)` in the joined reply
    text (a leading or trailing newline left out), and its citation objects."""

    start: int
    end: int
    cites: list[JsonObject]


@dataclass
class _Line:
    text: str
    start: int
    end: int
    name: FieldName | None = None
    value: str = ""
    # The cited blocks this line holds, so the parser knows which of its
    # characters are cited (spec 0011, AC-39), not only their citations.
    blocks: list[_Block] = field(default_factory=list)

    @property
    def citations(self) -> list[JsonObject]:
        return [cite for block in self.blocks for cite in block.cites]


def _text_blocks(raw: JsonObject) -> list[tuple[str, list[JsonObject]]]:
    """The reply's text blocks in order, each with its citation objects.

    Thinking and redacted thinking blocks are skipped: only text is the answer.
    """
    content = raw.get("content")
    if not isinstance(content, list):
        return []
    blocks: list[tuple[str, list[JsonObject]]] = []
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "text":
            continue
        text = block.get("text")
        if not isinstance(text, str):
            continue
        cites = block.get("citations")
        cite_list = [c for c in cites if isinstance(c, dict)] if isinstance(cites, list) else []
        blocks.append((text, cite_list))
    return blocks


def _split_lines(joined: str) -> list[_Line]:
    lines: list[_Line] = []
    start = 0
    for part in joined.split("\n"):
        lines.append(_Line(text=part, start=start, end=start + len(part)))
        start += len(part) + 1
    return lines


def _name_lines(lines: list[_Line]) -> int:
    """Mark each `name: value` line with its field; return the count of other lines."""
    ignored = 0
    for line in lines:
        stripped = line.text.strip()
        if not stripped:
            continue
        name, sep, value = stripped.partition(":")
        known = _FIELD_NAMES.get(name.strip()) if sep else None
        if known is None:
            ignored += 1
            continue
        line.name = known
        line.value = value.strip()
    return ignored


def _attach_citations(
    joined: str, lines: list[_Line], blocks: list[tuple[int, int, list[JsonObject]]]
) -> list[Drop]:
    """Give each cited block's citations to the one field line it overlaps.

    A cited block usually holds only the value, so it overlaps part of its line.
    A leading or trailing newline in the block is ignored. A block overlapping
    two or more field lines, or none, loses its citations.
    """
    drops: list[Drop] = []
    for start, end, cites in blocks:
        text = joined[start:end]
        lo = start + len(text) - len(text.lstrip("\n"))
        hi = end - (len(text) - len(text.rstrip("\n")))
        hits = [
            line
            for line in lines
            if line.name is not None and lo < hi and line.start < hi and lo < line.end
        ]
        if len(hits) == 1:
            hits[0].blocks.append(_Block(lo, hi, cites))
        else:
            drops.extend(Drop(None, "ambiguous_block") for _ in cites)
    return drops


def _is_int(value: object) -> TypeGuard[int]:
    # bool is a subclass of int in Python; JSON true must not pass as 1.
    return isinstance(value, int) and not isinstance(value, bool)


def _no_whitespace(text: str) -> str:
    """The text with every whitespace character deleted.

    Deleting (rather than collapsing to one space) is deliberate: the API may
    join a multi block range with a newline, or with nothing.
    """
    return "".join(text.split())


def check_citation(cite: JsonObject, units: Sequence[str]) -> Span | str:
    """The cited unit range, or the reason the citation is dropped.

    Checks in spec order: type, document, range, then the cited text against
    the units it claims to quote.
    """
    if cite.get("type") != _CITATION_TYPE:
        return "wrong_type"
    document = cite.get("document_index")
    if not _is_int(document) or document != _DOCUMENT_INDEX:
        return "wrong_document"
    start, end = cite.get("start_block_index"), cite.get("end_block_index")
    if not (_is_int(start) and _is_int(end) and 0 <= start < end <= len(units)):
        return "bad_range"
    cited = cite.get("cited_text")
    if not isinstance(cited, str) or _no_whitespace(cited) != _no_whitespace(
        "".join(units[start:end])
    ):
        return "text_mismatch"
    return Span(start, end)


def value_in_citation(value: str, spans: Sequence[Span], units: Sequence[str]) -> bool:
    """Whether the value appears in the text its spans cite (spec 0008, AC-1).

    The cited units of every span are joined in order; whitespace is deleted
    and both sides are lowercased, so a value split across two units, or
    differing only in case, still matches. It is a plain substring test: it
    catches a citation of the wrong line, not every wrong value.
    """
    cited = "".join("".join(units[span.start : span.end]) for span in spans)
    return _no_whitespace(value).lower() in _no_whitespace(cited).lower()


def _choice_value(name: FieldName, value: str) -> str | None:
    """A choice field's value lowercased and trimmed, or None when it is not
    one of the allowed words. Other fields keep their value as written."""
    allowed = CHOICE_VALUES.get(name)
    if allowed is None:
        return value
    word = value.strip().lower()
    return word if word in allowed else None


def _valid_spans(
    name: FieldName, cites: Sequence[JsonObject], units: Sequence[str], drops: list[Drop]
) -> tuple[Span, ...]:
    """The citations that pass `check_citation`, each range once, in order;
    every one that fails is dropped with its reason."""
    spans: set[Span] = set()
    for cite in cites:
        checked = check_citation(cite, units)
        if isinstance(checked, str):
            drops.append(Drop(name, checked))
        else:
            spans.add(checked)
    return tuple(sorted(spans, key=lambda s: (s.start, s.end)))


def _covered_units(spans: Sequence[Span]) -> set[int]:
    """Every unit position the spans cover; a span over two units gives two."""
    return {p for span in spans for p in range(span.start, span.end)}


def mimics_answer(spans: Sequence[Span], units: Sequence[str]) -> bool:
    """Whether any unit the spans cover holds an answer shaped `field_name:`."""
    return any(ANSWER_SHAPE.search(units[p]) for p in _covered_units(spans))


def _is_plain_absent(value: str) -> bool:
    return not value or value.lower() == _ABSENT


def _unproven(
    name: FieldName, reason: UnprovenReason, drops: list[Drop] | None = None
) -> ParsedField:
    """An absent field that records why the model's answer was dropped, and
    the drop itself when the reason is the field's own (not a citation's)."""
    if drops is not None:
        drops.append(Drop(name, reason.value))
    return ParsedField(name, unproven=reason)


@dataclass(frozen=True)
class _CitedState:
    """A line in the AC-39 shape: its state, the citations of the blocks after
    the word, and the citations of any block that ends before it."""

    state: EvidenceStatus
    cites: list[JsonObject]
    before_word: list[JsonObject]


def _cited_state(line: _Line) -> _CitedState | None:
    """The state of a line that writes one uncited state word, then only cited
    evidence (spec 0011, AC-39), or None for any other line (AC-40).

    After the colon, the uncited text before the first cited non whitespace
    character must be exactly one state word, and every non whitespace
    character after that point must be cited. Whitespace is never cited text,
    so a whitespace only block counts for neither. The state takes the blocks
    that overlap the line after the word; `_attach_citations` has already
    decided which line a block spilling over two lines belongs to.
    """
    text = line.text
    after = text.index(":") + 1
    cited: set[int] = set()  # line positions of cited non whitespace characters
    for block in line.blocks:
        lo, hi = max(block.start - line.start, after), min(block.end - line.start, len(text))
        cited.update(p for p in range(lo, hi) if not text[p].isspace())
    if not cited:
        return None
    first = min(cited)
    state = STATE_WORDS.get(text[after:first].strip().casefold())
    if state is None:
        return None
    if any(not text[p].isspace() and p not in cited for p in range(first, len(text))):
        return None
    word_end = len(text[:first].rstrip())
    cites: list[JsonObject] = []
    before_word: list[JsonObject] = []
    for block in line.blocks:
        (cites if block.end - line.start > word_end else before_word).extend(block.cites)
    return _CitedState(state, cites, before_word)


def _state(
    name: FieldName,
    state: EvidenceStatus,
    cites: Sequence[JsonObject],
    units: Sequence[str],
    drops: list[Drop],
) -> ParsedField:
    """A state answer, kept only with a citation that passes. `conflicting`
    needs its valid citations to cover two or more units. The state word is
    never looked for in the cited text."""
    spans = _valid_spans(name, cites, units, drops)
    if not spans or (state is EvidenceStatus.CONFLICTING and len(_covered_units(spans)) < 2):
        return _unproven(name, UnprovenReason.STATE_WITHOUT_CITATION, drops)
    return ParsedField(name, citations=spans, state=state)


def _field(
    name: FieldName, lines: list[_Line], units: Sequence[str], drops: list[Drop]
) -> ParsedField:
    """One field, decided in spec 0011's order: repeated or plain absent, then
    a state word, then a value through the value and citation checks.

    Citations on a line that cannot give a value are dropped with a reason
    naming the case: `repeated_field`, `empty_value` or `absent_value`, or
    `before_state_word` for a block that ends before an uncited state word
    (only whitespace or the field name can be cited there). A missing line has
    no citations, so it drops nothing. A value the checks
    throw away is stored absent with the reason (`UnprovenReason`); each such
    reason but `repeated_field` is also one field level drop.
    """
    # A repeated line is never guessed between: the field is absent, and
    # unproven unless every line left it empty or said `absent`.
    if len(lines) > 1:
        drops.extend(Drop(name, "repeated_field") for line in lines for _ in line.citations)
        if all(_is_plain_absent(line.value) for line in lines):
            return ParsedField(name)
        return _unproven(name, UnprovenReason.REPEATED_FIELD)
    if not lines:
        return ParsedField(name)
    line = lines[0]
    if _is_plain_absent(line.value):
        reason = "empty_value" if not line.value else "absent_value"
        drops.extend(Drop(name, reason) for _ in line.citations)
        return ParsedField(name)

    # The whole value is a state word (AC-1), or one uncited state word stands
    # before only cited evidence (AC-39). `conflicting.` or `conflicting dates`
    # is a value and takes the value checks.
    state = STATE_WORDS.get(line.value.strip().casefold())
    if state is not None:
        return _state(name, state, line.citations, units, drops)
    cited_state = _cited_state(line)
    if cited_state is not None:
        drops.extend(Drop(name, "before_state_word") for _ in cited_state.before_word)
        return _state(name, cited_state.state, cited_state.cites, units, drops)

    value = _choice_value(name, line.value)
    if value is None:
        return _unproven(name, UnprovenReason.NOT_ALLOWED_VALUE, drops)
    if not line.citations:
        # A usable value with nothing to cite it (none given, or an
        # `ambiguous_block` took them): absent, and counted (spec 0006).
        return _unproven(name, UnprovenReason.UNCITED_VALUE, drops)
    spans = _valid_spans(name, line.citations, units, drops)
    if not spans:
        return _unproven(name, UnprovenReason.ALL_CITATIONS_DROPPED, drops)
    if mimics_answer(spans, units):
        return _unproven(name, UnprovenReason.CITED_LINE_MIMICS_ANSWER, drops)
    # A choice field is one word the document rarely says as written ("self",
    # "yes"), so it skips the containment check and is flagged for a hand
    # check on the review screen instead (CLOSE_LOOK_FIELDS).
    if name not in CHOICE_VALUES and not value_in_citation(value, spans, units):
        return _unproven(name, UnprovenReason.VALUE_NOT_IN_CITATION, drops)
    return ParsedField(name, value, spans)


def attempt_outcome(stop_reason: str | None, parsed: ParsedReply) -> RunOutcome:
    """How a reply ends its attempt, checked in spec order.

    A refusal fails at once; a cut off reply or one with no known field line is
    attempted again. A cut off reply is never read as 19 absent fields. Any
    other stop reason is a normal answer.
    """
    if stop_reason == "refusal":
        return RunOutcome.REFUSED
    if stop_reason == "max_tokens":
        return RunOutcome.TRUNCATED
    if parsed.field_lines == 0:
        return RunOutcome.UNPARSEABLE
    return RunOutcome.SUCCEEDED


def parse_reply(raw: JsonObject, units: Sequence[str]) -> ParsedReply:
    """Read the reply's field lines and keep each value only with a checked citation.

    Every citation or value thrown away is listed in `drops` with its reason,
    so the caller can log it.
    """
    blocks = _text_blocks(raw)
    joined = ""
    cited: list[tuple[int, int, list[JsonObject]]] = []
    for text, cites in blocks:
        if cites:
            cited.append((len(joined), len(joined) + len(text), cites))
        joined += text

    lines = _split_lines(joined)
    ignored = _name_lines(lines)
    drops = _attach_citations(joined, lines, cited)

    by_name: dict[FieldName, list[_Line]] = {}
    for line in lines:
        if line.name is not None:
            by_name.setdefault(line.name, []).append(line)

    fields = [_field(name, by_name.get(name, []), units, drops) for name in FieldName]

    return ParsedReply(
        fields=tuple(fields),
        field_lines=sum(len(v) for v in by_name.values()),
        ignored_lines=ignored,
        drops=tuple(drops),
    )
