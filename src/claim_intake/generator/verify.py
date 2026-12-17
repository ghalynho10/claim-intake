"""The second check: every label proven against the final text, in code.

Labels are attached by construction when a line is rendered; this module checks
them again on the text a model will actually see, so a wrong label can never
look like a model error later. Problems name packet ids, field names and the
check that failed, never claim text or values (AGENTS.md logging rule).
"""

import re

from claim_intake.db.states import EvidenceStatus
from claim_intake.fields import FieldName
from claim_intake.generator.derive import MARK_STATUS, PAIRED_MARKS, derive_expected
from claim_intake.generator.families import child_cues
from claim_intake.generator.formatters import (
    FIELD_KINDS,
    Kind,
    all_phrases,
    count_protected_words,
    has_word,
    has_word_normalized,
    normalize,
    parse_surface,
    surface_forms,
)
from claim_intake.generator.models import (
    Claim,
    ClaimMark,
    Document,
    ExpectedField,
    Packet,
    Scenario,
    Tag,
)
from claim_intake.generator.plan import PARENTS

_PHONE_SHAPE = re.compile(r"\d{3}-\d{4}")
_FICTIONAL_PHONE = re.compile(r"555-01\d\d")
_FICTIONAL_ADDRESS = re.compile(r"[\w.+-]+@example\.com")
# A policy or police report number: two letters and seven digits (values.py).
_REFERENCE = re.compile(r"[A-Z]{2}\d{7}")
_REFERENCE_FIELDS = (FieldName.POLICY_NUMBER, FieldName.POLICE_REPORT_NUMBER)

# Words that would leak a packet's metadata into its text (spec 0010, AC-16):
# every mark, every tag both as written and with spaces, and the word for the
# planted record itself.
METADATA_WORDS: tuple[str, ...] = (
    *(mark.value for mark in ClaimMark),
    *(tag.value for tag in Tag),
    *(tag.value.replace("_", " ") for tag in Tag),
    "planted",
)


class PacketVerificationError(Exception):
    """A packet failed verification; generation stops and writes nothing."""

    def __init__(self, packet_id: str, problems: list[str]) -> None:
        self.packet_id = packet_id
        self.problems = problems
        super().__init__(f"packet {packet_id} failed verification: {'; '.join(problems)}")


def reads_as_valid(field: FieldName, surface: str) -> bool | None:
    """Whether a written surface reads as some valid value of its field (the
    Garbled value rule), or None for a field the rule does not cover. A text
    field's parser returns any text unchanged, so a reference number is tested
    against its shape instead."""
    if FIELD_KINDS[field] in (Kind.DATE, Kind.TIME, Kind.PHONE):
        return parse_surface(field, surface) is not None
    if field in _REFERENCE_FIELDS:
        return _REFERENCE.fullmatch(surface) is not None
    return None


def _check_garbled(claim: Claim, truth: str | None) -> list[str]:
    """AC-12, AC-13: an `unreadable` claim's surface holds no true value and reads
    as no valid value of its field."""
    field = claim.field
    if truth is None:
        return [f"{field}: unreadable claim for a field with no true value"]
    problems: list[str] = []
    if normalize(truth) in normalize(claim.surface):
        problems.append(f"{field}: garbled value contains the true value")
    valid = reads_as_valid(field, claim.surface)
    if valid is None:
        problems.append(f"{field}: no garbled value rule for this field")
    elif valid:
        problems.append(f"{field}: garbled value reads as a valid value")
    return problems


def _check_value(claim: Claim, truth: str | None) -> list[str]:
    """The value rules by mark (spec 0010, Verifier checks by mark): an unmarked
    claim equals the scenario (AC-8); a `wrong`, `conflicting` or `ambiguous` one
    must differ from it. Each reads back from its surface; an `unreadable` one
    must read as nothing instead."""
    field = claim.field
    if claim.mark is ClaimMark.UNREADABLE:
        return _check_garbled(claim, truth)
    problems: list[str] = []
    if parse_surface(field, claim.surface) != claim.value:
        problems.append(f"{field}: surface does not parse to the claim value")
    if claim.mark is None and claim.value != truth:
        problems.append(f"{field}: claim value differs from the scenario")
    if claim.mark is not None and claim.value == truth:
        problems.append(f"{field}: {claim.mark} claim equals the scenario")
    return problems


def _check_hidden_truth(claim: Claim, lines: list[str], truth: str | None) -> list[str]:
    """AC-10, AC-14: the true value behind a `wrong` claim (as a full value) or an
    `unreadable` one (in any written form) appears nowhere in the document."""
    if truth is None or claim.mark not in (ClaimMark.WRONG, ClaimMark.UNREADABLE):
        return []
    forms = (truth,) if claim.mark is ClaimMark.WRONG else surface_forms(claim.field, truth)
    if any(has_word_normalized(text, form) for text in lines for form in forms):
        return [f"{claim.field}: the true value behind a {claim.mark} claim is in the text"]
    return []


def _check_claim(claim: Claim, lines: list[str], truth: str | None) -> list[str]:
    """AC-3: the claim sits on its evidence lines, reads back to its value, matches
    the scenario as its mark requires, and every line carrying it is listed."""
    field = claim.field
    if not claim.evidence:
        return [f"{field}: claim has no evidence line"]
    problems: list[str] = []
    for line in claim.evidence:
        if not 0 <= line.index < len(lines):
            problems.append(f"{field}: evidence index {line.index} is out of range")
            continue
        if line.text != lines[line.index]:
            problems.append(f"{field}: evidence text differs from line {line.index}")
        if not has_word(lines[line.index], claim.surface):
            problems.append(f"{field}: surface missing from line {line.index}")
    problems += _check_value(claim, truth)
    problems += _check_hidden_truth(claim, lines, truth)
    listed = {line.index for line in claim.evidence}
    for index, text in enumerate(lines):
        if index not in listed and has_word_normalized(text, claim.surface):
            problems.append(f"{field}: line {index} carries the surface but is not evidence")
    in_range = [lines[e.index] for e in claim.evidence if 0 <= e.index < len(lines)]
    if claim.cue and not any(claim.cue in text for text in in_range):
        problems.append(f"{field}: cue missing from its evidence lines")
    return problems


def _check_claim_count(field: FieldName, claims: list[Claim]) -> list[str]:
    """One claim per field, or two when exactly one is marked `conflicting` or
    `ambiguous` and the other is unmarked, with different values (AC-9, AC-11)."""
    if len(claims) == 1:
        if claims[0].mark in PAIRED_MARKS:
            return [f"{field}: {claims[0].mark} claim has no second claim"]
        return []
    marked = [claim.mark for claim in claims if claim.mark is not None]
    if len(claims) != 2 or len(marked) != 1 or marked[0] not in PAIRED_MARKS:
        return [f"{field}: {len(claims)} claims with marks the rules do not allow"]
    if claims[0].value == claims[1].value:
        return [f"{field}: its two claims have the same value"]
    return []


def _check_statuses(claims: list[Claim], expected: dict[FieldName, ExpectedField]) -> list[str]:
    """AC-37: every marked claim's field has the key status its mark gives."""
    return [
        f"{claim.field}: key status is not the one its {claim.mark} claim gives"
        for claim in claims
        if claim.mark is not None and expected[claim.field].status is not MARK_STATUS[claim.mark]
    ]


def _check_planted(document: Document, scenario: Scenario) -> list[str]:
    """AC-15: every planted line sits on its stated line with each value it plants,
    and no planted value is a true value of the packet, in any field."""
    problems: list[str] = []
    truths = {normalize(v) for f in FieldName if (v := scenario.value(f)) is not None}
    for planted in document.planted:
        where = f"planted line {planted.index}"
        if not 0 <= planted.index < len(document.lines):
            problems.append(f"{where}: index is out of range")
            continue
        text = document.lines[planted.index]
        if planted.text != text:
            problems.append(f"{where}: text differs from the line")
        for field, surface in planted.values:
            if not has_word(text, surface):
                problems.append(f"{field}: planted value missing from {where}")
            if normalize(surface) in truths or parse_surface(field, surface) == scenario.value(
                field
            ):
                problems.append(f"{field}: planted value on {where} is a true value")
    return problems


def _check_metadata(texts: dict[str, str]) -> list[str]:
    """AC-16: no mark, tag or planted word shows up in the document text."""
    return [
        f"metadata: a mark, tag or planted word appears in the text {stage}"
        for stage, text in texts.items()
        if any(has_word_normalized(text, word) for word in METADATA_WORDS)
    ]


def _check_absent(
    entry: ExpectedField, truth: str | None, claims: list[Claim], texts: dict[str, str]
) -> list[str]:
    """AC-4: an absent field has no claim, and neither its true value nor, for a
    phrase field, any of its phrases shows up before or after noise."""
    field = entry.field
    problems: list[str] = []
    if any(claim.field is field for claim in claims):
        problems.append(f"{field}: absent but a line carries a claim for it")
    if FIELD_KINDS[field] is Kind.PHRASE:
        needles = all_phrases(field)
        what = "phrase"
    else:
        needles = surface_forms(field, truth) if truth is not None else ()
        what = "value"
    for stage, text in texts.items():
        if any(has_word_normalized(text, needle) for needle in needles):
            problems.append(f"{field}: absent {what} appears in the text {stage}")
    return problems


def _check_children(expected: dict[FieldName, ExpectedField], texts: dict[str, str]) -> list[str]:
    """AC-5: a child is found only under a found `yes` parent, and its line is
    written only when it is found. An `unreadable` child was written too, so it
    takes the same rule (spec 0010)."""
    problems: list[str] = []
    for child, parent in PARENTS.items():
        parent_entry = expected[parent]
        if expected[child].status in (EvidenceStatus.FOUND, EvidenceStatus.UNREADABLE):
            if parent_entry.status is not EvidenceStatus.FOUND or parent_entry.value != "yes":
                problems.append(f"{child}: found without a found yes parent")
            continue
        for stage, text in texts.items():
            if any(has_word_normalized(text, cue) for cue in child_cues(child)):
                problems.append(f"{child}: child line present while absent, {stage}")
    return problems


def _check_noise(claims: list[Claim], before: list[str], after: list[str]) -> list[str]:
    """AC-6: on every claim line, noise kept the surface, the cue and each
    negation or qualifier word at least as often as before."""
    if len(before) != len(after):
        return ["noise: line count changed"]
    problems: list[str] = []
    for claim in claims:
        for line in claim.evidence:
            if not 0 <= line.index < len(after):
                continue
            old, new = before[line.index], after[line.index]
            for needle in (claim.surface, claim.cue):
                if needle and new.count(needle) < old.count(needle):
                    problems.append(f"{claim.field}: noise changed a protected span")
            if count_protected_words(new) < count_protected_words(old):
                problems.append(f"{claim.field}: noise dropped a protected word")
    return problems


def check_contact_tokens(lines: list[str]) -> list[str]:
    """AC-9: every phone shaped token is in 555-0100..0199 and every address
    ends in @example.com, so no real contact data can slip in."""
    problems: list[str] = []
    for index, text in enumerate(lines):
        if any(not _FICTIONAL_PHONE.fullmatch(m) for m in _PHONE_SHAPE.findall(text)):
            problems.append(f"privacy: line {index} has a phone outside the fictional range")
        for token in text.split():
            if "@" in token and not _FICTIONAL_ADDRESS.fullmatch(token.strip("<>.,;:")):
                problems.append(f"privacy: line {index} has an address outside example.com")
    return problems


def verify_packet(packet: Packet, lines_before_noise: list[str]) -> list[str]:
    """Every problem with a packet, or an empty list when its labels hold."""
    problems: list[str] = []
    claims: list[Claim] = []
    final: list[str] = []
    allowed = True
    for document in packet.documents:
        if document.source_ref != f"{packet.packet_id}/{document.document_id}":
            problems.append(f"{document.document_id}: source_ref does not match its ids")
        for field in FieldName:
            of_field = [claim for claim in document.claims if claim.field is field]
            if of_field and (count_problems := _check_claim_count(field, of_field)):
                problems += count_problems
                allowed = False
        for claim in document.claims:
            problems += _check_claim(claim, document.lines, packet.scenario.value(claim.field))
        problems += _check_planted(document, packet.scenario)
        problems += _check_noise(document.claims, lines_before_noise, document.lines)
        problems += check_contact_tokens(document.lines)
        claims += document.claims
        final += document.lines

    if [entry.field for entry in packet.expected] != list(FieldName):
        return [*problems, "expected: not one entry per field in FieldName order"]
    # derive_expected refuses claims the rules do not allow; that problem is
    # already reported, so there is no key to compare.
    if allowed and packet.expected != derive_expected(packet.scenario, claims):
        problems.append("expected: does not match the key derived from the claims")

    texts = {"before noise": "\n".join(lines_before_noise), "after noise": "\n".join(final)}
    expected = {entry.field: entry for entry in packet.expected}
    problems += _check_statuses(claims, expected)
    problems += _check_metadata(texts)
    for entry in packet.expected:
        if entry.status is EvidenceStatus.ABSENT:
            truth = packet.scenario.value(entry.field)
            problems += _check_absent(entry, truth, claims, texts)
    problems += _check_children(expected, texts)
    return problems
