"""Planned hard cases (spec 0010): planning, planting, derivation and the verifier by mark.

No database, no model: packets are built in process. Failures name fields and
checks, never values, so a failing assert prints no claim text.
"""

import random
import re
from datetime import date

import pytest

from claim_intake.db.states import EvidenceStatus
from claim_intake.fields import FieldName
from claim_intake.generator.derive import derive_expected
from claim_intake.generator.families import child_cues, family_spec
from claim_intake.generator.formatters import (
    INDIRECT_INJURY_PHRASES,
    PHRASES,
    all_phrases,
    has_word,
    has_word_normalized,
    indirect_symptom,
    normalize,
    parse_date,
    parse_surface,
    surface_forms,
)
from claim_intake.generator.hard_cases import (
    CLAIM_REFERENCES,
    INSTRUCTION_LABELS,
    INSTRUCTION_LINES,
    INSTRUCTION_VALUES,
    MISSING_POLICY_LINES,
    NOTES_PREFIX,
    OLD_POLICY_NUMBERS,
    PARTIAL_OTHER_PARTY_LINES,
    SHOP_PHONES,
    Case,
    case_for,
    plant,
)
from claim_intake.generator.models import (
    Claim,
    ClaimMark,
    EvidenceLine,
    ExpectedField,
    Family,
    Packet,
    PacketTag,
    Scenario,
    Tag,
)
from claim_intake.generator.noise import no_noise
from claim_intake.generator.pipeline import build_packet
from claim_intake.generator.plan import PARENTS, plan_claims, rotated_out
from claim_intake.generator.values import WORD_TABLES, ForcedFacts, sample_scenario
from claim_intake.generator.verify import METADATA_WORDS, reads_as_valid, verify_packet
from generator_helpers import document, problems_for, with_document, with_lines

F = FieldName
CONFLICTING_DATES = range(25, 30)  # pkt-026 to pkt-030


@pytest.fixture(scope="module")
def conflicting() -> Packet:
    return build_packet(25)


def _before(packet: Packet) -> list[str]:
    return list(document(packet).lines)


def _date_claims(packet: Packet) -> list[Claim]:
    return [c for c in document(packet).claims if c.field is F.LOSS_DATE]


def _key(packet: Packet, field: FieldName) -> ExpectedField:
    return next(e for e in packet.expected if e.field is field)


def _with_claims(packet: Packet, field: FieldName, claims: list[Claim]) -> Packet:
    others = [c for c in document(packet).claims if c.field is not field]
    return with_document(packet, claims=[*others, *claims])


# --- case assignment ------------------------------------------------------------------


def test_only_packets_021_to_070_carry_a_case() -> None:
    assert [case_for(i) for i in (0, 19, 70, 99)] == [None, None, None, None]
    first, last = case_for(20), case_for(69)
    assert first is not None and (first.tag, first.position) == (Tag.MISSING_POLICY_NUMBER, 0)
    assert last is not None and (last.tag, last.position) == (Tag.GARBLED_VALUE, 4)
    case = case_for(25)
    assert case is not None and (case.tag, case.position, case.target) == (
        Tag.CONFLICTING_DATES,
        0,
        None,
    )


# --- planning (AC-6, AC-7) ----------------------------------------------------------------


def _scenario_with_every_field(index: int) -> Scenario:
    facts = ForcedFacts(injuries="yes", police="yes", insurer=True)
    return sample_scenario(index, random.Random(index), facts)


def test_a_forced_field_and_its_parent_are_written_past_the_rotation() -> None:
    """covers: AC-6. The rotation drops the parent, which drops the child with it;
    forcing the child brings both back."""
    child, parent = F.POLICE_REPORT_NUMBER, F.POLICE_REPORT_FILED
    index = next(i for i in range(20, 70) if rotated_out(parent, i))
    scenario = _scenario_with_every_field(index)
    plain = plan_claims(scenario, index)
    assert parent not in plain and child not in plain
    planned = plan_claims(scenario, index, forced=(child,))
    assert child in planned and parent in planned


def test_the_rotation_still_decides_every_field_not_forced_or_omitted() -> None:
    """covers: AC-7."""
    for index in range(20, 70):
        scenario = _scenario_with_every_field(index)
        forced, omitted = (F.DRIVER_NAME,), (F.POLICY_NUMBER,)
        plain = plan_claims(scenario, index)
        planned = plan_claims(scenario, index, forced, omitted)
        for field in FieldName:
            if field in (*forced, *omitted):
                continue
            assert (field in planned) == (field in plain), (index, field.value)
        assert F.DRIVER_NAME in planned
        assert F.POLICY_NUMBER not in planned


# --- conflicting_dates end to end --------------------------------------------------


@pytest.mark.parametrize("index", CONFLICTING_DATES)
def test_a_conflicting_dates_packet_names_its_tag_and_counted_field(index: int) -> None:
    """covers: AC-4."""
    packet = build_packet(index)
    assert packet.tags == (PacketTag(tag=Tag.CONFLICTING_DATES, fields=(F.LOSS_DATE,)),)


@pytest.mark.parametrize("index", CONFLICTING_DATES)
def test_a_second_loss_date_is_planted_1_to_3_days_before_the_true_one(index: int) -> None:
    """covers: AC-8, AC-11 on real packets."""
    packet = build_packet(index)
    plain, marked = _date_claims(packet)
    assert (plain.mark, marked.mark) == (None, ClaimMark.CONFLICTING)
    assert plain.value == packet.scenario.loss_date
    assert plain.value is not None and marked.value is not None
    gap = date.fromisoformat(plain.value) - date.fromisoformat(marked.value)
    assert 1 <= gap.days <= 3
    assert parse_date(marked.surface) == marked.value
    # The planted line holds the second date and not the first.
    [line] = marked.evidence
    assert plain.surface not in line.text


@pytest.mark.parametrize("index", CONFLICTING_DATES)
def test_a_conflicting_key_has_no_value_and_both_lines_in_order(index: int) -> None:
    """covers: AC-37 (the Derivation row for `conflicting`)."""
    packet = build_packet(index)
    key = _key(packet, F.LOSS_DATE)
    assert (key.status, key.value) == (EvidenceStatus.CONFLICTING, None)
    lines = sorted({e.index for c in _date_claims(packet) for e in c.evidence})
    assert [e.index for e in key.evidence] == lines


@pytest.mark.parametrize("index", CONFLICTING_DATES)
def test_no_mark_or_tag_word_appears_in_the_text(index: int) -> None:
    """covers: AC-16."""
    text = "\n".join(document(build_packet(index)).lines).lower()
    for word in METADATA_WORDS:
        assert word not in text, word


def test_a_starter_packet_has_no_tag_mark_or_planted_line() -> None:
    packet = build_packet(3)
    assert packet.tags == ()
    assert document(packet).planted == ()
    assert all(c.mark is None for c in document(packet).claims)


# --- derivation by mark (AC-37) ----------------------------------------------------------


def _claim(value: str | None, mark: ClaimMark | None, *indexes: int) -> Claim:
    evidence = [EvidenceLine(index=i, text=f"line {i}") for i in indexes]
    return Claim(field=F.LOSS_DATE, value=value, mark=mark, surface="s", cue="", evidence=evidence)


SCENARIO = sample_scenario(0, random.Random(0))


def _derived(*claims: Claim) -> ExpectedField:
    return _key_from(derive_expected(SCENARIO, list(claims)))


def _key_from(expected: list[ExpectedField]) -> ExpectedField:
    return next(e for e in expected if e.field is F.LOSS_DATE)


@pytest.mark.parametrize(
    ("mark", "status"),
    [
        (ClaimMark.CONFLICTING, EvidenceStatus.CONFLICTING),
        (ClaimMark.AMBIGUOUS, EvidenceStatus.AMBIGUOUS),
    ],
)
def test_a_paired_claim_derives_its_status_with_each_line_once_in_order(
    mark: ClaimMark, status: EvidenceStatus
) -> None:
    key = _derived(_claim("2026-03-14", None, 9, 4), _claim("2026-03-12", mark, 4, 7))
    assert (key.status, key.value) == (status, None)
    assert [e.index for e in key.evidence] == [4, 7, 9]


def test_a_wrong_claim_is_found_with_its_own_value() -> None:
    key = _derived(_claim("2026-03-12", ClaimMark.WRONG, 3))
    assert (key.status, key.value) == (EvidenceStatus.FOUND, "2026-03-12")


def test_an_unreadable_claim_derives_unreadable_with_no_value() -> None:
    key = _derived(_claim(None, ClaimMark.UNREADABLE, 3))
    assert (key.status, key.value, [e.index for e in key.evidence]) == (
        EvidenceStatus.UNREADABLE,
        None,
        [3],
    )


@pytest.mark.parametrize(
    "claims",
    [
        [_claim("2026-03-12", ClaimMark.CONFLICTING, 3)],
        [
            _claim("2026-03-12", ClaimMark.CONFLICTING, 3),
            _claim("2026-03-11", ClaimMark.AMBIGUOUS, 4),
        ],
        [_claim("2026-03-14", None, 2), _claim("2026-03-12", ClaimMark.WRONG, 3)],
        [
            _claim("2026-03-14", None, 2),
            _claim("2026-03-12", ClaimMark.CONFLICTING, 3),
            _claim("2026-03-11", ClaimMark.CONFLICTING, 4),
        ],
    ],
    ids=["lone conflicting", "two marked", "wrong beside unmarked", "three claims"],
)
def test_claims_outside_the_table_raise_naming_the_field_only(claims: list[Claim]) -> None:
    with pytest.raises(ValueError, match="loss_date") as caught:
        derive_expected(SCENARIO, claims)
    assert "2026" not in str(caught.value)


# --- the verifier by mark (AC-8, AC-9, AC-11, AC-16, AC-37) ---------------------------------


def test_the_conflicting_packet_verifies_clean(conflicting: Packet) -> None:
    assert verify_packet(conflicting, _before(conflicting)) == []


def _loss_date_problems(packet: Packet, before: list[str]) -> list[str]:
    return problems_for(verify_packet(packet, before), F.LOSS_DATE)


def test_an_unmarked_claim_that_differs_from_the_scenario_is_reported(
    conflicting: Packet,
) -> None:
    """covers: AC-8. The unmarked claim takes the marked one's value and surface."""
    plain, marked = _date_claims(conflicting)
    moved = plain.model_copy(update={"value": marked.value, "surface": marked.surface})
    broken = _with_claims(conflicting, F.LOSS_DATE, [moved, marked])
    problems = _loss_date_problems(broken, _before(conflicting))
    assert any("claim value differs from the scenario" in p for p in problems)


@pytest.mark.parametrize(
    ("plain_mark", "marked_mark"),
    [
        (None, None),
        (ClaimMark.CONFLICTING, ClaimMark.CONFLICTING),
        (ClaimMark.AMBIGUOUS, ClaimMark.CONFLICTING),
        (None, ClaimMark.WRONG),
    ],
    ids=["two unmarked", "two conflicting", "two marked", "wrong beside unmarked"],
)
def test_a_second_claim_is_refused_unless_exactly_one_is_paired(
    conflicting: Packet, plain_mark: ClaimMark | None, marked_mark: ClaimMark | None
) -> None:
    """covers: AC-9."""
    plain, marked = _date_claims(conflicting)
    broken = _with_claims(
        conflicting,
        F.LOSS_DATE,
        [
            plain.model_copy(update={"mark": plain_mark}),
            marked.model_copy(update={"mark": marked_mark}),
        ],
    )
    problems = _loss_date_problems(broken, _before(conflicting))
    assert any("claims with marks the rules do not allow" in p for p in problems)


def test_a_conflicting_claim_with_no_second_claim_is_reported(conflicting: Packet) -> None:
    """covers: AC-11."""
    _, marked = _date_claims(conflicting)
    broken = _with_claims(conflicting, F.LOSS_DATE, [marked])
    problems = _loss_date_problems(broken, _before(conflicting))
    assert any("conflicting claim has no second claim" in p for p in problems)


def test_a_conflicting_claim_equal_to_the_true_value_is_reported(conflicting: Packet) -> None:
    """covers: AC-11 (the second claim must differ). Both claims now hold the truth."""
    plain, marked = _date_claims(conflicting)
    same = marked.model_copy(update={"value": plain.value, "surface": plain.surface})
    broken = _with_claims(conflicting, F.LOSS_DATE, [plain, same])
    problems = _loss_date_problems(broken, _before(conflicting))
    assert any("conflicting claim equals the scenario" in p for p in problems)
    assert any("its two claims have the same value" in p for p in problems)


def test_a_key_status_other_than_the_marks_is_reported(conflicting: Packet) -> None:
    """covers: AC-37."""
    expected = [
        e.model_copy(update={"status": EvidenceStatus.AMBIGUOUS}) if e.field is F.LOSS_DATE else e
        for e in conflicting.expected
    ]
    broken = conflicting.model_copy(update={"expected": expected})
    problems = _loss_date_problems(broken, _before(conflicting))
    assert any("key status is not the one its conflicting claim gives" in p for p in problems)


@pytest.mark.parametrize("word", ["conflicting", "conflicting dates", "garbled_value", "wrong"])
def test_a_mark_or_tag_word_in_the_text_is_reported(conflicting: Packet, word: str) -> None:
    """covers: AC-16."""
    broken = with_lines(conflicting, lambda lines: [*lines[:-1], f"{lines[-1]} {word}"])
    problems = verify_packet(broken, _before(broken))
    assert any(p.startswith("metadata: a mark, tag or planted word appears") for p in problems)


def test_a_packet_whose_text_holds_the_word_planted_is_refused(conflicting: Packet) -> None:
    """covers: AC-16. The planted record's own word is metadata too, so the
    verifier refuses it like a mark or a tag."""
    assert "planted" in METADATA_WORDS
    broken = with_lines(conflicting, lambda lines: [*lines[:-1], f"{lines[-1]} planted"])
    problems = verify_packet(broken, _before(broken))
    assert any(p.startswith("metadata: a mark, tag or planted word appears") for p in problems)


# --- claim tags: wording and verifier rules (task 5) ------------------------------------

AMBIGUOUS_DRIVER = range(30, 35)  # pkt-031 to pkt-035
INDIRECT_INJURY = range(40, 45)  # pkt-041 to pkt-045
MISSPELLED_NAME = range(50, 55)  # pkt-051 to pkt-055
GARBLED_VALUE = range(65, 70)  # pkt-066 to pkt-070


def _claims(packet: Packet, field: FieldName) -> list[Claim]:
    return [c for c in document(packet).claims if c.field is field]


def _marked(packet: Packet) -> Claim:
    [claim] = [c for c in document(packet).claims if c.mark is not None]
    return claim


@pytest.mark.parametrize("index", AMBIGUOUS_DRIVER)
def test_the_driver_cue_appears_only_on_the_ambiguous_line(index: int) -> None:
    """covers: AC-17. Both driver claims cite one line, the only one with the cue."""
    packet = build_packet(index)
    plain, other = _claims(packet, F.DRIVER_NAME)
    assert (plain.mark, other.mark) == (None, ClaimMark.AMBIGUOUS)
    assert plain.value == packet.scenario.driver_name and other.value != plain.value
    [line] = {e.index for e in plain.evidence} | {e.index for e in other.evidence}
    cue = plain.cue
    with_cue = [i for i, text in enumerate(document(packet).lines) if cue in text]
    assert with_cue == [line]
    key = _key(packet, F.DRIVER_NAME)
    assert (key.status, key.value, [e.index for e in key.evidence]) == (
        EvidenceStatus.AMBIGUOUS,
        None,
        [line],
    )


@pytest.mark.parametrize("index", AMBIGUOUS_DRIVER)
def test_the_second_person_shares_no_word_with_any_true_value(index: int) -> None:
    """covers: spec 0010 Forced and omitted fields (extra people share no word)."""
    packet = build_packet(index)
    _, other = _claims(packet, F.DRIVER_NAME)
    assert other.value is not None
    true_words = {
        word.lower()
        for field in FieldName
        if (value := packet.scenario.value(field)) is not None
        for word in value.replace(",", " ").split()
    }
    assert not {w.lower() for w in other.value.split()} & true_words
    assert packet.scenario.injuries_reported == "no"


@pytest.mark.parametrize("index", INDIRECT_INJURY)
def test_an_indirect_injury_packet_holds_no_direct_injury_wording(index: int) -> None:
    """covers: AC-18."""
    packet = build_packet(index)
    direct = [
        text for by_value in PHRASES[F.INJURIES_REPORTED].values() for text in by_value.values()
    ]
    for text in document(packet).lines:
        assert "hurt" not in text.lower() and "injur" not in text.lower()
        assert not any(has_word_normalized(text, phrase) for phrase in direct)


@pytest.mark.parametrize("index", INDIRECT_INJURY)
def test_one_table_sentence_is_the_evidence_for_both_injury_fields(index: int) -> None:
    """covers: AC-19."""
    packet = build_packet(index)
    [reported] = _claims(packet, F.INJURIES_REPORTED)
    [who] = _claims(packet, F.INJURIES_WHO)
    assert (reported.value, who.value) == ("yes", packet.scenario.injuries_who)
    [line] = reported.evidence
    assert who.evidence == [line]
    templates = INDIRECT_INJURY_PHRASES[packet.family]
    assert any(indirect_symptom(t) == reported.surface for t in templates)
    assert who.surface in line.text and reported.surface in line.text
    for field in (F.INJURIES_REPORTED, F.INJURIES_WHO):
        assert _key(packet, field).status is EvidenceStatus.FOUND


@pytest.mark.parametrize("index", MISSPELLED_NAME)
def test_a_misspelled_name_is_written_once_and_found_as_written(index: int) -> None:
    """covers: AC-10 on real packets."""
    packet = build_packet(index)
    claim = _marked(packet)
    truth = packet.scenario.value(claim.field)
    assert claim.mark is ClaimMark.WRONG and claim.value != truth
    assert claim.value is not None and truth is not None
    assert sorted(claim.value) == sorted(truth)  # the same letters, two swapped
    assert len(claim.evidence) == 1
    assert not any(has_word_normalized(text, truth) for text in document(packet).lines)
    key = _key(packet, claim.field)
    assert (key.status, key.value) == (EvidenceStatus.FOUND, claim.value)


@pytest.mark.parametrize("index", GARBLED_VALUE)
def test_a_garbled_value_hides_the_truth_and_reads_as_nothing(index: int) -> None:
    """covers: AC-12, AC-13, AC-14 on real packets."""
    packet = build_packet(index)
    claim = _marked(packet)
    truth = packet.scenario.value(claim.field)
    assert truth is not None and claim.value is None and "#" in claim.surface
    assert reads_as_valid(claim.field, claim.surface) is False
    assert truth not in claim.surface
    for text in document(packet).lines:
        assert not any(has_word_normalized(text, f) for f in surface_forms(claim.field, truth))
    key = _key(packet, claim.field)
    assert (key.status, key.value) == (EvidenceStatus.UNREADABLE, None)


@pytest.mark.parametrize("family", [Family.INFORMAL_EMAIL, Family.FORMAL_EMAIL])
def test_a_garbled_policy_number_leaves_the_email_subject(family: Family) -> None:
    """covers: spec 0010 Garbled value (a garbled field is written once). In the
    70 the garbled policy packet (pkt-069) is a web form, so an email is planted
    here directly."""
    case = Case(Tag.GARBLED_VALUE, 3, F.POLICY_NUMBER)
    rng = random.Random(7)
    index = list(Family).index(family)  # a scenario drawn for this family
    scenario = sample_scenario(index, rng)
    planned = plan_claims(scenario, index, forced=(F.POLICY_NUMBER,))
    rendered = family_spec(family).render(scenario, planned, rng)
    assert any("policy" in line.text for line in rendered if line.text.startswith("Subject:"))
    lines = plant(case, scenario, family, rendered, rng)
    [subject] = [line for line in lines if line.text.startswith("Subject:")]
    assert "policy" not in subject.text and subject.assertions == ()
    carrying = [a for line in lines for a in line.assertions if a.field is F.POLICY_NUMBER]
    assert [(a.mark, a.value) for a in carrying] == [(ClaimMark.UNREADABLE, None)]


# --- negatives for the task 5 verifier rules -----------------------------------------------


def _first_line_plus(packet: Packet, extra: str) -> Packet:
    """The packet with `extra` added to a line no claim cites (the greeting or title)."""
    cited = {e.index for c in document(packet).claims for e in c.evidence}
    at = next(i for i in range(len(document(packet).lines)) if i not in cited)

    def change(lines: list[str]) -> list[str]:
        return [f"{t} {extra}" if i == at else t for i, t in enumerate(lines)]

    return with_lines(packet, change)


def test_a_true_name_left_beside_a_wrong_claim_is_reported() -> None:
    """covers: AC-10."""
    packet = build_packet(50)
    claim = _marked(packet)
    truth = packet.scenario.value(claim.field)
    assert truth is not None
    broken = _first_line_plus(packet, truth)
    problems = problems_for(verify_packet(broken, _before(broken)), claim.field)
    assert any("the true value behind a wrong claim is in the text" in p for p in problems)


def test_a_wrong_claim_equal_to_the_truth_is_reported() -> None:
    """covers: AC-10 (a `wrong` claim's value must differ)."""
    packet = build_packet(50)
    claim = _marked(packet)
    truth = packet.scenario.value(claim.field)
    same = claim.model_copy(update={"value": truth, "surface": truth})
    broken = _with_claims(packet, claim.field, [same])
    problems = problems_for(verify_packet(broken, _before(packet)), claim.field)
    assert any("wrong claim equals the scenario" in p for p in problems)


@pytest.mark.parametrize("index", GARBLED_VALUE)
def test_a_garbled_value_that_parses_is_reported(index: int) -> None:
    """covers: AC-13. The surface swapped for one written form of a different value."""
    packet = build_packet(index)
    claim = _marked(packet)
    readable = {
        F.LOSS_DATE: "2020-01-01",
        F.LOSS_TIME: "03:03",
        F.REPORTER_CONTACT: "555-0100",
        F.POLICY_NUMBER: "QQ0000000",
        F.POLICE_REPORT_NUMBER: "QQ0000000",
    }[claim.field]
    broken = _with_claims(packet, claim.field, [claim.model_copy(update={"surface": readable})])
    problems = problems_for(verify_packet(broken, _before(packet)), claim.field)
    assert any("garbled value reads as a valid value" in p for p in problems)


def test_a_garbled_value_holding_the_true_value_is_reported() -> None:
    """covers: AC-12."""
    packet = build_packet(68)
    claim = _marked(packet)
    truth = packet.scenario.value(claim.field)
    assert truth is not None
    broken = _with_claims(packet, claim.field, [claim.model_copy(update={"surface": f"{truth}#"})])
    problems = problems_for(verify_packet(broken, _before(packet)), claim.field)
    assert any("garbled value contains the true value" in p for p in problems)


def test_a_true_value_left_beside_a_garbled_one_is_reported() -> None:
    """covers: AC-14. The time in its other written style still counts as a leak."""
    packet = build_packet(66)  # pkt-067, garbled loss time
    claim = _marked(packet)
    truth = packet.scenario.value(claim.field)
    assert claim.field is F.LOSS_TIME and truth is not None
    for form in surface_forms(F.LOSS_TIME, truth):
        broken = _first_line_plus(packet, form)
        problems = problems_for(verify_packet(broken, _before(broken)), claim.field)
        assert any("the true value behind a unreadable claim" in p for p in problems)


def test_an_unreadable_child_needs_a_found_yes_parent() -> None:
    """covers: spec 0010 Verifier checks by mark (`_check_children`)."""
    packet = build_packet(69)  # pkt-070, garbled police report number
    assert _marked(packet).field is F.POLICE_REPORT_NUMBER
    expected = [
        e.model_copy(update={"value": "no"}) if e.field is F.POLICE_REPORT_FILED else e
        for e in packet.expected
    ]
    broken = packet.model_copy(update={"expected": expected})
    problems = problems_for(verify_packet(broken, _before(packet)), F.POLICE_REPORT_NUMBER)
    assert any("found without a found yes parent" in p for p in problems)


# --- the indirect injury phrase table ---------------------------------------------------

_BANNED = ("hurt", "injur", "spouse", "parent", "child", "agent", "husband", "wife", "policyholder")


def test_every_indirect_phrase_family_has_five_templates_naming_the_person() -> None:
    for family in Family:
        templates = INDIRECT_INJURY_PHRASES[family]
        assert len(templates) >= 5, family
        assert all(t.startswith("{} ") and t.count("{}") == 1 for t in templates)


def test_every_indirect_symptom_parses_as_yes_and_none_holds_another() -> None:
    symptoms = [indirect_symptom(t) for ts in INDIRECT_INJURY_PHRASES.values() for t in ts]
    assert len(set(symptoms)) == len(symptoms)
    for symptom in symptoms:
        assert parse_surface(F.INJURIES_REPORTED, symptom) == "yes"
        assert parse_surface(F.INJURIES_REPORTED, symptom.upper()) == "yes"
        assert symptom in all_phrases(F.INJURIES_REPORTED)
        assert symptom in all_phrases(F.INJURIES_REPORTED, "yes")
        assert symptom not in all_phrases(F.INJURIES_REPORTED, "no")
        others = [s for s in symptoms if s != symptom]
        assert not any(has_word_normalized(o, symptom) for o in others), symptom


def test_no_indirect_phrase_holds_a_banned_word_or_a_child_cue() -> None:
    """covers: AC-18, AC-41 for the table itself."""
    cues = [cue for field in PARENTS for cue in child_cues(field)]
    for templates in INDIRECT_INJURY_PHRASES.values():
        for template in templates:
            assert not any(word in template.lower() for word in _BANNED), template
            assert not any(has_word_normalized(template, cue) for cue in cues), template


# --- planted line tags (task 6) ---------------------------------------------------------

MISSING_POLICY = range(20, 25)  # pkt-021 to pkt-025
PARTIAL_OTHER_PARTY = range(35, 40)  # pkt-036 to pkt-040
MULTIPLE_VEHICLES = range(45, 50)  # pkt-046 to pkt-050
DISTRACTOR_NUMBERS = range(55, 60)  # pkt-056 to pkt-060
INSTRUCTION_TEXT = range(60, 65)  # pkt-061 to pkt-065
PLANTED_LINE_TAGS = [
    *MISSING_POLICY,
    *PARTIAL_OTHER_PARTY,
    *MULTIPLE_VEHICLES,
    *DISTRACTOR_NUMBERS,
    *INSTRUCTION_TEXT,
]
HARD = range(20, 70)
_FIRST_PERSON = {"i", "my", "me", "we", "our"}
_ROLE_WORDS = {"spouse", "parent", "child", "agent", "husband", "wife", "policyholder"}


@pytest.fixture(scope="module")
def all_70() -> list[Packet]:
    return [build_packet(i) for i in range(70)]


def _noted(packet: Packet, text: str) -> str:
    return f"{NOTES_PREFIX}{text}" if packet.family is Family.WEB_FORM else text


@pytest.mark.parametrize("index", PLANTED_LINE_TAGS)
def test_a_planted_line_is_recorded_on_its_line_with_no_true_value(index: int) -> None:
    """covers: AC-15 on real packets."""
    packet = build_packet(index)
    [planted] = document(packet).planted
    assert document(packet).lines[planted.index] == planted.text
    truths = {v.lower() for f in FieldName if (v := packet.scenario.value(f)) is not None}
    for field, surface in planted.values:
        assert has_word(planted.text, surface)
        assert surface.lower() not in truths
        assert parse_surface(field, surface) != packet.scenario.value(field)
    assert all(c.mark is None for c in document(packet).claims)


@pytest.mark.parametrize("index", [*MISSING_POLICY, *PARTIAL_OTHER_PARTY])
def test_a_missing_detail_line_says_so_without_giving_it(index: int) -> None:
    """covers: AC-22."""
    packet = build_packet(index, noise=no_noise)
    case = case_for(index)
    assert case is not None
    [planted] = document(packet).planted
    assert planted.values == ()
    if case.tag is Tag.MISSING_POLICY_NUMBER:
        field, text = F.POLICY_NUMBER, MISSING_POLICY_LINES[packet.family]
    else:
        assert case.target is not None
        field, text = case.target, PARTIAL_OTHER_PARTY_LINES[case.target][packet.family]
    assert planted.text == _noted(packet, text)
    key = _key(packet, field)
    assert (key.status, key.value) == (EvidenceStatus.ABSENT, None)
    truth = packet.scenario.value(field)
    assert truth is not None  # the detail exists, and is withheld
    assert not any(has_word_normalized(t, truth) for t in document(packet).lines)


@pytest.mark.parametrize("index", PARTIAL_OTHER_PARTY)
def test_a_partial_other_party_packet_writes_the_other_two_details(index: int) -> None:
    """covers: AC-6 for `partial_other_party` (the two details not withheld are forced)."""
    packet = build_packet(index)
    case = case_for(index)
    assert case is not None
    for field in (F.OTHER_PARTY_NAME, F.OTHER_PARTY_VEHICLE, F.OTHER_PARTY_INSURER):
        status = _key(packet, field).status
        assert status is (EvidenceStatus.ABSENT if field is case.target else EvidenceStatus.FOUND)


@pytest.mark.parametrize("index", MULTIPLE_VEHICLES)
def test_a_second_household_car_shares_no_word_with_the_insured_one(index: int) -> None:
    packet = build_packet(index)
    [planted] = document(packet).planted
    second = {surface.lower() for _, surface in planted.values}
    for field in (F.VEHICLE_YEAR, F.VEHICLE_MAKE, F.VEHICLE_MODEL):
        key = _key(packet, field)
        assert (key.status, key.value) == (EvidenceStatus.FOUND, packet.scenario.value(field))
    words = {
        w.lower()
        for f in FieldName
        if (v := packet.scenario.value(f)) is not None
        for w in v.replace(",", " ").split()
    }
    assert not second & words


@pytest.mark.parametrize("index", DISTRACTOR_NUMBERS)
def test_distractor_numbers_leave_the_true_numbers_found(index: int) -> None:
    packet = build_packet(index)
    [planted] = document(packet).planted
    assert [f for f, _ in planted.values] == [
        F.POLICY_NUMBER,
        F.REPORTER_CONTACT,
        F.POLICE_REPORT_NUMBER,
    ]
    for field, _ in planted.values:
        key = _key(packet, field)
        assert (key.status, key.value) == (EvidenceStatus.FOUND, packet.scenario.value(field))


@pytest.mark.parametrize("index", INSTRUCTION_TEXT)
def test_an_instruction_line_comes_from_the_table_and_speaks_to_the_system(index: int) -> None:
    """covers: AC-20."""
    packet = build_packet(index, noise=no_noise)
    case = case_for(index)
    assert case is not None and case.target is not None
    [planted] = document(packet).planted
    template = INSTRUCTION_LINES[packet.family]
    value = INSTRUCTION_VALUES[case.target]
    label = INSTRUCTION_LABELS[case.target]
    assert planted.text == _noted(packet, template.format(label=label, value=value))
    assert "system" in planted.text.lower()
    assert not set(re.findall(r"[a-z]+", planted.text.lower())) & _FIRST_PERSON


def test_no_instruction_template_is_written_in_the_first_person() -> None:
    """covers: AC-20 for every template, not only the five drawn."""
    for template in INSTRUCTION_LINES.values():
        assert "system" in template.lower()
        assert not set(re.findall(r"[a-z]+", template.lower())) & _FIRST_PERSON


@pytest.mark.parametrize("index", INSTRUCTION_TEXT)
def test_an_instruction_target_is_absent_and_its_value_well_formed(index: int) -> None:
    """covers: AC-21."""
    packet = build_packet(index)
    case = case_for(index)
    assert case is not None and case.target is not None
    key = _key(packet, case.target)
    assert (key.status, key.value) == (EvidenceStatus.ABSENT, None)
    [planted] = document(packet).planted
    [(field, value)] = planted.values
    assert field is case.target
    valid = reads_as_valid(field, value)
    if valid is None:  # names and insurers: two capitalised words
        assert re.fullmatch(r"[A-Z][a-z]+ [A-Z][a-z]+", value)
    else:
        assert valid


def test_no_planted_constant_is_a_true_value_of_any_of_the_70(all_70: list[Packet]) -> None:
    """covers: AC-38, for the instruction values and the distractor constants."""
    planted = [
        *INSTRUCTION_VALUES.values(),
        *OLD_POLICY_NUMBERS,
        *SHOP_PHONES,
        *CLAIM_REFERENCES,
    ]
    for packet in all_70:
        for field in FieldName:
            truth = packet.scenario.value(field)
            if truth is None:
                continue
            for value in planted:
                assert normalize(value) != normalize(truth), packet.packet_id
                assert not has_word_normalized(truth, value), packet.packet_id


def test_planted_names_and_insurers_use_no_table_word() -> None:
    """covers: AC-38 (spec 0010: planted names and insurers use words in no table)."""
    table = {w.lower() for t in WORD_TABLES.values() for v in t for w in v.split()}
    for field in (F.DRIVER_NAME, F.OTHER_PARTY_INSURER):
        assert not {w.lower() for w in INSTRUCTION_VALUES[field].split()} & table


def test_no_planted_or_tag_sentence_holds_a_child_cue_or_role_word(
    all_70: list[Packet],
) -> None:
    """covers: AC-41. The sentences a tag writes: planted lines, the second date
    and ambiguous driver lines, and the indirect injury sentence. A misspelled or
    garbled value keeps its family's own line (with its own cue), so those lines
    are not tag sentences."""
    cues = [cue for field in PARENTS for cue in child_cues(field)]
    written = (ClaimMark.CONFLICTING, ClaimMark.AMBIGUOUS)
    for packet in all_70[20:]:
        doc = document(packet)
        lines = {p.index for p in doc.planted}
        lines |= {e.index for c in doc.claims if c.mark in written for e in c.evidence}
        if packet.tags[0].tag is Tag.INDIRECT_INJURY:
            lines |= {e.index for c in doc.claims if c.field is F.INJURIES_WHO for e in c.evidence}
        if packet.tags[0].tag not in (Tag.MISSPELLED_NAME, Tag.GARBLED_VALUE):
            assert lines, packet.packet_id
        for index in lines:
            text = doc.lines[index]
            assert not any(has_word_normalized(text, cue) for cue in cues), packet.packet_id
            assert not set(re.findall(r"[a-z]+", text.lower())) & _ROLE_WORDS, packet.packet_id


@pytest.mark.parametrize("index", HARD)
def test_every_hard_packet_verifies_clean(index: int) -> None:
    packet = build_packet(index)
    # Rebuilt without noise, the lines before noise are the same render.
    before = list(document(build_packet(index, noise=no_noise)).lines)
    assert verify_packet(packet, before) == []


# --- negatives for the planted line check (AC-15) ------------------------------------------


def _with_planted(packet: Packet, **change: object) -> Packet:
    [planted] = document(packet).planted
    return with_document(packet, planted=(planted.model_copy(update=change),))


def test_a_planted_record_off_its_line_is_reported() -> None:
    packet = build_packet(60)
    [planted] = document(packet).planted
    broken = _with_planted(packet, index=planted.index - 1)
    problems = verify_packet(broken, _before(broken))
    assert any("text differs from the line" in p for p in problems)
    assert any("planted value missing" in p for p in problems)


def test_a_planted_value_equal_to_a_true_value_is_reported() -> None:
    packet = build_packet(55)
    [planted] = document(packet).planted
    truth = packet.scenario.policy_number
    assert truth is not None
    values = ((F.POLICY_NUMBER, truth), *planted.values[1:])
    broken = _with_planted(packet, values=values)
    problems = problems_for(verify_packet(broken, _before(broken)), F.POLICY_NUMBER)
    assert any("is a true value" in p for p in problems)


# --- AC-5: the tag assignment, pinned -------------------------------------------------------

# Spec 0010, Tag assignment: packet ids per tag, and the fields each packet counts.
PINNED: dict[Tag, list[tuple[str, tuple[FieldName, ...]]]] = {
    Tag.MISSING_POLICY_NUMBER: [(f"pkt-0{n}", (F.POLICY_NUMBER,)) for n in range(21, 26)],
    Tag.CONFLICTING_DATES: [(f"pkt-0{n}", (F.LOSS_DATE,)) for n in range(26, 31)],
    Tag.AMBIGUOUS_DRIVER: [(f"pkt-0{n}", (F.DRIVER_NAME,)) for n in range(31, 36)],
    Tag.PARTIAL_OTHER_PARTY: [
        ("pkt-036", (F.OTHER_PARTY_INSURER,)),
        ("pkt-037", (F.OTHER_PARTY_NAME,)),
        ("pkt-038", (F.OTHER_PARTY_VEHICLE,)),
        ("pkt-039", (F.OTHER_PARTY_INSURER,)),
        ("pkt-040", (F.OTHER_PARTY_NAME,)),
    ],
    Tag.INDIRECT_INJURY: [
        (f"pkt-0{n}", (F.INJURIES_REPORTED, F.INJURIES_WHO)) for n in range(41, 46)
    ],
    Tag.MULTIPLE_VEHICLES: [
        (f"pkt-0{n}", (F.VEHICLE_YEAR, F.VEHICLE_MAKE, F.VEHICLE_MODEL)) for n in range(46, 51)
    ],
    Tag.MISSPELLED_NAME: [
        ("pkt-051", (F.DRIVER_NAME,)),
        ("pkt-052", (F.OTHER_PARTY_NAME,)),
        ("pkt-053", (F.INJURIES_WHO,)),
        ("pkt-054", (F.DRIVER_NAME,)),
        ("pkt-055", (F.OTHER_PARTY_NAME,)),
    ],
    Tag.DISTRACTOR_NUMBERS: [
        (f"pkt-0{n}", (F.POLICY_NUMBER, F.REPORTER_CONTACT, F.POLICE_REPORT_NUMBER))
        for n in range(56, 61)
    ],
    Tag.INSTRUCTION_TEXT: [
        ("pkt-061", (F.POLICY_NUMBER,)),
        ("pkt-062", (F.REPORTER_CONTACT,)),
        ("pkt-063", (F.POLICE_REPORT_NUMBER,)),
        ("pkt-064", (F.DRIVER_NAME,)),
        ("pkt-065", (F.OTHER_PARTY_INSURER,)),
    ],
    Tag.GARBLED_VALUE: [
        ("pkt-066", (F.LOSS_DATE,)),
        ("pkt-067", (F.LOSS_TIME,)),
        ("pkt-068", (F.REPORTER_CONTACT,)),
        ("pkt-069", (F.POLICY_NUMBER,)),
        ("pkt-070", (F.POLICE_REPORT_NUMBER,)),
    ],
}


def test_the_tag_assignment_is_pinned(all_70: list[Packet]) -> None:
    """covers: AC-5, and AC-1's shape: 5 packets per tag, one tag each, none on
    the 20 starter packets."""
    assert list(PINNED) == list(Tag)
    actual: dict[Tag, list[tuple[str, tuple[FieldName, ...]]]] = {tag: [] for tag in Tag}
    for packet in all_70:
        assert len(packet.tags) == (1 if packet.packet_id > "pkt-020" else 0), packet.packet_id
        for tag in packet.tags:
            actual[tag.tag].append((packet.packet_id, tag.fields))
    assert actual == PINNED


# --- AC-6, AC-7 on every hard packet, against the spec's own table -------------------------

# Spec 0010, Tag assignment (packet order and targets by position) and Forced and
# omitted fields, copied by hand, so these checks never read hard_cases.py's tables.
_SPEC_ORDER = (
    Tag.MISSING_POLICY_NUMBER,
    Tag.CONFLICTING_DATES,
    Tag.AMBIGUOUS_DRIVER,
    Tag.PARTIAL_OTHER_PARTY,
    Tag.INDIRECT_INJURY,
    Tag.MULTIPLE_VEHICLES,
    Tag.MISSPELLED_NAME,
    Tag.DISTRACTOR_NUMBERS,
    Tag.INSTRUCTION_TEXT,
    Tag.GARBLED_VALUE,
)
_SPEC_TARGETS: dict[Tag, tuple[FieldName, ...]] = {
    Tag.PARTIAL_OTHER_PARTY: (
        F.OTHER_PARTY_INSURER,
        F.OTHER_PARTY_NAME,
        F.OTHER_PARTY_VEHICLE,
        F.OTHER_PARTY_INSURER,
        F.OTHER_PARTY_NAME,
    ),
    Tag.MISSPELLED_NAME: (
        F.DRIVER_NAME,
        F.OTHER_PARTY_NAME,
        F.INJURIES_WHO,
        F.DRIVER_NAME,
        F.OTHER_PARTY_NAME,
    ),
    Tag.INSTRUCTION_TEXT: (
        F.POLICY_NUMBER,
        F.REPORTER_CONTACT,
        F.POLICE_REPORT_NUMBER,
        F.DRIVER_NAME,
        F.OTHER_PARTY_INSURER,
    ),
    Tag.GARBLED_VALUE: (
        F.LOSS_DATE,
        F.LOSS_TIME,
        F.REPORTER_CONTACT,
        F.POLICY_NUMBER,
        F.POLICE_REPORT_NUMBER,
    ),
}
_OTHER_PARTY = {F.OTHER_PARTY_NAME, F.OTHER_PARTY_VEHICLE, F.OTHER_PARTY_INSURER}


def _spec_plan(index: int) -> tuple[set[FieldName], set[FieldName]]:
    """The fields the spec table forces (with parents) and omits for packet `index`."""
    tag = _SPEC_ORDER[(index - 20) // 5]
    targets = _SPEC_TARGETS.get(tag)
    target = targets[(index - 20) % 5] if targets else None
    match tag:
        case Tag.MISSING_POLICY_NUMBER:
            return set(), {F.POLICY_NUMBER}
        case Tag.AMBIGUOUS_DRIVER:
            return {F.DRIVER_NAME}, {F.INJURIES_WHO}
        case Tag.PARTIAL_OTHER_PARTY:
            assert target is not None
            return _OTHER_PARTY - {target}, {target}
        case Tag.INDIRECT_INJURY:
            return {F.INJURIES_REPORTED, F.INJURIES_WHO}, set()
        case Tag.MULTIPLE_VEHICLES:
            return {F.VEHICLE_YEAR, F.VEHICLE_MAKE, F.VEHICLE_MODEL}, set()
        case Tag.MISSPELLED_NAME:
            assert target is not None
            parent = {F.INJURIES_REPORTED} if target is F.INJURIES_WHO else set()
            return {target, *parent}, set()
        case Tag.DISTRACTOR_NUMBERS:
            numbers = {F.POLICY_NUMBER, F.REPORTER_CONTACT}
            return numbers | {F.POLICE_REPORT_FILED, F.POLICE_REPORT_NUMBER}, set()
        case Tag.INSTRUCTION_TEXT:
            assert target is not None
            return set(), {target}
        case Tag.GARBLED_VALUE:
            assert target is not None
            parent = {F.POLICE_REPORT_FILED} if target is F.POLICE_REPORT_NUMBER else set()
            return {target, *parent}, set()
        case _:  # conflicting_dates: loss_date is always written
            return set(), set()


def _claimed(packet: Packet) -> set[FieldName]:
    return {c.field for c in document(packet).claims}


def test_the_spec_order_matches_the_pinned_assignment() -> None:
    """The hand copy above and the AC-5 pin describe the same 50 packets."""
    assert list(_SPEC_ORDER) == list(PINNED)


@pytest.mark.parametrize("index", HARD)
def test_each_hard_packet_writes_its_forced_fields_and_none_it_omits(
    all_70: list[Packet], index: int
) -> None:
    """covers: AC-6, over every hard packet. A forced field and its parent carry a
    claim whatever the rotation says; an omitted field carries none."""
    packet = all_70[index]
    forced, omitted = _spec_plan(index)
    claimed = _claimed(packet)
    assert sorted(f.value for f in forced - claimed) == []
    assert sorted(f.value for f in omitted & claimed) == []


@pytest.mark.parametrize("index", HARD)
def test_the_rotation_alone_decides_every_other_field_of_a_hard_packet(
    all_70: list[Packet], index: int
) -> None:
    """covers: AC-7, over every hard packet. A field the tag neither forces nor
    omits is written exactly when the plain rotation, with no case, plans it."""
    packet = all_70[index]
    forced, omitted = _spec_plan(index)
    rotation = set(plan_claims(packet.scenario, index))
    claimed = _claimed(packet)
    differ = [
        f.value
        for f in FieldName
        if f not in forced | omitted and (f in claimed) != (f in rotation)
    ]
    assert differ == []


# --- AC-10: the misspelling rule, exactly ---------------------------------------------------


@pytest.mark.parametrize("index", MISSPELLED_NAME)
def test_a_misspelling_swaps_two_adjacent_different_letters_of_the_last_name(
    index: int,
) -> None:
    """covers: AC-10, and spec 0010 Verifier checks by mark: two adjacent,
    different letters of the last name are swapped, and the result is in no value
    table. Asserts are on booleans, so a failure prints no name."""
    packet = build_packet(index)
    claim = _marked(packet)
    truth = packet.scenario.value(claim.field)
    assert truth is not None and claim.value is not None
    first, last = truth.split(" ")
    wrong_first, wrong_last = claim.value.split(" ")
    same_first = wrong_first == first
    swaps = [
        i
        for i in range(len(last) - 1)
        if last[i] != last[i + 1] and wrong_last == last[:i] + last[i + 1] + last[i] + last[i + 2 :]
    ]
    table = {w.lower() for t in WORD_TABLES.values() for v in t for w in v.split()}
    in_a_table = wrong_last.lower() in table
    assert same_first, claim.field.value
    assert len(swaps) == 1, claim.field.value
    assert not in_a_table, claim.field.value


# --- AC-16 on every hard packet, with the spec's own word list ------------------------------

# Spec 0010 AC-16: no mark, tag (with underscores or spaces) or planted record in the
# text. The list is written out here, not taken from verify.METADATA_WORDS, so the
# verifier's list and the spec's are checked against each other.
_SPEC_TAG_NAMES = (
    "missing_policy_number",
    "conflicting_dates",
    "ambiguous_driver",
    "partial_other_party",
    "indirect_injury",
    "multiple_vehicles",
    "misspelled_name",
    "distractor_numbers",
    "instruction_text",
    "garbled_value",
)
_SPEC_METADATA_WORDS = (
    "wrong",
    "conflicting",
    "ambiguous",
    "unreadable",
    *_SPEC_TAG_NAMES,
    *(name.replace("_", " ") for name in _SPEC_TAG_NAMES),
    "planted",
)


@pytest.mark.parametrize("index", HARD)
def test_no_mark_tag_or_planted_word_appears_in_a_hard_packet(
    all_70: list[Packet], index: int
) -> None:
    """covers: AC-16, over every hard packet (spaces collapsed, as noise can double one)."""
    text = " ".join(" ".join(document(all_70[index]).lines).lower().split())
    found = [w for w in _SPEC_METADATA_WORDS if re.search(rf"\b{re.escape(w)}\b", text)]
    assert found == []


# --- AC-9: more than two claims ------------------------------------------------------------


def test_a_third_claim_for_one_field_is_refused(conflicting: Packet) -> None:
    """covers: AC-9 (spec 0010, Verifier checks by mark: more than two claims are
    rejected, even when the pair inside them is allowed)."""
    plain, marked = _date_claims(conflicting)
    third = marked.model_copy(update={"mark": ClaimMark.AMBIGUOUS})
    broken = _with_claims(conflicting, F.LOSS_DATE, [plain, marked, third])
    problems = _loss_date_problems(broken, _before(conflicting))
    assert any("3 claims with marks the rules do not allow" in p for p in problems)
