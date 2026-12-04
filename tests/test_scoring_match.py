"""The matching rules, one test per row (spec 0006, Matching rules, AC-2). Pure."""

import pytest

from claim_intake.db.states import EvidenceStatus
from claim_intake.fields import FieldName
from claim_intake.generator.models import ExpectedField
from claim_intake.llm.parse import ParsedField, Span
from claim_intake.scoring.match import Label, UnknownKeyStatusError, field_label

F = FieldName


def _label(field: FieldName, expected: str | None, got: str | None) -> Label:
    status = EvidenceStatus.FOUND if expected is not None else EvidenceStatus.ABSENT
    key = ExpectedField(field=field, status=status, value=expected, evidence=[])
    parsed = ParsedField(field, got, (Span(0, 1),) if got is not None else ())
    return field_label(field, key, parsed)


@pytest.mark.parametrize(
    ("field", "expected", "got", "label"),
    [
        # Choice fields: the parser already gives one allowed lowercase word.
        (F.REPORTER_RELATIONSHIP, "child", "child", Label.CORRECT),
        (F.REPORTER_RELATIONSHIP, "child", "parent", Label.WRONG_VALUE),
        (F.INJURIES_REPORTED, "yes", "no", Label.WRONG_VALUE),
        # Dates: any surface the generator writes, spacing ignored.
        (F.LOSS_DATE, "2026-06-12", "June 12, 2026", Label.CORRECT),
        (F.LOSS_DATE, "2026-06-12", "06/12/2026", Label.CORRECT),
        (F.LOSS_DATE, "2026-06-12", "2026-06-12", Label.CORRECT),
        (F.LOSS_DATE, "2026-06-12", "June  12,\t2026", Label.CORRECT),
        (F.LOSS_DATE, "2026-06-12", "June 13, 2026", Label.WRONG_VALUE),
        (F.LOSS_DATE, "2026-06-12", "June 12", Label.WRONG_VALUE),
        # Phones.
        (F.REPORTER_CONTACT, "555-0194", "555.0194", Label.CORRECT),
        (F.REPORTER_CONTACT, "555-0194", "555-0194", Label.CORRECT),
        (F.REPORTER_CONTACT, "555-0194", "(555) 0194", Label.WRONG_VALUE),
        # Times: upper cased first, so `pm` reads as `PM`; `p.m.` does not.
        (F.LOSS_TIME, "21:05", "9:05 PM", Label.CORRECT),
        (F.LOSS_TIME, "21:05", "9:05 pm", Label.CORRECT),
        (F.LOSS_TIME, "21:05", "21:05", Label.CORRECT),
        (F.LOSS_TIME, "21:05", "9:05 p.m.", Label.WRONG_VALUE),
        (F.LOSS_TIME, "21:05", "9:05 AM", Label.WRONG_VALUE),
        # loss_description: case, spacing and one trailing full stop ignored.
        (F.LOSS_DESCRIPTION, "rear ended at a light", "Rear ended at a light.", Label.CORRECT),
        (F.LOSS_DESCRIPTION, "rear ended at a light.", "rear  ended at a light", Label.CORRECT),
        (F.LOSS_DESCRIPTION, "rear ended at a light", "rear ended at a light..", Label.WRONG_VALUE),
        (F.LOSS_DESCRIPTION, "rear ended at a light", "hit at a light", Label.WRONG_VALUE),
        # Names and text: case and spacing only.
        (F.REPORTER_NAME, "Tariq Whitfield", "tariq  WHITFIELD", Label.CORRECT),
        (F.REPORTER_NAME, "Tariq Whitfield", "Tariq", Label.WRONG_VALUE),
        (F.POLICY_NUMBER, "AB12345", "ab12345", Label.CORRECT),
        (F.LOSS_LOCATION, "12 Elm St, Dover, DE", "12 Elm St, Dover, DE.", Label.WRONG_VALUE),
        # Absent and missed.
        (F.VEHICLE_MAKE, None, None, Label.CORRECT),
        (F.VEHICLE_MAKE, None, "Kia", Label.FALSE_FIND),
        (F.VEHICLE_MAKE, "Kia", None, Label.MISSED),
        (F.REPORTER_CONTACT, None, "someone@example.com", Label.FALSE_FIND),
    ],
)
def test_matching_rules(
    field: FieldName, expected: str | None, got: str | None, label: Label
) -> None:
    assert _label(field, expected, got) is label


@pytest.mark.parametrize(
    "status", [EvidenceStatus.UNREADABLE, EvidenceStatus.CONFLICTING, EvidenceStatus.AMBIGUOUS]
)
def test_a_key_status_the_rules_do_not_score_is_an_error(status: EvidenceStatus) -> None:
    key = ExpectedField(field=F.LOSS_DATE, status=status, value=None, evidence=[])
    with pytest.raises(UnknownKeyStatusError) as caught:
        field_label(F.LOSS_DATE, key, ParsedField(F.LOSS_DATE))
    assert (caught.value.field, caught.value.status) == (F.LOSS_DATE, status.value)


def test_a_key_and_parse_for_another_field_is_refused() -> None:
    key = ExpectedField(field=F.LOSS_DATE, status=EvidenceStatus.ABSENT, value=None, evidence=[])
    with pytest.raises(ValueError, match="another field"):
        field_label(F.LOSS_TIME, key, ParsedField(F.LOSS_TIME))
