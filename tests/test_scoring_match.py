"""The matching rules, one test per row (spec 0006, Matching rules, AC-2; spec 0010,
AC-23 to AC-25). Pure."""

import pytest

from claim_intake.db.states import EvidenceStatus
from claim_intake.fields import FieldName
from claim_intake.generator.models import ExpectedField
from claim_intake.llm.parse import ParsedField, Span
from claim_intake.scoring import match
from claim_intake.scoring.match import UNSETTLED_STATUSES, Label, field_label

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


UNSETTLED = [EvidenceStatus.CONFLICTING, EvidenceStatus.AMBIGUOUS, EvidenceStatus.UNREADABLE]


@pytest.mark.parametrize("status", UNSETTLED)
def test_an_unsettled_key_with_no_parsed_value_is_withheld(status: EvidenceStatus) -> None:
    """covers: spec 0010 AC-23."""
    key = ExpectedField(field=F.LOSS_DATE, status=status, value=None, evidence=[])
    assert field_label(F.LOSS_DATE, key, ParsedField(F.LOSS_DATE)) is Label.WITHHELD


@pytest.mark.parametrize("status", UNSETTLED)
@pytest.mark.parametrize("got", ["June 12, 2026", "June 11, 2026", "not a date"])
def test_an_unsettled_key_with_any_parsed_value_is_asserted(
    status: EvidenceStatus, got: str
) -> None:
    """covers: spec 0010 AC-24. Any value, including one the document states."""
    key = ExpectedField(field=F.LOSS_DATE, status=status, value=None, evidence=[])
    parsed = ParsedField(F.LOSS_DATE, got, (Span(0, 1),))
    assert field_label(F.LOSS_DATE, key, parsed) is Label.ASSERTED


@pytest.mark.parametrize("status", list(EvidenceStatus))
@pytest.mark.parametrize("got", [None, "June 12, 2026"])
def test_every_key_status_has_a_labelling_rule(status: EvidenceStatus, got: str | None) -> None:
    """covers: spec 0010 AC-25. No key status raises; the unsettled set is exactly three."""
    value = "2026-06-12" if status is EvidenceStatus.FOUND else None
    key = ExpectedField(field=F.LOSS_DATE, status=status, value=value, evidence=[])
    parsed = ParsedField(F.LOSS_DATE, got, (Span(0, 1),) if got else ())
    assert field_label(F.LOSS_DATE, key, parsed) in set(Label)
    assert set(UNSETTLED) == UNSETTLED_STATUSES


def test_the_unknown_key_status_error_is_gone() -> None:
    """covers: spec 0010 AC-25."""
    assert not hasattr(match, "UnknownKeyStatusError")


def test_a_key_and_parse_for_another_field_is_refused() -> None:
    key = ExpectedField(field=F.LOSS_DATE, status=EvidenceStatus.ABSENT, value=None, evidence=[])
    with pytest.raises(ValueError, match="another field"):
        field_label(F.LOSS_TIME, key, ParsedField(F.LOSS_TIME))
