"""The matching rules: one label per field per scored packet (spec 0006, Matching rules).

Pure. A field is compared on its meaning, not its spelling, only where the
generator writes one meaning in several surfaces (dates, times, phones and the
choice words); names and text must match after case and spacing are ignored.
Any change here is a new `SCORING_VERSION` in `score.py`.

A key the document leaves unsettled (`conflicting`, `ambiguous`, `unreadable`)
has no one right value, so it is scored on whether the parser ended with any
value at all (spec 0010): `withheld` when it did not, `asserted` when it did.
"""

from enum import StrEnum

from claim_intake.db.states import EvidenceStatus
from claim_intake.fields import CHOICE_VALUES, FieldName
from claim_intake.generator.formatters import FIELD_KINDS, Kind, normalize, parse_surface
from claim_intake.generator.models import ExpectedField
from claim_intake.llm.parse import ParsedField


class Label(StrEnum):
    """What one field of one packet scored."""

    CORRECT = "correct"
    WRONG_VALUE = "wrong_value"
    MISSED = "missed"
    FALSE_FIND = "false_find"
    # Unsettled keys (spec 0010): never part of the accuracy rate.
    WITHHELD = "withheld"
    ASSERTED = "asserted"


# The key statuses with no one right value: the document holds two candidates,
# or one that cannot be read.
UNSETTLED_STATUSES = frozenset(
    {EvidenceStatus.CONFLICTING, EvidenceStatus.AMBIGUOUS, EvidenceStatus.UNREADABLE}
)
# Labels the per field accuracy rate counts, in its numerator or denominator.
RATED_LABELS = frozenset({Label.CORRECT, Label.WRONG_VALUE, Label.MISSED, Label.FALSE_FIND})


def _surface_value(field: FieldName, got: str) -> str | None:
    """The canonical value a model's date, time or phone stands for, or None."""
    spaced = " ".join(got.split())
    if FIELD_KINDS[field] is Kind.TIME:
        # `9:05 pm` reads as `9:05 PM`; `9:05 p.m.` still reads as nothing.
        spaced = spaced.upper()
    return parse_surface(field, spaced)


def _drop_full_stop(text: str) -> str:
    return text.removesuffix(".")


def value_matches(field: FieldName, got: str, expected: str) -> bool:
    """Whether the parser's value means the key's value, by the field's rule."""
    if field in CHOICE_VALUES:
        # The parser has already lowercased a choice to one allowed word.
        return got == expected
    if FIELD_KINDS[field] in (Kind.DATE, Kind.TIME, Kind.PHONE):
        return _surface_value(field, got) == expected
    if field is FieldName.LOSS_DESCRIPTION:
        return _drop_full_stop(normalize(got)) == _drop_full_stop(normalize(expected))
    return normalize(got) == normalize(expected)


def field_label(field: FieldName, expected: ExpectedField, parsed: ParsedField) -> Label:
    """The one label for this field: the key's status against the parser's value."""
    if expected.field is not field or parsed.name is not field:
        raise ValueError(f"{field.value}: key or parsed field is for another field")
    got = parsed.value
    if expected.status in UNSETTLED_STATUSES:
        return Label.WITHHELD if got is None else Label.ASSERTED
    if expected.status is EvidenceStatus.ABSENT:
        return Label.CORRECT if got is None else Label.FALSE_FIND
    if expected.value is None:
        raise ValueError(f"{field.value}: a found key with no value")
    if got is None:
        return Label.MISSED
    return Label.CORRECT if value_matches(field, got, expected.value) else Label.WRONG_VALUE
