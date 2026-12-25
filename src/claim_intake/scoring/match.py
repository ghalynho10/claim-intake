"""The matching rules: one label per field per scored packet (spec 0006, Matching rules).

Pure. A field is compared on its meaning, not its spelling, only where the
generator writes one meaning in several surfaces (dates, times, phones and the
choice words); names and text must match after case and spacing are ignored.
Any change here is a new `SCORING_VERSION` in `score.py`.

A key the document leaves unsettled (`conflicting`, `ambiguous`, `unreadable`)
has no one right value. It is `correct` when the parser kept the key's own
state, `wrong_state` for another state, `withheld` with no value and no state,
and `asserted` with a value (specs 0010 and 0011). A state on a found or absent
key is `false_state`, an error inside the accuracy rate.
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
    # Spec 0011. `wrong_state` is on an unsettled key, outside the rate;
    # `false_state` is a state on a found or absent key, inside it.
    WRONG_STATE = "wrong_state"
    FALSE_STATE = "false_state"


# The key statuses with no one right value: the document holds two candidates,
# or one that cannot be read.
UNSETTLED_STATUSES = frozenset(
    {EvidenceStatus.CONFLICTING, EvidenceStatus.AMBIGUOUS, EvidenceStatus.UNREADABLE}
)
# Labels the per field accuracy rate counts, in its numerator or denominator,
# on a found or absent key only: `correct` on an unsettled key is outside it.
RATED_LABELS = frozenset(
    {Label.CORRECT, Label.WRONG_VALUE, Label.MISSED, Label.FALSE_FIND, Label.FALSE_STATE}
)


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
    """The one label for this field: the key's status against the parser's
    state and value, in spec 0011's order."""
    if expected.field is not field or parsed.name is not field:
        raise ValueError(f"{field.value}: key or parsed field is for another field")
    got = parsed.value
    if expected.status in UNSETTLED_STATUSES:
        if parsed.state is not None:
            return Label.CORRECT if parsed.state is expected.status else Label.WRONG_STATE
        return Label.WITHHELD if got is None else Label.ASSERTED
    if parsed.state is not None:
        return Label.FALSE_STATE
    if expected.status is EvidenceStatus.ABSENT:
        return Label.CORRECT if got is None else Label.FALSE_FIND
    if expected.value is None:
        raise ValueError(f"{field.value}: a found key with no value")
    if got is None:
        return Label.MISSED
    return Label.CORRECT if value_matches(field, got, expected.value) else Label.WRONG_VALUE
