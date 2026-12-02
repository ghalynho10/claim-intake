"""The review form, parsed into typed values or a list of errors (spec 0005, AC-9).

Pure: it gets the form's text pairs and the set of found fields, and returns
either every value trimmed or the boxes in error. Every message is fixed text
that names a field or the name box, never a submitted value. Inputs are single
line, so no CRLF arrives; length is counted in code points after trimming.
"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass

from claim_intake.fields import CHOICE_VALUES, FieldName

REVIEWER_KEY = "reviewer_name"
REVIEWER_LABEL = "Your name"
NAME_MAX = 100
VALUE_MAX = 1000


@dataclass(frozen=True)
class FormError:
    """One box to fix: its input id (the error summary links to it) and a message."""

    target: str
    text: str


@dataclass(frozen=True)
class ReviewForm:
    reviewer_name: str
    values: dict[FieldName, str]


@dataclass(frozen=True)
class FormRejected:
    """The errors in page order, and what was typed, so the page can show it again."""

    errors: list[FormError]
    refill: dict[str, str]


def field_key(name: FieldName) -> str:
    """A field's form key and input id; the error summary links to it."""
    return f"f_{name.value}"


def _label(name: FieldName) -> str:
    return name.value.replace("_", " ")


def _field_problem(name: FieldName, sent: list[str], found: bool) -> str | None:
    if not sent:
        return "no value was sent, submit the page again"
    if len(sent) > 1:
        return "the value was sent more than once, submit the page again"
    value = sent[0].strip()
    if "\x00" in value:
        return "remove the hidden control character"
    if len(value) > VALUE_MAX:
        return f"use {VALUE_MAX} characters or fewer"
    if found and not value:
        return "enter a value, the document states this field"
    allowed = CHOICE_VALUES.get(name)
    if allowed is not None and value and value not in allowed:
        return "choose one of the listed words"
    return None


def _name_problem(sent: list[str]) -> str | None:
    if len(sent) > 1:
        return "your name was sent more than once, submit the page again"
    value = sent[0].strip() if sent else ""
    if not value:
        return "enter your name"
    if "\x00" in value:
        return "remove the hidden control character"
    if len(value) > NAME_MAX:
        return f"use {NAME_MAX} characters or fewer"
    return None


def parse_review_form(
    items: Sequence[tuple[str, str]], found: Collection[FieldName]
) -> ReviewForm | FormRejected:
    """All 19 values and the name, checked together; unknown keys are ignored.

    A choice word must match exactly, case included, and may be empty only for
    a field the document does not state.
    """
    sent: dict[str, list[str]] = {}
    for key, value in items:
        sent.setdefault(key, []).append(value)

    errors: list[FormError] = []
    values: dict[FieldName, str] = {}
    for name in FieldName:
        key = field_key(name)
        problem = _field_problem(name, sent.get(key, []), name in found)
        if problem is not None:
            errors.append(FormError(key, f"{_label(name)}: {problem}"))
        else:
            values[name] = sent[key][0].strip()

    names = sent.get(REVIEWER_KEY, [])
    name_problem = _name_problem(names)
    if name_problem is not None:
        errors.append(FormError(REVIEWER_KEY, f"{REVIEWER_LABEL}: {name_problem}"))

    if errors:
        known = {field_key(name) for name in FieldName} | {REVIEWER_KEY}
        refill = {key: got[0].replace("\x00", "") for key, got in sent.items() if key in known}
        return FormRejected(errors, refill)
    return ReviewForm(names[0].strip(), values)
