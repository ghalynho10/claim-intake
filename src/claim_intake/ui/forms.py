"""The review and reject forms, parsed into typed values or a list of errors
(spec 0005, AC-9; spec 0007, AC-4; spec 0008, the field reject; spec 0009,
the page version).

Pure: they get the form's text pairs (and, for the review form, the set of
found fields and each field's current value), and return either the values
trimmed or the boxes in error.
Every message is fixed text that names a field or the name box, never a
submitted value. Inputs are single line, so no CRLF arrives; length is counted
in code points after trimming.
"""

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from claim_intake.fields import CHOICE_VALUES, FieldName
from claim_intake.ui.labels import FIELD_LABELS

REVIEWER_KEY = "reviewer_name"
REVIEWER_LABEL = "Reviewer name"
NAME_MAX = 100
VALUE_MAX = 1000
# The one value a ticked reject box sends.
REJECT_ON = "1"

# The claim version the page was drawn at (spec 0009, AC-1 to AC-3). A hidden
# input cannot take focus, so its error links to the review form's heading.
VERSION_KEY = "claim_version"
VERSION_TARGET = "review-title"
VERSION_TEXT = "Page version: reload the page"
# ASCII digits only, no sign, space or underscore, and within Postgres INTEGER,
# so no sent value can reach the database out of range.
_VERSION_PATTERN = re.compile(r"[1-9][0-9]{0,9}")
VERSION_MAX = 2_147_483_647


@dataclass(frozen=True)
class FormError:
    """One box to fix: its input id (the error summary links to it) and a message."""

    target: str
    text: str


@dataclass(frozen=True)
class ReviewForm:
    reviewer_name: str
    claim_version: int
    values: dict[FieldName, str]
    rejected: frozenset[FieldName] = frozenset()


@dataclass(frozen=True)
class RejectForm:
    reviewer_name: str
    claim_version: int


@dataclass(frozen=True)
class FormRejected:
    """The errors in page order, and what was typed, so the page can show it again."""

    errors: list[FormError]
    refill: dict[str, str]


def field_key(name: FieldName) -> str:
    """A field's form key and input id; the error summary links to it."""
    return f"f_{name.value}"


def reject_key(name: FieldName) -> str:
    """A field's reject box key and id (spec 0008)."""
    return f"reject_{name.value}"


def _sent_problem(sent: list[str]) -> str | None:
    """The checks of a sent value that hold whether or not its reject box is ticked."""
    if not sent:
        return "no value was sent, submit the page again"
    if len(sent) > 1:
        return "the value was sent more than once, submit the page again"
    value = sent[0].strip()
    if "\x00" in value:
        return "remove the hidden control character"
    if len(value) > VALUE_MAX:
        return f"use {VALUE_MAX} characters or fewer"
    return None


def _reject_problem(ticks: list[str], found: bool, value: str, current: str) -> str | None:
    """A ticked reject box, checked in spec order. Rejecting means saving the
    field empty, so the value box may be left as it was or emptied, nothing else."""
    if len(ticks) > 1 or ticks[0] != REJECT_ON:
        return "the reject box was not sent as expected, submit the page again"
    if not found:
        return "there is nothing to reject"
    if value and value != current:
        return "change the value or reject it, not both"
    return None


def _value_problem(name: FieldName, value: str, found: bool) -> str | None:
    """The checks of an unticked field's value."""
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


def _version(sent: list[str]) -> int | None:
    """The sent claim version, or None when it is missing, repeated or not
    the strict form. Nothing is trimmed."""
    if len(sent) != 1 or _VERSION_PATTERN.fullmatch(sent[0]) is None:
        return None
    version = int(sent[0])
    return version if version <= VERSION_MAX else None


def _group(items: Sequence[tuple[str, str]]) -> dict[str, list[str]]:
    sent: dict[str, list[str]] = {}
    for key, value in items:
        sent.setdefault(key, []).append(value)
    return sent


def _refill(sent: dict[str, list[str]]) -> dict[str, str]:
    """What the reviewer typed in the page's own boxes, and their reject ticks,
    first value of each, with NUL removed. Unknown keys are dropped. Both forms
    share this rule, so the ticks come back on either 422."""
    known = (
        {field_key(name) for name in FieldName}
        | {reject_key(name) for name in FieldName}
        | {REVIEWER_KEY}
    )
    return {key: got[0].replace("\x00", "") for key, got in sent.items() if key in known}


def parse_claim_version(items: Sequence[tuple[str, str]]) -> int | None:
    """The version alone, so the route can refuse a stale page before any
    other check (spec 0009, AC-4). None means invalid, never stale."""
    return _version(_group(items).get(VERSION_KEY, []))


# The one error a bad claim version gets; never the sent value.
VERSION_ERROR = FormError(VERSION_TARGET, VERSION_TEXT)


def _name_error(sent: dict[str, list[str]]) -> FormError | None:
    problem = _name_problem(sent.get(REVIEWER_KEY, []))
    if problem is None:
        return None
    return FormError(REVIEWER_KEY, f"{REVIEWER_LABEL}: {problem}")


def parse_review_form(
    items: Sequence[tuple[str, str]],
    found: Collection[FieldName],
    current: Mapping[FieldName, str],
) -> ReviewForm | FormRejected:
    """All 19 values, their reject boxes and the name, checked together;
    unknown keys are ignored, and so is a `reject_` key naming no field.

    A choice word must match exactly, case included, and may be empty only for
    a field the document does not state. A field shows at most one error, and
    every error targets the field's value box, never its reject box. `current`
    is each field's stored value, trimmed, empty when none.
    """
    sent = _group(items)
    version = _version(sent.get(VERSION_KEY, []))
    # The heading sits above every box, so its error comes first.
    errors: list[FormError] = [VERSION_ERROR] if version is None else []
    values: dict[FieldName, str] = {}
    rejected: set[FieldName] = set()
    for name in FieldName:
        key = field_key(name)
        problem = _sent_problem(sent.get(key, []))
        ticks = sent.get(reject_key(name))
        if problem is None:
            value = sent[key][0].strip()
            if ticks is not None:
                problem = _reject_problem(
                    ticks, name in found, value, current.get(name, "").strip()
                )
            else:
                problem = _value_problem(name, value, name in found)
        if problem is not None:
            errors.append(FormError(key, f"{FIELD_LABELS[name]}: {problem}"))
            continue
        values[name] = value
        if ticks is not None:
            rejected.add(name)

    name_error = _name_error(sent)
    if name_error is not None:
        errors.append(name_error)

    if errors or version is None:
        return FormRejected(errors, _refill(sent))
    return ReviewForm(sent[REVIEWER_KEY][0].strip(), version, values, frozenset(rejected))


def parse_reject_form(items: Sequence[tuple[str, str]]) -> RejectForm | FormRejected:
    """The page version and the reviewer's name only. The field values ride
    along in the same form but are not checked: a reject saves none of them.
    On a 422 they are refilled by the same rule as the review form, so no
    edit is lost."""
    sent = _group(items)
    version = _version(sent.get(VERSION_KEY, []))
    name_error = _name_error(sent)
    errors = [
        *([VERSION_ERROR] if version is None else []),
        *([name_error] if name_error is not None else []),
    ]
    if errors or version is None:
        return FormRejected(errors, _refill(sent))
    return RejectForm(sent[REVIEWER_KEY][0].strip(), version)
