"""The template environment, the fixed page text, and the view models the
templates render (spec 0007).

Templates hold no logic (AC-10): no comparison, arithmetic, filter, `set` or
call. So every page is built here as a frozen view model of booleans, numbers
and display text, and this module picks the template for a claim's status.
The planned React rebuild can reuse these shapes as they are.

Autoescape is on for every template and no template marks text safe, because
claim text is untrusted and may hold markup. Every status is written as words,
never as a colour alone.
"""

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from fastapi import Request
from fastapi.responses import Response
from fastapi.templating import Jinja2Templates
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from claim_intake.claims_system.client import SavedRecord
from claim_intake.db.claims import FieldView
from claim_intake.db.queue import NEEDS_ATTENTION, Queue, QueueRow
from claim_intake.db.review import ReviewView
from claim_intake.db.states import (
    ClaimStatus,
    DecisionOutcome,
    EvidenceStatus,
    ReviewStatus,
    WriteStatus,
)
from claim_intake.fields import CHOICE_VALUES, CLOSE_LOOK_FIELDS, FieldName
from claim_intake.ui.forms import (
    REJECT_ON,
    REVIEWER_KEY,
    VERSION_KEY,
    VERSION_TARGET,
    FormError,
    field_key,
    reject_key,
)
from claim_intake.ui.labels import FIELD_GROUPS, FIELD_LABELS

UI_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = UI_DIR / "templates"
STATIC_DIR = UI_DIR / "static"

templates = Jinja2Templates(
    env=Environment(
        loader=FileSystemLoader(TEMPLATES_DIR),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
)


def render_page(request: Request, template: str, page: object, status_code: int) -> Response:
    """Every page goes out through here, so the focus rule lives in one place.

    After an htmx swap focus goes to the `h1` (AC-7); on a full page load it
    starts at the top, so the skip link is the first Tab stop (AC-9). htmx
    sends `HX-Request` on its own requests, on the GET it follows after a 303
    and on a history restore, so `swapped` gives the `h1` its `autofocus` only
    then. The error summary keeps `autofocus` on every load. The page differs
    by that header, so `Vary` keeps a cache from serving one to the other."""
    swapped = request.headers.get("HX-Request") == "true"
    response = templates.TemplateResponse(
        request, template, {"page": page, "swapped": swapped}, status_code=status_code
    )
    response.headers["Vary"] = "HX-Request"
    return response


APP_NAME = "Claim intake"
QUEUE_URL = "/claims"

CLAIM_STATUS_TEXT: dict[ClaimStatus, str] = {
    ClaimStatus.EXTRACTING: "Extracting: the fields are not ready yet",
    ClaimStatus.PENDING_REVIEW: "Waiting for review",
    ClaimStatus.APPROVED: "Approved, save not finished",
    ClaimStatus.SAVED: "Approved and saved to the claims system",
    ClaimStatus.REJECTED: "Rejected",
    ClaimStatus.FAILED: "Extraction failed: there are no fields to review",
}

# The status words of an approved claim whose decision is in `conflict`
# (spec 0009, AC-19): they agree with the notice and the queue label.
CONFLICT_STATUS_TEXT = "Approved, needs an engineer"


def claim_status_text(status: ClaimStatus, write_status: WriteStatus | None = None) -> str:
    """One source for the badge and the queue Status column, so a conflict
    never reads "save not finished" in one place and "needs an engineer" in
    another. Only the words change; the colour and marker stay `approved`'s."""
    if status is ClaimStatus.APPROVED and write_status is WriteStatus.CONFLICT:
        return CONFLICT_STATUS_TEXT
    return CLAIM_STATUS_TEXT[status]


# The CSS class suffix of each status's colour and marker shape.
STATUS_CLASS: dict[ClaimStatus, str] = {
    ClaimStatus.EXTRACTING: "extracting",
    ClaimStatus.PENDING_REVIEW: "waiting",
    ClaimStatus.APPROVED: "unsaved",
    ClaimStatus.SAVED: "saved",
    ClaimStatus.REJECTED: "rejected",
    ClaimStatus.FAILED: "failed",
}

EVIDENCE_TEXT: dict[EvidenceStatus, str] = {
    EvidenceStatus.FOUND: "Found in the document",
    EvidenceStatus.ABSENT: "Not in the document",
    EvidenceStatus.UNREADABLE: "Unreadable in the document",
    EvidenceStatus.CONFLICTING: "The document gives conflicting values",
    EvidenceStatus.AMBIGUOUS: "The document is ambiguous",
}
# Spec 0011, AC-20 and AC-21: one sentence for every unproven reason, in place
# of "Not in the document", so a blank the model tried to fill reads apart.
UNPROVEN_TEXT = "Not proven: the model's answer could not be verified in the document"


def evidence_text(field: FieldView) -> str:
    """The evidence badge's words: the unproven sentence when the model's
    answer was dropped, else the status's own words."""
    if field.unproven_reason is not None:
        return UNPROVEN_TEXT
    return EVIDENCE_TEXT[field.evidence_status]


def evidence_class(field: FieldView) -> str:
    """The evidence badge's colour class, paired with `evidence_text`."""
    if field.unproven_reason is not None:
        return "b-unproven"
    return f"b-{field.evidence_status.value}"


# The queue's "Need attention" words for every status but `pending_review`,
# whose words are a field count.
QUEUE_ATTENTION_TEXT: dict[ClaimStatus, str] = {
    ClaimStatus.APPROVED: "Save to retry",
    ClaimStatus.EXTRACTING: "Not ready yet",
    ClaimStatus.SAVED: "Decided",
    ClaimStatus.REJECTED: "Decided",
    ClaimStatus.FAILED: "No fields",
}
# Spec 0009, AC-16: in place of "Save to retry" when the save can never succeed.
QUEUE_CONFLICT_TEXT = "Needs an engineer, do not retry"

NOT_FOUND_TITLE = "Claim not found"
NOT_FOUND_TEXT = (
    "No claim matches this address. The link may be mistyped, or the claim may have been removed."
)
CONFLICT_TITLE = "Claim not changed"
CONFLICT_TEXT = (
    "This claim is no longer waiting for review, so it was not changed. "
    "It may already have been decided."
)
# Spec 0009, AC-5: an approve or reject sent from a page drawn at an older
# claim version. Fixed text, no claim values.
STALE_TITLE = "The document changed"
STALE_TEXT = (
    "The document changed after you opened this page, so nothing was decided. "
    "Open the claim to see the new version."
)
ERROR_TITLE = "Something went wrong"
ERROR_TEXT = "Open the claim to see where it stands."
ERROR_TEXT_NO_CLAIM = "The claims queue shows where each claim stands."

EXTRACTING_TITLE = "The fields are not ready yet"
EXTRACTING_TEXT = (
    "The model is still reading this email. You can read it now; "
    "the fields to review appear here when it finishes."
)
FAILED_TITLE = "Extraction failed: there are no fields to review"
FAILED_TEXT = "No fields were stored for this claim, so there is nothing to review or save."
SAVE_NOT_FINISHED_TITLE = "Your approval is recorded, but the save did not finish"
SAVE_NOT_FINISHED = (
    "The claims system did not confirm the save. Your 19 approved values are kept. "
    "Retry sends those same values again."
)
# Spec 0009, AC-15: a save that can never succeed. No Retry is offered.
WRITE_CONFLICT_TITLE = "Your approval is recorded, but it cannot be saved"
WRITE_CONFLICT_TEXT = (
    "The claims system already holds a different record for this approval, "
    "so it could not be saved safely. An engineer needs to fix it; retrying will not help."
)
SAVED_TITLE = "Saved to the claims system"
SAVED_TEXT = "The claims system now holds exactly these 19 values, as you approved them."
REJECTED_TITLE = "Claim rejected"
REJECTED_TEXT = "Nothing was sent to the claims system."
APPROVE_HINT = "Nothing is saved until you approve."
REJECT_WARNING = "Nothing will be saved. This cannot be undone here."
CLOSE_LOOK_TEXT = "Check by hand"
REJECT_FIELD_TEXT = "Wrong value, save this field empty"
EMPTY_VALUE = "Left empty"
NOT_GIVEN = "Not given"

MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


# --- Small display rules ------------------------------------------------------


def short_id(claim_id: uuid.UUID) -> str:
    """The last 8 hex characters: a UUIDv7's first 8 repeat within about a minute."""
    return claim_id.hex[-8:]


def claim_url(claim_id: uuid.UUID) -> str:
    return f"/claims/{claim_id}"


@dataclass(frozen=True)
class TimeText:
    """A `time` element's machine value and the words shown."""

    iso: str
    text: str


def format_time(moment: datetime, *, with_year: bool) -> TimeText:
    """In UTC, because no viewer time zone exists. The queue's short form
    ("13 Jun, 20:09") sits under a "(UTC)" column heading; the decided
    screens' long form says UTC itself ("14 Jun 2026, 09:12 UTC")."""
    utc = moment.astimezone(UTC)
    month = MONTHS[utc.month - 1]
    clock = f"{utc.hour:02d}:{utc.minute:02d}"
    text = (
        f"{utc.day} {month} {utc.year}, {clock} UTC" if with_year else f"{utc.day} {month}, {clock}"
    )
    return TimeText(utc.strftime("%Y-%m-%dT%H:%M:%SZ"), text)


def is_changed(model: str | None, typed: str | None) -> bool:
    """True when the reviewer's value differs from what the model read, ignoring
    surrounding spaces. `review.js` applies the same rule as the reviewer types."""
    return (model or "").strip() != (typed or "").strip()


def attention_text(count: int) -> str:
    """The review bar's count of fields whose evidence needs a look."""
    if count == 0:
        return "No fields need attention"
    if count == 1:
        return "1 field needs attention"
    return f"{count} fields need attention"


def queue_attention_text(
    status: ClaimStatus, count: int, write_status: WriteStatus | None = None
) -> str:
    if status is ClaimStatus.PENDING_REVIEW:
        if count == 0:
            return "None"
        return "1 field" if count == 1 else f"{count} fields"
    if status is ClaimStatus.APPROVED and write_status is WriteStatus.CONFLICT:
        return QUEUE_CONFLICT_TEXT
    return QUEUE_ATTENTION_TEXT[status]


def join_words(words: Sequence[str]) -> str:
    """ "a", "a and b", "a, b and c"."""
    if len(words) <= 1:
        return "".join(words)
    return f"{', '.join(words[:-1])} and {words[-1]}"


def lines_text(numbers: Sequence[int]) -> str:
    """ "no line", "line 8", "lines 8 and 9", "lines 8, 9 and 12"."""
    if not numbers:
        return "no line"
    if len(numbers) == 1:
        return f"line {numbers[0]}"
    return "lines " + join_words([str(n) for n in numbers])


def model_text(model: str | None) -> str:
    value = (model or "").strip()
    return f"The model read: {value}" if value else "The model left it empty."


def cited_lines(field: FieldView) -> list[int]:
    """The 1 based line numbers a field's citations cover, each once, in order.
    A citation is a half open range of unit positions."""
    return sorted(
        {p + 1 for cite in field.citations for p in range(cite.start_position, cite.end_position)}
    )


# --- Shared view parts --------------------------------------------------------


@dataclass(frozen=True)
class ClaimHeader:
    """The claim bar's identity: short id, full link and status in words."""

    claim_id: str
    short_id: str
    url: str
    status_text: str
    status_class: str


def claim_header(
    claim_id: uuid.UUID, status: ClaimStatus, write_status: WriteStatus | None = None
) -> ClaimHeader:
    return ClaimHeader(
        claim_id=str(claim_id),
        short_id=short_id(claim_id),
        url=claim_url(claim_id),
        status_text=claim_status_text(status, write_status),
        status_class=f"b-{STATUS_CLASS[status]}",
    )


def _write_status(view: ReviewView) -> WriteStatus | None:
    """The approved decision's write state, none when there is no decision."""
    return view.decision.write_status if view.decision is not None else None


@dataclass(frozen=True)
class LineView:
    id: str
    number: int
    text: str
    cited_by: str
    has_cited_by: bool


def line_views(lines: Sequence[str], cited_by: Mapping[int, list[str]]) -> list[LineView]:
    views = []
    for number, text in enumerate(lines, start=1):
        labels = cited_by.get(number, [])
        views.append(
            LineView(
                id=f"line-{number}",
                number=number,
                text=text,
                cited_by=f"Cited by {join_words(labels)}" if labels else "",
                has_cited_by=bool(labels),
            )
        )
    return views


# --- The queue ----------------------------------------------------------------


@dataclass(frozen=True)
class QueueRowView:
    href: str
    short_id: str
    received: TimeText
    reporter: str
    reporter_given: bool
    status_text: str
    status_class: str
    attention_text: str
    attention_class: str


@dataclass(frozen=True)
class QueueTable:
    id: str
    title: str
    count: int
    rows: list[QueueRowView]
    has_rows: bool
    empty_title: str
    empty_text: str
    has_more: bool
    more_text: str


@dataclass(frozen=True)
class QueuePage:
    title: str
    on_queue: bool
    tables: list[QueueTable]


def _queue_row(row: QueueRow) -> QueueRowView:
    reporter = (row.reporter_name or "").strip()
    # Words that ask for action stand out; the rest are quiet.
    loud = row.status is ClaimStatus.APPROVED or (
        row.status is ClaimStatus.PENDING_REVIEW and row.attention > 0
    )
    return QueueRowView(
        href=claim_url(row.id),
        short_id=short_id(row.id),
        received=format_time(row.created_at, with_year=False),
        reporter=reporter or NOT_GIVEN,
        reporter_given=bool(reporter),
        status_text=claim_status_text(row.status, row.write_status),
        status_class=f"s-{STATUS_CLASS[row.status]}",
        attention_text=queue_attention_text(row.status, row.attention, row.write_status),
        attention_class="attention" if loud else "quiet",
    )


def queue_page(queue: Queue) -> QueuePage:
    """Needs action first (its row count in the heading), then Closed (its
    total in the heading, and a line when only the latest 25 are listed)."""
    closed = [_queue_row(row) for row in queue.closed]
    needs = [_queue_row(row) for row in queue.needs_action]
    more = queue.closed_total > len(closed)
    return QueuePage(
        title=f"Claims queue | {APP_NAME}",
        on_queue=True,
        tables=[
            QueueTable(
                id="needs-action-title",
                title="Needs action",
                count=len(needs),
                rows=needs,
                has_rows=bool(needs),
                empty_title="Nothing needs action.",
                empty_text="A new claim shows here as soon as its email arrives.",
                has_more=False,
                more_text="",
            ),
            QueueTable(
                id="closed-title",
                title="Closed",
                count=queue.closed_total,
                rows=closed,
                has_rows=bool(closed),
                empty_title="No closed claims yet.",
                empty_text="A claim shows here once it is saved, rejected or fails.",
                has_more=more,
                more_text=(
                    f"Showing the latest {len(closed)} of {queue.closed_total}" if more else ""
                ),
            ),
        ],
    )


# --- The review screen ----------------------------------------------------------


@dataclass(frozen=True)
class Option:
    value: str
    label: str
    selected: bool


@dataclass(frozen=True)
class Chip:
    href: str
    label: str
    aria: str


@dataclass(frozen=True)
class CitedLine:
    number: int
    text: str


@dataclass(frozen=True)
class FieldRow:
    """One field row as the review form shows it, already in display form."""

    input_id: str
    row_id: str
    label: str
    value: str
    model_value: str
    is_select: bool
    options: list[Option]
    evidence_id: str
    evidence_text: str
    evidence_class: str
    close_look: str
    has_close_look: bool
    check_id: str
    can_reject: bool
    reject_id: str
    reject_text: str
    reject_checked: bool
    chips: list[Chip]
    has_lines: bool
    cited: list[CitedLine]
    cite_summary: str
    cites: str
    note: str
    changed: bool
    changed_id: str
    model_text: str
    describedby: str
    error: str
    has_error: bool
    next_href: str
    next_label: str
    has_next: bool


@dataclass(frozen=True)
class FieldGroup:
    title: str
    rows: list[FieldRow]


@dataclass(frozen=True)
class ReviewPage:
    title: str
    on_queue: bool
    header: ClaimHeader
    focus_heading: bool
    heading_id: str
    version_key: str
    claim_version: int
    attention_text: str
    next_href: str
    next_label: str
    has_next: bool
    approve_url: str
    reject_url: str
    approve_hint: str
    reject_warning: str
    reject_open: bool
    reviewer_value: str
    reviewer_error: str
    reviewer_invalid: bool
    reviewer_describedby: str
    errors: list[FormError]
    has_errors: bool
    lines: list[LineView]
    has_lines: bool
    groups: list[FieldGroup]


def _options(name: FieldName, value: str, found: bool) -> list[Option]:
    words = CHOICE_VALUES.get(name, ())
    # An empty choice is offered only where the document does not state the
    # field: the form refuses an empty value for a found field.
    options = [] if found else [Option("", NOT_GIVEN, value == "")]
    return options + [Option(word, word, value == word) for word in words]


def _field_row(
    field: FieldView,
    value: str,
    lines: Sequence[str],
    error: str | None,
    next_name: FieldName | None,
    reject_checked: bool = False,
) -> FieldRow:
    key = field_key(field.name)
    label = FIELD_LABELS[field.name]
    numbers = cited_lines(field)
    changed = is_changed(field.proposed_value, value)
    evidence_id = f"{key}-evidence"
    changed_id = f"{key}-changed"
    check_id = f"{key}-check"
    # A found role or yes or no value gets a hand check flag (spec 0008).
    close_look = (
        CLOSE_LOOK_TEXT
        if field.name in CLOSE_LOOK_FIELDS and field.evidence_status is EvidenceStatus.FOUND
        else ""
    )
    # The order review.js keeps: error, changed, check, then evidence last.
    described = [
        *([f"{key}-error"] if error else []),
        *([changed_id] if changed else []),
        *([check_id] if close_look else []),
    ]
    return FieldRow(
        input_id=key,
        row_id=f"row-{key}",
        label=label,
        value=value,
        model_value=(field.proposed_value or "").strip(),
        is_select=field.name in CHOICE_VALUES,
        options=_options(field.name, value, field.evidence_status is EvidenceStatus.FOUND),
        evidence_id=evidence_id,
        evidence_text=evidence_text(field),
        evidence_class=evidence_class(field),
        close_look=close_look,
        has_close_look=bool(close_look),
        check_id=check_id,
        # Only a value the model found can be rejected (spec 0008).
        can_reject=field.evidence_status is EvidenceStatus.FOUND,
        reject_id=reject_key(field.name),
        reject_text=REJECT_FIELD_TEXT,
        reject_checked=reject_checked,
        chips=[Chip(f"#line-{n}", str(n), f"Show line {n} in the email") for n in numbers],
        has_lines=bool(numbers),
        cited=[CitedLine(n, lines[n - 1]) for n in numbers if n <= len(lines)],
        cite_summary=("Line " if len(numbers) == 1 else "Lines ") + ", ".join(map(str, numbers)),
        cites=" ".join(f"line-{n}" for n in numbers),
        note=f"{label} cites {lines_text(numbers)}",
        changed=changed,
        changed_id=changed_id,
        model_text=model_text(field.proposed_value),
        describedby=" ".join([*described, evidence_id]),
        error=error or "",
        has_error=error is not None,
        next_href=f"#row-{field_key(next_name)}" if next_name else "",
        next_label=FIELD_LABELS[next_name] if next_name else "",
        has_next=next_name is not None,
    )


def review_page(
    view: ReviewView,
    *,
    refill: Mapping[str, str] | None = None,
    errors: Sequence[FormError] = (),
    reject_open: bool = False,
) -> ReviewPage:
    """The review form. After a 422 it shows the reviewer's typed values and
    reject ticks again so no edit is lost, each box's own message, and
    "Changed by you" with the model's value wherever the typed value differs
    from it."""
    refill = refill or {}
    by_target = {error.target: error.text for error in errors}
    fields = {field.name: field for field in view.fields}

    attention = [name for name in FieldName if fields[name].evidence_status in NEEDS_ATTENTION]
    following: dict[FieldName, FieldName | None] = {
        name: attention[i + 1] if i + 1 < len(attention) else None
        for i, name in enumerate(attention)
    }
    cited_by: dict[int, list[str]] = {}
    for name in FieldName:
        for number in cited_lines(fields[name]):
            cited_by.setdefault(number, []).append(FIELD_LABELS[name])

    groups = []
    for title, names in FIELD_GROUPS:
        rows = []
        for name in names:
            key = field_key(name)
            value = refill.get(key, fields[name].value or "")
            ticked = refill.get(reject_key(name)) == REJECT_ON
            rows.append(
                _field_row(
                    fields[name],
                    value,
                    view.lines,
                    by_target.get(key),
                    following.get(name),
                    ticked,
                )
            )
        groups.append(FieldGroup(title, rows))

    reviewer_error = by_target.get(REVIEWER_KEY)
    first = attention[0] if attention else None
    header = claim_header(view.id, view.status, _write_status(view))
    title = f"Claim {header.short_id} | {APP_NAME}"
    return ReviewPage(
        title=f"Error: {title}" if errors else title,
        on_queue=False,
        header=header,
        focus_heading=not errors,
        heading_id=VERSION_TARGET,
        version_key=VERSION_KEY,
        # The version this page shows, read with its fields (spec 0009, AC-1).
        # Never refilled from the form: a 422 only happens at this version.
        claim_version=view.version,
        attention_text=attention_text(len(attention)),
        next_href=f"#row-{field_key(first)}" if first else "",
        next_label=FIELD_LABELS[first] if first else "",
        has_next=first is not None,
        approve_url=f"{header.url}/approve",
        reject_url=f"{header.url}/reject",
        approve_hint=APPROVE_HINT,
        reject_warning=REJECT_WARNING,
        reject_open=reject_open,
        reviewer_value=refill.get(REVIEWER_KEY, ""),
        reviewer_error=reviewer_error or "",
        reviewer_invalid=reviewer_error is not None,
        reviewer_describedby=" ".join(
            ["approve-hint", *([f"{REVIEWER_KEY}-error"] if reviewer_error else [])]
        ),
        errors=list(errors),
        has_errors=bool(errors),
        lines=line_views(view.lines, cited_by),
        has_lines=bool(view.lines),
        groups=groups,
    )


# --- The other claim screens ----------------------------------------------------


@dataclass(frozen=True)
class NoticePage:
    """Extracting or failed: the document and a notice, no fields."""

    title: str
    on_queue: bool
    header: ClaimHeader
    focus_heading: bool
    message_title: str
    message_text: str
    has_check_again: bool
    lines: list[LineView]
    has_lines: bool


@dataclass(frozen=True)
class ShownValue:
    label: str
    value: str
    empty: bool
    corrected: bool
    rejected: bool
    model_text: str


@dataclass(frozen=True)
class DecidedPage:
    """Approved but not saved, saved, or rejected: what was decided, by whom
    and when, and for an approval the 19 values it carries."""

    title: str
    on_queue: bool
    header: ClaimHeader
    focus_heading: bool
    notice_title: str
    notice_text: str
    notice_class: str
    notice_role: str
    decided_by: str
    has_decided_by: bool
    decided_time: TimeText
    has_time: bool
    version: int
    has_version: bool
    hash_prefix: str
    has_hash: bool
    can_retry: bool
    retry_url: str
    values_title: str
    values: list[ShownValue]
    has_values: bool


@dataclass(frozen=True)
class Screen:
    """The template for a claim's status and the view model it renders."""

    template: str
    page: ReviewPage | NoticePage | DecidedPage


def _notice_page(view: ReviewView, title: str, text: str, check_again: bool) -> NoticePage:
    header = claim_header(view.id, view.status, _write_status(view))
    return NoticePage(
        title=f"Claim {header.short_id} | {APP_NAME}",
        on_queue=False,
        header=header,
        focus_heading=True,
        message_title=title,
        message_text=text,
        has_check_again=check_again,
        lines=line_views(view.lines, {}),
        has_lines=bool(view.lines),
    )


def _shown_values(view: ReviewView, payload: Mapping[str, str | None]) -> list[ShownValue]:
    """The values of a payload in contract order. A field the reviewer
    corrected or rejected shows what the model read beside the value."""
    fields = {field.name: field for field in view.fields}
    shown = []
    for name in FieldName:
        value = (payload.get(name.value) or "").strip()
        field = fields.get(name)
        corrected = field is not None and field.review_status is ReviewStatus.CORRECTED
        rejected = field is not None and field.review_status is ReviewStatus.REJECTED
        shown.append(
            ShownValue(
                label=FIELD_LABELS[name],
                value=value or EMPTY_VALUE,
                empty=not value,
                corrected=corrected,
                rejected=rejected,
                model_text=model_text(field.proposed_value) if field is not None else "",
            )
        )
    return shown


def _decided_page(view: ReviewView, record: SavedRecord | None) -> DecidedPage:
    header = claim_header(view.id, view.status, _write_status(view))
    decided = view.decided
    outcome_word = "Rejected" if view.status is ClaimStatus.REJECTED else "Approved"
    payload: Mapping[str, str | None] = {}
    hash_prefix = ""
    if record is not None:
        payload, hash_prefix = record.payload, record.payload_hash[:12]
    elif view.decision is not None:
        payload, hash_prefix = view.decision.payload, view.decision.payload_hash[:12]

    saved = view.status is ClaimStatus.SAVED
    approved = view.status is ClaimStatus.APPROVED
    # Spec 0009, AC-15: a write that can never succeed gets its own notice,
    # in the failed save's class and role, and no Retry.
    conflict = view.decision is not None and view.decision.write_status is WriteStatus.CONFLICT
    if saved:
        notice = (SAVED_TITLE, SAVED_TEXT, "b-saved", "status")
    elif approved and conflict:
        notice = (WRITE_CONFLICT_TITLE, WRITE_CONFLICT_TEXT, "b-unsaved", "alert")
    elif approved:
        notice = (SAVE_NOT_FINISHED_TITLE, SAVE_NOT_FINISHED, "b-unsaved", "alert")
    else:
        notice = (REJECTED_TITLE, REJECTED_TEXT, "b-rejected", "status")
    decided_approved = decided is not None and decided.outcome is DecisionOutcome.APPROVED
    values = _shown_values(view, payload) if decided_approved or record is not None else []
    return DecidedPage(
        title=f"Claim {header.short_id} | {APP_NAME}",
        on_queue=False,
        header=header,
        focus_heading=True,
        notice_title=notice[0],
        notice_text=notice[1],
        notice_class=notice[2],
        notice_role=notice[3],
        decided_by=f"{outcome_word} by {decided.reviewer_name}" if decided else "",
        has_decided_by=decided is not None,
        decided_time=(
            format_time(decided.decided_at, with_year=True) if decided else TimeText("", "")
        ),
        has_time=decided is not None,
        version=record.claim_version if record is not None else view.version,
        has_version=saved,
        hash_prefix=hash_prefix,
        has_hash=saved and bool(hash_prefix),
        can_retry=approved and not conflict,
        retry_url=f"{header.url}/save",
        values_title="Saved values" if saved else "Approved values",
        values=values,
        has_values=bool(values),
    )


def claim_screen(view: ReviewView, record: SavedRecord | None = None) -> Screen:
    """The screen for a claim's status. The saved screen shows the record the
    claims system holds; the approved screens show the decision's payload,
    never the field rows."""
    if view.status is ClaimStatus.PENDING_REVIEW:
        return Screen("review.html", review_page(view))
    if view.status is ClaimStatus.EXTRACTING:
        return Screen("notice.html", _notice_page(view, EXTRACTING_TITLE, EXTRACTING_TEXT, True))
    if view.status is ClaimStatus.FAILED:
        return Screen("notice.html", _notice_page(view, FAILED_TITLE, FAILED_TEXT, False))
    return Screen("decided.html", _decided_page(view, record))


# --- Message pages: 404, 409, 500 --------------------------------------------------


@dataclass(frozen=True)
class MessagePage:
    """A page of fixed text, with a link to the claim only when the caller
    gives a parsed claim id."""

    title: str
    on_queue: bool
    heading: str
    text: str
    claim_url: str
    has_claim: bool


def message_page(heading: str, text: str, claim_id: uuid.UUID | None = None) -> MessagePage:
    return MessagePage(
        title=f"{heading} | {APP_NAME}",
        on_queue=False,
        heading=heading,
        text=text,
        claim_url=claim_url(claim_id) if claim_id is not None else "",
        has_claim=claim_id is not None,
    )
