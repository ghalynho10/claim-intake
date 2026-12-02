"""The template environment and the fixed text the review pages show.

Autoescape is on for every template and no template marks text safe, because
claim text is untrusted and may hold markup (spec 0005, Security model).
Every status is written as words, never as a colour alone (AC-10).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from fastapi.templating import Jinja2Templates
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from claim_intake.claims_system.client import SavedRecord
from claim_intake.db.claims import CitationView
from claim_intake.db.review import ReviewView
from claim_intake.db.states import ClaimStatus, EvidenceStatus
from claim_intake.fields import CHOICE_VALUES, FieldName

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

CLAIM_STATUS_TEXT: dict[ClaimStatus, str] = {
    ClaimStatus.EXTRACTING: "Extracting: the fields are not ready yet",
    ClaimStatus.PENDING_REVIEW: "Waiting for review",
    ClaimStatus.APPROVED: "Approved, save not finished",
    ClaimStatus.SAVED: "Approved and saved to the claims system",
    ClaimStatus.REJECTED: "Rejected",
    ClaimStatus.FAILED: "Extraction failed: there are no fields to review",
}

EVIDENCE_TEXT: dict[EvidenceStatus, str] = {
    EvidenceStatus.FOUND: "Found in the document",
    EvidenceStatus.ABSENT: "Not in the document",
    EvidenceStatus.UNREADABLE: "Unreadable in the document",
    EvidenceStatus.CONFLICTING: "The document gives conflicting values",
    EvidenceStatus.AMBIGUOUS: "The document is ambiguous",
}

SAVE_NOT_FINISHED = (
    "The save to the claims system did not finish. Your approval is stored. "
    "Press Retry to run the save again."
)
NOT_FOUND_TEXT = "There is no claim with this id."
CONFLICT_TEXT = "This claim is no longer waiting for review, so it was not changed."


def field_label(name: FieldName) -> str:
    """The field's name with underscores shown as spaces."""
    return name.value.replace("_", " ")


def input_id(name: FieldName) -> str:
    """A field's input id and form key; the error summary links to it."""
    return f"f_{name.value}"


@dataclass(frozen=True)
class FieldRow:
    """One field as the page shows it, already in display form."""

    input_id: str
    label: str
    value: str
    evidence: str
    found: bool
    citations: list[CitationView]
    choices: tuple[str, ...] | None
    error: str | None


@dataclass(frozen=True)
class ErrorLink:
    """One line of the error summary: the box to fix and a fixed message."""

    target: str
    text: str


def shown_values(view: ReviewView, record: SavedRecord | None) -> Mapping[str, str | None]:
    """Which values the page shows: the saved record once saved, the decision's
    payload once approved (what Retry will write), else the field rows."""
    if record is not None:
        return record.payload
    if view.decision is not None:
        return view.decision.payload
    return {field.name.value: field.value for field in view.fields}


def field_rows(
    view: ReviewView,
    record: SavedRecord | None = None,
    refill: Mapping[str, str] | None = None,
    errors: Mapping[str, str] | None = None,
) -> list[FieldRow]:
    """The 19 fields in `FieldName` order, with a 422's typed values refilled so
    no edit is lost, and each field's own error message if it has one."""
    values = shown_values(view, record)
    refill = refill or {}
    errors = errors or {}
    rows: list[FieldRow] = []
    for field in view.fields:
        key = input_id(field.name)
        stored = values.get(field.name.value) or ""
        rows.append(
            FieldRow(
                input_id=key,
                label=field_label(field.name),
                value=refill.get(key, stored),
                evidence=EVIDENCE_TEXT[field.evidence_status],
                found=field.evidence_status == EvidenceStatus.FOUND,
                citations=field.citations,
                choices=CHOICE_VALUES.get(field.name),
                error=errors.get(key),
            )
        )
    return rows
