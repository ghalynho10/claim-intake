"""The template environment and the fixed text the review pages show.

Autoescape is on for every template and no template marks text safe, because
claim text is untrusted and may hold markup (spec 0005, Security model).
Every status is written as words, never as a colour alone (AC-10).
"""

from pathlib import Path

from fastapi.templating import Jinja2Templates
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from claim_intake.db.states import ClaimStatus, EvidenceStatus
from claim_intake.fields import FieldName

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
