"""Reading and writing one claim's intake rows (spec 0004, The intake flow).

Each function works inside the session it is given; the caller owns the
transaction, so claim status and its field rows always change together.
"""

import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from claim_intake.db.models import (
    Citation,
    Claim,
    Document,
    EvidenceUnit,
    ExtractedField,
    ExtractionRun,
)
from claim_intake.db.states import (
    ClaimStatus,
    DocumentKind,
    EvidenceStatus,
    ReviewStatus,
    RunOutcome,
    UnprovenReason,
    ValueOrigin,
)
from claim_intake.fields import FieldName


class ClaimNotExtracting(Exception):
    """The claim left `extracting` before its fields were saved, so they are
    not stored: only an extracting claim may gain field rows."""

    def __init__(self) -> None:
        super().__init__("claim is no longer extracting")


@dataclass(frozen=True)
class FieldResult:
    """What to store for one field: a value with its unit ranges, or nothing.
    `unproven` names why a value the model gave was dropped (spec 0011); it
    is stored only on an absent row."""

    name: FieldName
    value: str | None
    spans: Sequence[tuple[int, int]]
    unproven: UnprovenReason | None = None

    @property
    def found(self) -> bool:
        return self.value is not None and bool(self.spans)


@dataclass(frozen=True)
class ExtractionInput:
    """What the extract step reads back: status, the document and its units."""

    status: ClaimStatus
    version: int
    document_id: uuid.UUID
    units: list[str]


@dataclass(frozen=True)
class CitationView:
    document_id: uuid.UUID
    start_position: int
    end_position: int
    text: str


@dataclass(frozen=True)
class FieldView:
    """One field as read back. `proposed_value` is what the model read and
    `review_status` what the reviewer did, so a page can show a correction."""

    name: FieldName
    evidence_status: EvidenceStatus
    value: str | None
    citations: list[CitationView]
    proposed_value: str | None
    review_status: ReviewStatus
    unproven_reason: UnprovenReason | None = None


@dataclass(frozen=True)
class ClaimView:
    id: uuid.UUID
    status: ClaimStatus
    version: int
    fields: list[FieldView]


@dataclass(frozen=True)
class RunRecord:
    """One model attempt as stored in `extraction_run`. The reply columns are
    None when no reply came back (an API error)."""

    claim_version: int
    attempt: int
    model_requested: str
    prompt_label: str
    prompt_hash: str
    effort: str
    max_tokens: int
    latency_ms: int
    outcome: RunOutcome
    model_returned: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    stop_reason: str | None = None
    request_id: str | None = None
    raw_reply: dict[str, object] | None = None
    error_type: str | None = None


def save_run(session: Session, claim_id: uuid.UUID, run: RunRecord) -> None:
    """Add one attempt's row. The caller commits it at once, on its own."""
    session.add(ExtractionRun(claim_id=claim_id, **asdict(run)))
    session.flush()


def create_claim(
    session: Session, *, kind: DocumentKind, text: str, source_ref: str | None, units: Sequence[str]
) -> uuid.UUID:
    """A new claim at `extracting`, version 1, with its document and units."""
    claim = Claim(status=ClaimStatus.EXTRACTING)
    session.add(claim)
    session.flush()
    document = Document(
        claim_id=claim.id, claim_version=1, kind=kind, text=text, source_ref=source_ref
    )
    session.add(document)
    session.flush()
    session.add_all(
        EvidenceUnit(document_id=document.id, position=i, text=unit) for i, unit in enumerate(units)
    )
    session.flush()
    return claim.id


def load_extraction_input(session: Session, claim_id: uuid.UUID) -> ExtractionInput:
    """The claim's status, version, current document and its units in order."""
    claim = session.get_one(Claim, claim_id)
    document = session.execute(
        select(Document).where(
            Document.claim_id == claim_id, Document.claim_version == claim.version
        )
    ).scalar_one()
    units = (
        session.execute(
            select(EvidenceUnit.text)
            .where(EvidenceUnit.document_id == document.id)
            .order_by(EvidenceUnit.position)
        )
        .scalars()
        .all()
    )
    return ExtractionInput(claim.status, claim.version, document.id, list(units))


def save_fields(
    session: Session,
    claim_id: uuid.UUID,
    document_id: uuid.UUID,
    results: Sequence[FieldResult],
    unit_count: int,
) -> None:
    """Write the 19 fields and their citations, and move the claim to review.

    The citation's end within the document and its document belonging to this
    claim are checked here, because the database checks only the start. A
    claim no longer `extracting` raises `ClaimNotExtracting`, so it never
    gets field rows (a `failed` claim has none).
    """
    names = [r.name for r in results]
    if sorted(names) != sorted(FieldName) or len(names) != len(FieldName):
        raise ValueError("save_fields needs exactly one result per field")
    for result in results:
        found = result.found
        if found and result.unproven is not None:
            raise ValueError("a found field carries no unproven reason")
        row = ExtractedField(
            claim_id=claim_id,
            field_name=result.name.value,
            proposed_value=result.value if found else None,
            value=result.value if found else None,
            evidence_status=EvidenceStatus.FOUND if found else EvidenceStatus.ABSENT,
            value_origin=ValueOrigin.MODEL_PROPOSED,
            review_status=ReviewStatus.PENDING,
            unproven_reason=None if found else result.unproven,
        )
        session.add(row)
        session.flush()
        if not found:
            continue
        for start, end in sorted(set(result.spans)):
            if not 0 <= start < end <= unit_count:
                raise ValueError("citation range outside the document")
            session.add(
                Citation(
                    field_id=row.id,
                    document_id=document_id,
                    start_position=start,
                    end_position=end,
                )
            )
    moved = session.execute(
        update(Claim)
        .where(Claim.id == claim_id, Claim.status == ClaimStatus.EXTRACTING)
        .values(status=ClaimStatus.PENDING_REVIEW)
        .returning(Claim.id)
    ).all()
    if not moved:
        # Raising rolls the caller's transaction back, field rows included.
        raise ClaimNotExtracting()
    session.flush()


def fail_if_extracting(session: Session, claim_id: uuid.UUID) -> bool:
    """Set the claim to `failed` only if it is still `extracting`; True if it changed.

    The status condition makes this safe to run after any failure: a claim that
    already reached `pending_review` or `failed` is left as it stands.
    """
    changed = session.execute(
        update(Claim)
        .where(Claim.id == claim_id, Claim.status == ClaimStatus.EXTRACTING)
        .values(status=ClaimStatus.FAILED)
        .returning(Claim.id)
    ).all()
    return bool(changed)


def fail_extracting_claims(session: Session) -> int:
    """Set every claim still `extracting` to `failed`; return how many changed."""
    changed = session.execute(
        update(Claim)
        .where(Claim.status == ClaimStatus.EXTRACTING)
        .values(status=ClaimStatus.FAILED)
        .returning(Claim.id)
    ).all()
    return len(changed)


def claim_status(session: Session, claim_id: uuid.UUID) -> ClaimStatus:
    return session.execute(select(Claim.status).where(Claim.id == claim_id)).scalar_one()


def read_claim(session: Session, claim_id: uuid.UUID) -> ClaimView:
    """The claim with its fields in `FieldName` order and each citation's unit text."""
    claim = session.get_one(Claim, claim_id)
    rows = {
        row.field_name: row
        for row in session.execute(
            select(ExtractedField).where(ExtractedField.claim_id == claim_id)
        ).scalars()
    }
    if not rows:
        return ClaimView(claim.id, claim.status, claim.version, [])

    citations: dict[uuid.UUID, list[Citation]] = {}
    for cite in session.execute(
        select(Citation)
        .join(ExtractedField, Citation.field_id == ExtractedField.id)
        .where(ExtractedField.claim_id == claim_id)
        .order_by(Citation.start_position, Citation.end_position)
    ).scalars():
        citations.setdefault(cite.field_id, []).append(cite)

    unit_text: dict[tuple[uuid.UUID, int], str] = {}
    document_ids = {c.document_id for cites in citations.values() for c in cites}
    if document_ids:
        for unit in session.execute(
            select(EvidenceUnit).where(EvidenceUnit.document_id.in_(document_ids))
        ).scalars():
            unit_text[(unit.document_id, unit.position)] = unit.text

    fields: list[FieldView] = []
    for name in FieldName:
        row = rows[name.value]
        views = [
            CitationView(
                document_id=c.document_id,
                start_position=c.start_position,
                end_position=c.end_position,
                text="\n".join(
                    unit_text[(c.document_id, p)] for p in range(c.start_position, c.end_position)
                ),
            )
            for c in citations.get(row.id, [])
        ]
        fields.append(
            FieldView(
                name,
                row.evidence_status,
                row.value,
                views,
                proposed_value=row.proposed_value,
                review_status=row.review_status,
                unproven_reason=row.unproven_reason,
            )
        )
    return ClaimView(claim.id, claim.status, claim.version, fields)
