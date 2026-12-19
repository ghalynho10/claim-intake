"""The `public` tables: claims, their documents and evidence, fields, decisions,
and the record of each model attempt.

Spec 0002 fixes every column and rule here, and spec 0004 adds
`extraction_run`. The rules that matter most live in the database (named
CHECK, UNIQUE and FOREIGN KEY constraints), so a later bug cannot quietly
break them. No `relationship()` objects yet: features 5 and 6
add the ones they navigate. The claims system's table lives in
`claim_intake.claims_system.models`, behind its own module.
"""

import uuid
from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy import text as sql_text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from claim_intake.db.base import Base, state_column
from claim_intake.db.states import (
    ClaimStatus,
    DecisionOutcome,
    DocumentKind,
    EvidenceStatus,
    LogAction,
    ReviewStatus,
    RunOutcome,
    UnprovenReason,
    ValueOrigin,
    WriteStatus,
)

UUID_DEFAULT = sql_text("uuidv7()")


class Claim(Base):
    """One claim. Its `id` is also the LangGraph `thread_id`.

    `version` goes up by one only when a document is added; it is a plain
    counter, not SQLAlchemy's `version_id_col`. `status` has no default on
    purpose: whoever creates a claim states it.
    """

    __tablename__ = "claim"
    __table_args__ = (CheckConstraint("version >= 1", name="version_min"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=UUID_DEFAULT)
    version: Mapped[int] = mapped_column(Integer, server_default=sql_text("1"))
    status: Mapped[ClaimStatus] = mapped_column(state_column(ClaimStatus, "status"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Document(Base):
    """An incoming email or form, stored exactly as received.

    One document per claim version: the document that created that version.
    """

    __tablename__ = "document"
    __table_args__ = (
        UniqueConstraint("claim_id", "claim_version"),
        CheckConstraint("claim_version >= 1", name="claim_version_min"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=UUID_DEFAULT)
    claim_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("claim.id"))
    claim_version: Mapped[int] = mapped_column(Integer)
    kind: Mapped[DocumentKind] = mapped_column(state_column(DocumentKind, "kind"))
    text: Mapped[str] = mapped_column(Text)
    source_ref: Mapped[str | None] = mapped_column(Text)
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class EvidenceUnit(Base):
    """One block of a document, as sent to the model API. Citations point at
    these by position."""

    __tablename__ = "evidence_unit"
    __table_args__ = (
        UniqueConstraint("document_id", "position"),
        CheckConstraint("position >= 0", name="position_min"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=UUID_DEFAULT)
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("document.id"))
    position: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)


class ExtractedField(Base):
    """One field of a claim, with its three independent state axes.

    `proposed_value` is what the model said and is never changed by a review;
    `value` is the current value. Which field names exist is checked in code
    (feature 5); the database takes any text.
    """

    __tablename__ = "extracted_field"
    __table_args__ = (
        UniqueConstraint("claim_id", "field_name"),
        CheckConstraint(
            "evidence_status <> 'found' "
            "OR (proposed_value IS NOT NULL AND btrim(proposed_value) <> '')",
            name="found_has_value",
        ),
        # Spec 0011: a reason says why a value was dropped, so it belongs to
        # an absent row only.
        CheckConstraint(
            "unproven_reason IS NULL OR evidence_status = 'absent'",
            name="unproven_only_absent",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=UUID_DEFAULT)
    claim_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("claim.id"))
    field_name: Mapped[str] = mapped_column(Text)
    proposed_value: Mapped[str | None] = mapped_column(Text)
    value: Mapped[str | None] = mapped_column(Text)
    evidence_status: Mapped[EvidenceStatus] = mapped_column(
        state_column(EvidenceStatus, "evidence_status")
    )
    value_origin: Mapped[ValueOrigin] = mapped_column(state_column(ValueOrigin, "value_origin"))
    review_status: Mapped[ReviewStatus] = mapped_column(state_column(ReviewStatus, "review_status"))
    unproven_reason: Mapped[UnprovenReason | None] = mapped_column(
        state_column(UnprovenReason, "unproven_reason")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Citation(Base):
    """A range of evidence units, `[start_position, end_position)`, in one
    document, backing one field.

    The composite foreign key makes the start a real unit of that document. The
    end staying within the document, and the document belonging to the field's
    claim, are checked in code (feature 5).
    """

    __tablename__ = "citation"
    __table_args__ = (
        ForeignKeyConstraint(
            ["document_id", "start_position"],
            ["evidence_unit.document_id", "evidence_unit.position"],
        ),
        CheckConstraint("start_position >= 0", name="start_min"),
        CheckConstraint("end_position > start_position", name="range"),
        Index("ix_citation_document_id", "document_id", "start_position"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=UUID_DEFAULT)
    field_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("extracted_field.id"), index=True)
    document_id: Mapped[uuid.UUID] = mapped_column()
    start_position: Mapped[int] = mapped_column(Integer)
    end_position: Mapped[int] = mapped_column(Integer)


class ClaimDecision(Base):
    """The one final decision on one claim version.

    The UNIQUE (claim_id, claim_version) is the race guard: the loser of two
    simultaneous decisions gets the violation. An approved decision carries the
    exact payload, its hash and a write status; a rejected one carries none.
    Its `id` is the source of the claims system idempotency key.
    """

    __tablename__ = "claim_decision"
    __table_args__ = (
        UniqueConstraint("claim_id", "claim_version"),
        CheckConstraint("claim_version >= 1", name="claim_version_min"),
        CheckConstraint(
            "payload IS NULL OR jsonb_typeof(payload) = 'object'", name="payload_object"
        ),
        CheckConstraint("btrim(reviewer_name) <> ''", name="reviewer_name_set"),
        CheckConstraint(
            "(outcome = 'approved' AND payload IS NOT NULL AND payload_hash IS NOT NULL "
            "AND write_status IS NOT NULL) "
            "OR (outcome = 'rejected' AND payload IS NULL AND payload_hash IS NULL "
            "AND write_status IS NULL)",
            name="outcome_fields",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=UUID_DEFAULT)
    claim_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("claim.id"))
    claim_version: Mapped[int] = mapped_column(Integer)
    outcome: Mapped[DecisionOutcome] = mapped_column(state_column(DecisionOutcome, "outcome"))
    # none_as_null: Python None must be SQL NULL, not JSON null, or a rejected
    # decision would fail ck_claim_decision_outcome_fields.
    payload: Mapped[dict[str, str | None] | None] = mapped_column(JSONB(none_as_null=True))
    payload_hash: Mapped[str | None] = mapped_column(Text)
    write_status: Mapped[WriteStatus | None] = mapped_column(
        state_column(WriteStatus, "write_status")
    )
    reviewer_name: Mapped[str] = mapped_column(Text)
    decided_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ExtractionRun(Base):
    """One model attempt for one claim version, failed attempts included (spec 0004).

    Saved in its own commit the moment the attempt ends, so a later failure
    cannot erase the record of a call that was paid for. The SDK's own retries
    happen inside one row. The UNIQUE (claim_id, claim_version, attempt) also
    serves lookups by claim, since claim_id leads it. `raw_reply` holds the
    full API response, so the parser can be run again on it later.
    """

    __tablename__ = "extraction_run"
    __table_args__ = (
        UniqueConstraint("claim_id", "claim_version", "attempt"),
        CheckConstraint("claim_version >= 1", name="claim_version_min"),
        CheckConstraint("attempt >= 1", name="attempt_min"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=UUID_DEFAULT)
    claim_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("claim.id"))
    claim_version: Mapped[int] = mapped_column(Integer)
    attempt: Mapped[int] = mapped_column(Integer)
    model_requested: Mapped[str] = mapped_column(Text)
    model_returned: Mapped[str | None] = mapped_column(Text)
    prompt_label: Mapped[str] = mapped_column(Text)
    prompt_hash: Mapped[str] = mapped_column(Text)
    effort: Mapped[str] = mapped_column(Text)
    max_tokens: Mapped[int] = mapped_column(Integer)
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    stop_reason: Mapped[str | None] = mapped_column(Text)
    latency_ms: Mapped[int] = mapped_column(Integer)
    request_id: Mapped[str | None] = mapped_column(Text)
    # none_as_null: an error with no reply stores SQL NULL, not JSON null.
    raw_reply: Mapped[dict[str, object] | None] = mapped_column(JSONB(none_as_null=True))
    outcome: Mapped[RunOutcome] = mapped_column(state_column(RunOutcome, "outcome"))
    error_type: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class DecisionLog(Base):
    """Who did what to a claim, without the values (so it never leaks claim text).

    Field actions name a field; claim actions link the decision. Append only by
    convention: nothing updates or deletes a row.
    """

    __tablename__ = "decision_log"
    __table_args__ = (
        CheckConstraint("claim_version >= 1", name="claim_version_min"),
        CheckConstraint("btrim(reviewer_name) <> ''", name="reviewer_name_set"),
        CheckConstraint(
            "(action IN ('field_corrected', 'field_rejected') "
            "AND field_name IS NOT NULL AND decision_id IS NULL) "
            "OR (action IN ('claim_approved', 'claim_rejected') "
            "AND field_name IS NULL AND decision_id IS NOT NULL)",
            name="action_fields",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=UUID_DEFAULT)
    claim_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("claim.id"), index=True)
    claim_version: Mapped[int] = mapped_column(Integer)
    action: Mapped[LogAction] = mapped_column(state_column(LogAction, "action"))
    field_name: Mapped[str | None] = mapped_column(Text)
    decision_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("claim_decision.id"), index=True
    )
    reviewer_name: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
