"""The allowed values of every state column, as plain StrEnums.

Kept free of SQLAlchemy so parsing, scoring and graph code can use them without
importing the ORM. The database enforces the same sets through named CHECK
constraints built from these enums (`db.base.state_column`), so the two cannot
drift apart.
"""

from enum import StrEnum


class ClaimStatus(StrEnum):
    """Where a claim stands. Spec 0002, State transitions, owns the moves."""

    EXTRACTING = "extracting"
    PENDING_REVIEW = "pending_review"
    APPROVED = "approved"
    SAVED = "saved"
    REJECTED = "rejected"
    FAILED = "failed"


class DocumentKind(StrEnum):
    """The shape of an incoming document."""

    EMAIL = "email"
    FORM = "form"


class EvidenceStatus(StrEnum):
    """What the source text says about a field, independent of review."""

    FOUND = "found"
    ABSENT = "absent"
    UNREADABLE = "unreadable"
    CONFLICTING = "conflicting"
    AMBIGUOUS = "ambiguous"


class UnprovenReason(StrEnum):
    """Why the parser stored a field `absent` after the model tried to answer it
    (spec 0011). Set only on an `absent` row; a plain absent row (no line, an
    empty value or the word `absent`) carries none."""

    UNCITED_VALUE = "uncited_value"
    VALUE_NOT_IN_CITATION = "value_not_in_citation"
    NOT_ALLOWED_VALUE = "not_allowed_value"
    ALL_CITATIONS_DROPPED = "all_citations_dropped"
    REPEATED_FIELD = "repeated_field"
    STATE_WITHOUT_CITATION = "state_without_citation"
    CITED_LINE_MIMICS_ANSWER = "cited_line_mimics_answer"


class ValueOrigin(StrEnum):
    """Who supplied a field's current value."""

    MODEL_PROPOSED = "model_proposed"
    HUMAN_ENTERED = "human_entered"


class ReviewStatus(StrEnum):
    """What the reviewer did with a field."""

    PENDING = "pending"
    APPROVED = "approved"
    CORRECTED = "corrected"
    REJECTED = "rejected"


class DecisionOutcome(StrEnum):
    """The final decision on one claim version."""

    APPROVED = "approved"
    REJECTED = "rejected"


class WriteStatus(StrEnum):
    """Whether an approved payload reached the claims system. `conflict`
    (spec 0009) is a write that can never succeed: its key already holds
    another hash, or the claim version already has a record under another
    key. Nothing moves a decision out of `conflict` in Phase 1."""

    PENDING = "pending"
    WRITTEN = "written"
    STALE = "stale"
    CONFLICT = "conflict"


class RunOutcome(StrEnum):
    """How one model attempt ended (spec 0004, Failure handling)."""

    SUCCEEDED = "succeeded"
    UNPARSEABLE = "unparseable"
    TRUNCATED = "truncated"
    REFUSED = "refused"
    API_ERROR = "api_error"


class LogAction(StrEnum):
    """What a decision log row records. Field actions name a field; claim
    actions link a decision."""

    FIELD_CORRECTED = "field_corrected"
    FIELD_REJECTED = "field_rejected"
    CLAIM_APPROVED = "claim_approved"
    CLAIM_REJECTED = "claim_rejected"
