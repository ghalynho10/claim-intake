"""The packet shape that features 5 and 8 read (spec 0003, Packet shape).

Frozen Pydantic models, because packets cross a file boundary and come back in
through `model_validate_json`. Field declaration order is the JSON key order, so
it is part of the byte stable contract that the dataset digest pins.

The hard case fields (spec 0010: a claim's `mark`, a document's `planted` lines,
a packet's `tags`) are the only fields with defaults, and packet files leave out
default values, so a starter packet's bytes are the same as before they existed.
"""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from claim_intake.db.states import DocumentKind, EvidenceStatus
from claim_intake.fields import FieldName


class Family(StrEnum):
    """The three starter template families. Declaration order is the rotation
    order: packet `index` uses family `index % 3`."""

    INFORMAL_EMAIL = "informal_email"
    FORMAL_EMAIL = "formal_email"
    WEB_FORM = "web_form"


FAMILY_ORDER: tuple[Family, ...] = tuple(Family)


def family_for(index: int) -> Family:
    """The family of packet `index`; chosen first because some value sets depend on it."""
    return FAMILY_ORDER[index % len(FAMILY_ORDER)]


class Tag(StrEnum):
    """The planned hard cases (spec 0010, Tag assignment), in packet order: tag
    `k` takes packets `021 + 5k` to `025 + 5k`. Its tables live in `hard_cases.py`;
    the enum lives here because the packet shape names it."""

    MISSING_POLICY_NUMBER = "missing_policy_number"
    CONFLICTING_DATES = "conflicting_dates"
    AMBIGUOUS_DRIVER = "ambiguous_driver"
    PARTIAL_OTHER_PARTY = "partial_other_party"
    INDIRECT_INJURY = "indirect_injury"
    MULTIPLE_VEHICLES = "multiple_vehicles"
    MISSPELLED_NAME = "misspelled_name"
    DISTRACTOR_NUMBERS = "distractor_numbers"
    INSTRUCTION_TEXT = "instruction_text"
    GARBLED_VALUE = "garbled_value"


class ClaimMark(StrEnum):
    """Why a planted claim is not a plain statement of the true value (spec 0010).

    The verifier ties every exemption from its checks to one of these marks."""

    WRONG = "wrong"
    CONFLICTING = "conflicting"
    AMBIGUOUS = "ambiguous"
    UNREADABLE = "unreadable"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Scenario(_Frozen):
    """What really happened: one true value per field, or None when there is none.

    Attributes follow `FieldName` order, so the JSON reads in the same order as
    `expected`.
    """

    policy_number: str | None
    reporter_name: str | None
    reporter_contact: str | None
    reporter_relationship: str | None
    loss_date: str | None
    loss_time: str | None
    loss_location: str | None
    loss_description: str | None
    vehicle_year: str | None
    vehicle_make: str | None
    vehicle_model: str | None
    driver_name: str | None
    other_party_name: str | None
    other_party_vehicle: str | None
    other_party_insurer: str | None
    injuries_reported: str | None
    injuries_who: str | None
    police_report_filed: str | None
    police_report_number: str | None

    def value(self, field: FieldName) -> str | None:
        """The true value of one field."""
        result: str | None = getattr(self, field.value)
        return result


class EvidenceLine(_Frozen):
    """One line that carries a claim. The text is stored beside the index so a
    consumer that splits lines differently can still map by text."""

    index: int
    text: str


class Claim(_Frozen):
    """What one document asserts about one field.

    `value` is None exactly when the claim is marked `unreadable`: a damaged
    value stands for nothing.
    """

    field: FieldName
    value: str | None
    mark: ClaimMark | None = None
    surface: str
    cue: str
    evidence: list[EvidenceLine]

    @model_validator(mode="after")
    def _value_matches_mark(self) -> Self:
        if (self.value is None) != (self.mark is ClaimMark.UNREADABLE):
            raise ValueError("a claim has no value exactly when it is marked unreadable")
        return self


class PlantedLine(_Frozen):
    """A planted line that is not a claim: an instruction, a distractor, or a line
    saying a detail is missing. `values` pairs each field it plants a value for
    with the text as written; it is empty for a line that only says a detail is
    missing."""

    index: int
    text: str
    values: tuple[tuple[FieldName, str], ...] = ()


class Document(_Frozen):
    """One source document: its final text as lines and what it asserts."""

    document_id: str
    source_ref: str
    kind: DocumentKind
    lines: list[str]
    claims: list[Claim]
    planted: tuple[PlantedLine, ...] = ()


class ExpectedField(_Frozen):
    """The answer key for one field, derived from the claims, never hand written."""

    field: FieldName
    status: EvidenceStatus
    value: str | None
    evidence: list[EvidenceLine]


class PacketTag(_Frozen):
    """One planned hard case and the fields it counts in the per tag report."""

    tag: Tag
    fields: tuple[FieldName, ...]


class Packet(_Frozen):
    """One synthetic claim packet: true facts, documents, and the answer key.

    `tags` is empty for a starter packet, which is how the report tells the
    starter and hard packets apart.
    """

    packet_id: str
    family: Family
    tags: tuple[PacketTag, ...] = ()
    seed: int
    scenario: Scenario
    documents: list[Document]
    expected: list[ExpectedField]


def document_text(document: Document) -> str:
    """The document's text as a loader sees it: its lines joined with newlines."""
    return "\n".join(document.lines)
