"""Helpers for review tests: a claim waiting for review, built through the real
intake functions, and readers for the rows an approval and a save touch."""

import uuid
from collections.abc import Mapping

from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

from claim_intake.claims_system.models import ClaimRecord
from claim_intake.db.claims import FieldResult, create_claim, save_fields
from claim_intake.db.models import (
    Citation,
    Claim,
    ClaimDecision,
    DecisionLog,
    Document,
    EvidenceUnit,
    ExtractedField,
)
from claim_intake.db.states import ClaimStatus, DocumentKind, EvidenceStatus, WriteStatus
from claim_intake.fields import FieldName
from claim_intake.graph.extract import to_results
from claim_intake.llm.fake import Cite, ScriptedLine, scripted_reply, state_line
from claim_intake.llm.parse import parse_reply
from page_parser import Page

UNITS = [
    "Policy number: P-100",
    "My name is Ana Ruiz and I am the policyholder.",
    "The crash happened on 2026-01-02 at 14:30.",
    "Nobody was hurt.",
]

# Found fields and the unit each is cited on; every other field is absent.
FOUND: dict[FieldName, tuple[str, int]] = {
    FieldName.POLICY_NUMBER: ("P-100", 0),
    FieldName.REPORTER_NAME: ("Ana Ruiz", 1),
    FieldName.REPORTER_RELATIONSHIP: ("self", 1),
    FieldName.LOSS_DATE: ("2026-01-02", 2),
    FieldName.LOSS_TIME: ("14:30", 2),
    FieldName.INJURIES_REPORTED: ("no", 3),
}


def make_pending_claim(
    session: Session,
    units: list[str] | None = None,
    found: Mapping[FieldName, tuple[str, int]] | None = None,
) -> uuid.UUID:
    """A `pending_review` claim with its document, units and 19 field rows."""
    units = UNITS if units is None else units
    found = FOUND if found is None else found
    claim_id = create_claim(
        session, kind=DocumentKind.EMAIL, text="\n".join(units), source_ref=None, units=units
    )
    document_id = session.execute(
        select(Document.id).where(Document.claim_id == claim_id)
    ).scalar_one()
    results = [
        FieldResult(name, found[name][0], [(found[name][1], found[name][1] + 1)])
        if name in found
        else FieldResult(name, None, [])
        for name in FieldName
    ]
    save_fields(session, claim_id, document_id, results, len(units))
    session.flush()
    return claim_id


# Spec 0011: a claim whose fields come from a fake reply through the real
# parser, so its rows are what intake stores for a state or a dropped answer.
STATE_ROWS: dict[FieldName, EvidenceStatus] = {
    FieldName.LOSS_DATE: EvidenceStatus.CONFLICTING,
    FieldName.VEHICLE_MAKE: EvidenceStatus.UNREADABLE,
    FieldName.POLICE_REPORT_FILED: EvidenceStatus.AMBIGUOUS,
}
# The units each state row cites, 0 based.
STATE_UNITS: dict[FieldName, tuple[int, ...]] = {
    FieldName.LOSS_DATE: (1, 2),
    FieldName.VEHICLE_MAKE: (3,),
    FieldName.POLICE_REPORT_FILED: (3,),
}
# A value the model gave with no citation: stored absent, not proven.
UNPROVEN_FIELD = FieldName.DRIVER_NAME


def make_states_claim(session: Session) -> uuid.UUID:
    """A `pending_review` claim with two found fields, the three states, one
    not proven field and the rest plain absent, parsed from a fake reply."""
    found = {FieldName.POLICY_NUMBER: ("P-100", 0), FieldName.REPORTER_NAME: ("Ana Ruiz", 1)}
    lines: list[ScriptedLine] = []
    for name in FieldName:
        if name in found:
            value, unit = found[name]
            lines.append(ScriptedLine(name.value, value, [Cite(unit, unit + 1, UNITS[unit])]))
        elif name in STATE_ROWS:
            cites = [Cite(u, u + 1, UNITS[u]) for u in STATE_UNITS[name]]
            lines.append(state_line(name.value, STATE_ROWS[name], cites))
        elif name is UNPROVEN_FIELD:
            lines.append(ScriptedLine(name.value, "Ana Ruiz"))
        else:
            lines.append(ScriptedLine(name.value, None))
    parsed = parse_reply(scripted_reply(lines).raw, UNITS)
    claim_id = create_claim(
        session, kind=DocumentKind.EMAIL, text="\n".join(UNITS), source_ref=None, units=UNITS
    )
    document_id = session.execute(
        select(Document.id).where(Document.claim_id == claim_id)
    ).scalar_one()
    save_fields(session, claim_id, document_id, to_results(parsed), len(UNITS))
    session.flush()
    return claim_id


def field_rows(session: Session, claim_id: uuid.UUID) -> dict[FieldName, ExtractedField]:
    session.expire_all()
    return {
        FieldName(row.field_name): row
        for row in session.execute(
            select(ExtractedField).where(ExtractedField.claim_id == claim_id)
        ).scalars()
    }


def decisions(session: Session, claim_id: uuid.UUID) -> list[ClaimDecision]:
    session.expire_all()
    return list(
        session.execute(select(ClaimDecision).where(ClaimDecision.claim_id == claim_id)).scalars()
    )


def log_rows(session: Session, claim_id: uuid.UUID) -> list[DecisionLog]:
    session.expire_all()
    return list(
        session.execute(
            select(DecisionLog)
            .where(DecisionLog.claim_id == claim_id)
            .order_by(DecisionLog.created_at, DecisionLog.id)
        ).scalars()
    )


def records(session: Session, claim_id: uuid.UUID) -> list[ClaimRecord]:
    session.expire_all()
    return list(
        session.execute(select(ClaimRecord).where(ClaimRecord.claim_id == claim_id)).scalars()
    )


def claim_row(session: Session, claim_id: uuid.UUID) -> Claim:
    session.expire_all()
    return session.get_one(Claim, claim_id)


def record_count(session: Session) -> int:
    return session.execute(select(func.count()).select_from(ClaimRecord)).scalar_one()


def delete_claim(session: Session, claim_id: uuid.UUID) -> None:
    """Remove a committed claim and every row hanging off it, record included.

    The claim row is locked first, the one lock order every writer keeps
    (spec 0009). A teardown that ran while an approve or a save was still in
    flight would otherwise lock child rows that writer is about to touch, then
    wait on the claim row it holds: a deadlock. Locked first, the teardown
    simply waits for the writer to finish."""
    session.execute(select(Claim.id).where(Claim.id == claim_id).with_for_update())
    field_ids = select(ExtractedField.id).where(ExtractedField.claim_id == claim_id)
    document_ids = select(Document.id).where(Document.claim_id == claim_id)
    session.execute(delete(ClaimRecord).where(ClaimRecord.claim_id == claim_id))
    session.execute(delete(DecisionLog).where(DecisionLog.claim_id == claim_id))
    session.execute(delete(ClaimDecision).where(ClaimDecision.claim_id == claim_id))
    session.execute(delete(Citation).where(Citation.field_id.in_(field_ids)))
    session.execute(delete(ExtractedField).where(ExtractedField.claim_id == claim_id))
    session.execute(delete(EvidenceUnit).where(EvidenceUnit.document_id.in_(document_ids)))
    session.execute(delete(Document).where(Document.claim_id == claim_id))
    session.execute(delete(Claim).where(Claim.id == claim_id))


def page_form(
    client: TestClient, claim_id: uuid.UUID, reviewer: str = "Dana Reviewer"
) -> dict[str, str]:
    """The form exactly as the page would send it: every field's shown value,
    the hidden claim version (spec 0009, AC-1) and a name."""
    response = client.get(f"/claims/{claim_id}")
    assert response.status_code == 200
    page = Page(response.text)
    form = {key: c.value for key, c in page.controls.items() if key.startswith("f_")}
    assert len(form) == len(FieldName)
    [version] = page.hidden["claim_version"]
    form["claim_version"] = version
    form["reviewer_name"] = reviewer
    return form


def written_state(session: Session, claim_id: uuid.UUID) -> tuple[object, ...]:
    """Everything an approve or reject could write for one claim: its status
    and version, each field row, and its decision, log and record rows. Equal
    before and after means nothing was written."""
    claim = claim_row(session, claim_id)
    fields = {
        name: (row.value, row.review_status, row.value_origin, row.updated_at)
        for name, row in field_rows(session, claim_id).items()
    }
    return (
        claim.status,
        claim.version,
        claim.updated_at,
        fields,
        [d.id for d in decisions(session, claim_id)],
        [log.id for log in log_rows(session, claim_id)],
        [r.id for r in records(session, claim_id)],
    )


def bump_version(
    session: Session,
    claim_id: uuid.UUID,
    to: ClaimStatus = ClaimStatus.PENDING_REVIEW,
    units: list[str] | None = None,
) -> int:
    """What feature 12 will do when a new document arrives, in the caller's
    transaction (spec 0009, Critical test scenarios). It is a test helper,
    never product code: bump `claim.version`, add the new version's document
    and units (`read_review` needs a document at the claim's version), leave
    the field rows as they are, mark pending decisions `stale`, and set the
    claim's status. The claim row is changed first, so the claim row lock is
    taken before any child row (spec 0009, One lock order)."""
    version = session.execute(
        update(Claim)
        .where(Claim.id == claim_id)
        .values(version=Claim.version + 1, status=to)
        .returning(Claim.version)
    ).scalar_one()
    units = UNITS if units is None else units
    document = Document(
        claim_id=claim_id, claim_version=version, kind=DocumentKind.EMAIL, text="\n".join(units)
    )
    session.add(document)
    session.flush()
    session.add_all(
        EvidenceUnit(document_id=document.id, position=i, text=unit) for i, unit in enumerate(units)
    )
    session.execute(
        update(ClaimDecision)
        .where(
            ClaimDecision.claim_id == claim_id,
            ClaimDecision.write_status == WriteStatus.PENDING,
        )
        .values(write_status=WriteStatus.STALE)
    )
    session.flush()
    return version
