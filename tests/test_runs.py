"""`extraction_run`: one row per model attempt, saved on its own (spec 0004, AC-6)."""

import uuid

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, sessionmaker

from claim_intake.claims_system.client import PostgresClaimsSystem
from claim_intake.config import DEFAULT_MODEL, Settings
from claim_intake.db.claims import create_claim, read_claim
from claim_intake.db.models import ExtractedField, ExtractionRun
from claim_intake.db.states import ClaimStatus, DocumentKind, RunOutcome
from claim_intake.graph import extract
from claim_intake.graph.extract import GraphDeps, run_extraction
from claim_intake.llm.client import JsonObject, ModelReply
from claim_intake.llm.fake import FAKE_MODEL, FakeModelClient, scripted_reply
from claim_intake.llm.parse import parse_reply
from claim_intake.llm.prompt import PROMPT_HASH, PROMPT_LABEL
from claim_intake.units import split_units
from conftest import ChainFactory, IntakeFactory, Violates
from intake_helpers import dev_packet, packet_body, packet_lines, spike_fixture


def _runs(session: Session, claim_id: uuid.UUID) -> list[ExtractionRun]:
    return list(
        session.execute(
            select(ExtractionRun)
            .where(ExtractionRun.claim_id == claim_id)
            .order_by(ExtractionRun.attempt)
        ).scalars()
    )


def _spike_reply() -> tuple[list[str], ModelReply]:
    units, raw = spike_fixture()
    usage = raw["usage"]
    assert isinstance(usage, dict)
    reply = ModelReply(
        model=str(raw["model"]),
        stop_reason=str(raw["stop_reason"]),
        input_tokens=int(usage["input_tokens"]),
        output_tokens=int(usage["output_tokens"]),
        request_id="req_spike",
        raw=raw,
    )
    return units, reply


def test_an_attempt_row_holds_the_call_settings_and_reply(
    intake: IntakeFactory, db_session: Session
) -> None:
    packet = dev_packet(0)
    reply = scripted_reply(packet_lines(packet))
    app = intake(reply)
    response = app.client.post("/api/claims", json=packet_body(packet))
    claim_id = uuid.UUID(response.json()["id"])

    [run] = _runs(db_session, claim_id)
    assert (run.claim_version, run.attempt) == (1, 1)
    assert run.model_requested == DEFAULT_MODEL
    assert run.model_returned == FAKE_MODEL
    assert (run.prompt_label, run.prompt_hash) == (PROMPT_LABEL, PROMPT_HASH)
    assert (run.effort, run.max_tokens) == ("medium", 2000)
    assert (run.input_tokens, run.output_tokens) == (1000, 500)
    assert run.stop_reason == "end_turn"
    assert run.request_id == "req_fake"
    assert run.latency_ms >= 0
    assert run.outcome is RunOutcome.SUCCEEDED
    assert run.error_type is None
    assert run.raw_reply == reply.raw


def test_the_row_records_the_model_effort_and_cap_from_settings(
    intake: IntakeFactory, db_session: Session
) -> None:
    """Value sourcing: change each setting and the row shows the new value."""
    packet = dev_packet(0)
    app = intake(
        scripted_reply(packet_lines(packet)),
        extraction_model="claude-opus-5-5",
        extraction_effort="high",
        extraction_max_tokens=3000,
    )
    response = app.client.post("/api/claims", json=packet_body(packet))
    [run] = _runs(db_session, uuid.UUID(response.json()["id"]))
    assert (run.model_requested, run.effort, run.max_tokens) == ("claude-opus-5-5", "high", 3000)
    # What the model said it was stays separate from what was asked for.
    assert run.model_returned == FAKE_MODEL


def _fields_as_stored(session: Session, claim_id: uuid.UUID) -> list[tuple[str, object, object]]:
    view = read_claim(session, claim_id)
    return [
        (
            f.name.value,
            f.value,
            [(c.start_position, c.end_position) for c in f.citations],
        )
        for f in view.fields
    ]


def test_parsing_a_stored_raw_reply_again_gives_the_same_fields(
    intake: IntakeFactory, db_session: Session
) -> None:
    """The real spike reply goes through intake; its stored copy parses to the
    same fields that were saved (AC-6)."""
    units, reply = _spike_reply()
    packet = dev_packet(0)
    assert split_units(packet_body(packet)["text"]) == units
    app = intake(reply)
    claim_id = uuid.UUID(app.client.post("/api/claims", json=packet_body(packet)).json()["id"])

    [run] = _runs(db_session, claim_id)
    assert run.raw_reply is not None
    stored_raw: JsonObject = run.raw_reply
    again = parse_reply(stored_raw, units)
    replayed = [
        (f.name.value, f.value if f.found else None, [(s.start, s.end) for s in f.citations])
        for f in again.fields
    ]
    assert replayed == _fields_as_stored(db_session, claim_id)
    assert sum(1 for _, value, _ in replayed if value is not None) == 15


def test_an_attempt_row_survives_a_later_failure(
    sessions: sessionmaker[Session],
    db_session: Session,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The row is committed before the fields are written, so a failure in that
    later write leaves it in place."""
    packet = dev_packet(0)
    body = packet_body(packet)
    with sessions.begin() as session:
        claim_id = create_claim(
            session,
            kind=DocumentKind(body["kind"]),
            text=body["text"],
            source_ref=body["source_ref"],
            units=split_units(body["text"]),
        )

    def broken_save(*args: object, **kwargs: object) -> None:
        raise RuntimeError("write failed")

    monkeypatch.setattr(extract, "save_fields", broken_save)
    deps = GraphDeps(
        FakeModelClient([scripted_reply(packet_lines(packet))]),
        sessions,
        settings,
        PostgresClaimsSystem(),
    )
    with pytest.raises(RuntimeError):
        run_extraction(deps, claim_id)

    assert len(_runs(db_session, claim_id)) == 1
    fields = db_session.execute(
        select(func.count()).where(ExtractedField.claim_id == claim_id)
    ).scalar_one()
    assert fields == 0
    assert read_claim(db_session, claim_id).status is ClaimStatus.EXTRACTING


def _run(claim_id: uuid.UUID, **overrides: object) -> ExtractionRun:
    values: dict[str, object] = {
        "claim_id": claim_id,
        "claim_version": 1,
        "attempt": 1,
        "model_requested": DEFAULT_MODEL,
        "prompt_label": PROMPT_LABEL,
        "prompt_hash": PROMPT_HASH,
        "effort": "medium",
        "max_tokens": 2000,
        "latency_ms": 10,
        "outcome": RunOutcome.API_ERROR,
        "error_type": "APIConnectionError",
    }
    values.update(overrides)
    return ExtractionRun(**values)


def test_an_error_row_stores_no_reply_as_sql_null(
    db_session: Session, claim_chain: ChainFactory
) -> None:
    claim_id = claim_chain().claim.id
    db_session.add(_run(claim_id))
    db_session.flush()
    is_null = db_session.execute(
        select(ExtractionRun.raw_reply.is_(None)).where(ExtractionRun.claim_id == claim_id)
    ).scalar_one()
    assert is_null is True


def test_one_row_per_claim_version_and_attempt(
    db_session: Session, claim_chain: ChainFactory, violates: Violates
) -> None:
    claim_id = claim_chain().claim.id
    db_session.add_all([_run(claim_id), _run(claim_id, attempt=2)])
    db_session.flush()
    with violates("uq_extraction_run_claim_id"):
        db_session.add(_run(claim_id, attempt=2))


@pytest.mark.parametrize(
    ("overrides", "constraint"),
    [
        ({"attempt": 0}, "ck_extraction_run_attempt_min"),
        ({"claim_version": 0}, "ck_extraction_run_claim_version_min"),
    ],
)
def test_attempt_and_version_start_at_one(
    db_session: Session,
    claim_chain: ChainFactory,
    violates: Violates,
    overrides: dict[str, object],
    constraint: str,
) -> None:
    claim_id = claim_chain().claim.id
    with violates(constraint):
        db_session.add(_run(claim_id, **overrides))


def test_outcome_outside_its_set_is_rejected(
    db_session: Session, claim_chain: ChainFactory, violates: Violates
) -> None:
    claim_id = claim_chain().claim.id
    db_session.add(_run(claim_id))
    db_session.flush()
    with violates("ck_extraction_run_outcome"):
        db_session.execute(
            text("UPDATE extraction_run SET outcome = 'timed_out' WHERE claim_id = :id"),
            {"id": claim_id},
        )
