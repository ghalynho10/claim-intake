"""Attempts, refusals, API errors and the catch all (spec 0004, AC-4, AC-5, AC-6).

Each test scripts the fake model client one reply (or error) per attempt.
"""

import logging
import uuid
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from claim_intake.api import claims as claims_api
from claim_intake.db.models import Claim, ExtractionRun
from claim_intake.db.states import ClaimStatus, RunOutcome
from claim_intake.fields import FieldName
from claim_intake.graph import extract
from claim_intake.graph.flow import thread_config
from claim_intake.llm.client import ModelCallError, ModelReply
from claim_intake.llm.fake import ScriptedLine, make_reply, scripted_reply
from claim_intake.llm.parse import attempt_outcome, parse_reply
from claim_intake.logging import EventValue
from conftest import Intake, IntakeFactory, LogCollector
from intake_helpers import dev_packet, packet_body, packet_lines

UNITS = ["Line one.", "Line two."]
ALL_ABSENT = [ScriptedLine(f.value, None) for f in FieldName]


def _no_field_lines() -> ModelReply:
    return make_reply([{"type": "text", "text": "I could not find the fields you asked for."}])


def _good() -> ModelReply:
    return scripted_reply(packet_lines(dev_packet(0)))


def _post(app: Intake) -> dict[str, Any]:
    response = app.client.post("/api/claims", json=packet_body(dev_packet(0)))
    assert response.status_code == 201, response.text
    body: dict[str, Any] = response.json()
    return body


def _outcomes(session: Session, claim_id: str) -> list[RunOutcome]:
    return list(
        session.execute(
            select(ExtractionRun.outcome)
            .where(ExtractionRun.claim_id == uuid.UUID(claim_id))
            .order_by(ExtractionRun.attempt)
        ).scalars()
    )


# --- the outcome of one reply (pure) -----------------------------------------


@pytest.mark.parametrize(
    ("stop_reason", "reply", "outcome"),
    [
        ("refusal", scripted_reply(ALL_ABSENT, stop_reason="refusal"), RunOutcome.REFUSED),
        ("max_tokens", scripted_reply(ALL_ABSENT), RunOutcome.TRUNCATED),
        ("end_turn", _no_field_lines(), RunOutcome.UNPARSEABLE),
        ("end_turn", make_reply([]), RunOutcome.UNPARSEABLE),
        ("end_turn", scripted_reply(ALL_ABSENT), RunOutcome.SUCCEEDED),
        ("stop_sequence", scripted_reply(ALL_ABSENT), RunOutcome.SUCCEEDED),
        ("pause_turn", scripted_reply(ALL_ABSENT), RunOutcome.SUCCEEDED),
        ("model_context_window_exceeded", scripted_reply(ALL_ABSENT), RunOutcome.SUCCEEDED),
        (None, scripted_reply(ALL_ABSENT), RunOutcome.SUCCEEDED),
    ],
)
def test_a_reply_outcome_follows_the_spec_order(
    stop_reason: str | None, reply: ModelReply, outcome: RunOutcome
) -> None:
    """A refusal wins over everything; a cut off reply is never read as 19
    absent fields, even when its lines parse."""
    assert attempt_outcome(stop_reason, parse_reply(reply.raw, UNITS)) is outcome


def test_a_refusal_wins_over_a_reply_with_no_field_lines() -> None:
    parsed = parse_reply(_no_field_lines().raw, UNITS)
    assert attempt_outcome("refusal", parsed) is RunOutcome.REFUSED
    assert attempt_outcome("max_tokens", parsed) is RunOutcome.TRUNCATED


# --- attempts through the endpoint -------------------------------------------


def test_unparseable_then_valid_gives_two_rows_and_a_pending_claim(
    intake: IntakeFactory, db_session: Session
) -> None:
    app = intake(_no_field_lines(), _good())
    body = _post(app)
    assert body["status"] == "pending_review"
    assert len(body["fields"]) == 19
    assert _outcomes(db_session, body["id"]) == [RunOutcome.UNPARSEABLE, RunOutcome.SUCCEEDED]
    assert app.fake.calls == 2


def test_truncated_then_valid_gives_a_pending_claim(
    intake: IntakeFactory, db_session: Session
) -> None:
    cut = scripted_reply(packet_lines(dev_packet(0)), stop_reason="max_tokens")
    body = _post(intake(cut, _good()))
    assert body["status"] == "pending_review"
    assert _outcomes(db_session, body["id"]) == [RunOutcome.TRUNCATED, RunOutcome.SUCCEEDED]


def test_attempts_used_up_give_a_failed_claim_with_no_fields(
    intake: IntakeFactory, db_session: Session
) -> None:
    app = intake(_no_field_lines(), _no_field_lines(), _good())
    body = _post(app)
    assert body["status"] == "failed"
    assert body["fields"] == []
    assert _outcomes(db_session, body["id"]) == [RunOutcome.UNPARSEABLE] * 2
    assert app.fake.calls == 2


@pytest.mark.parametrize("attempts", [1, 3])
def test_the_attempt_limit_comes_from_settings(
    intake: IntakeFactory, db_session: Session, attempts: int
) -> None:
    app = intake(*[_no_field_lines()] * 3, _good(), extraction_max_attempts=attempts)
    body = _post(app)
    assert body["status"] == "failed"
    assert app.fake.calls == attempts
    assert len(_outcomes(db_session, body["id"])) == attempts


def test_a_refusal_fails_at_once(intake: IntakeFactory, db_session: Session) -> None:
    refused = scripted_reply(packet_lines(dev_packet(0)), stop_reason="refusal")
    app = intake(refused, _good())
    body = _post(app)
    assert body["status"] == "failed"
    assert body["fields"] == []
    assert _outcomes(db_session, body["id"]) == [RunOutcome.REFUSED]
    assert app.fake.calls == 1


def test_an_api_error_fails_the_claim_and_records_only_its_name(
    intake: IntakeFactory, db_session: Session
) -> None:
    app = intake(ModelCallError("APIConnectionError", request_id="req_err"), _good())
    body = _post(app)
    assert body["status"] == "failed"
    assert body["fields"] == []
    assert app.fake.calls == 1

    [run] = db_session.execute(
        select(ExtractionRun).where(ExtractionRun.claim_id == uuid.UUID(body["id"]))
    ).scalars()
    assert run.outcome is RunOutcome.API_ERROR
    assert run.error_type == "APIConnectionError"
    assert run.request_id == "req_err"
    assert run.raw_reply is None
    assert run.model_returned is None
    assert (run.input_tokens, run.output_tokens, run.stop_reason) == (None, None, None)


def test_an_earlier_attempt_row_survives_a_later_api_error(
    intake: IntakeFactory, db_session: Session
) -> None:
    body = _post(intake(_no_field_lines(), ModelCallError("APIStatusError")))
    assert body["status"] == "failed"
    assert _outcomes(db_session, body["id"]) == [RunOutcome.UNPARSEABLE, RunOutcome.API_ERROR]


def test_a_failed_claim_leaves_no_paused_thread(intake: IntakeFactory) -> None:
    app = intake(ModelCallError("APITimeoutError"))
    body = _post(app)
    state = app.graph.get_state(thread_config(uuid.UUID(body["id"])))
    assert state.next == ()
    assert state.interrupts == ()


def test_each_attempt_logs_numbers_and_names_only(
    intake: IntakeFactory, extract_log: LogCollector
) -> None:
    _post(intake(_no_field_lines(), _good()))
    events = [r.event_data for r in extract_log.events("extraction.attempt")]
    assert [e["outcome"] for e in events] == ["unparseable", "succeeded"]
    assert events[0] == {
        "attempt": 1,
        "outcome": "unparseable",
        "input_tokens": 1000,
        "output_tokens": 500,
        "stop_reason": "end_turn",
        "latency_ms": events[0]["latency_ms"],
        "ignored_lines": 1,
    }
    assert isinstance(events[0]["latency_ms"], int)


# --- the catch all -----------------------------------------------------------


def test_an_unexpected_error_before_the_fields_are_saved_fails_the_claim(
    intake: IntakeFactory, db_session: Session
) -> None:
    """The fake raises a plain RuntimeError when its script runs out: a bug,
    not a `ModelCallError`. The answer is still 201 with status `failed`, and
    the log names only the error's class."""
    collector = LogCollector()
    api_logger = logging.getLogger("claim_intake.api.claims")
    level = api_logger.level
    api_logger.setLevel(logging.INFO)
    api_logger.addHandler(collector)
    try:
        body = _post(intake())
    finally:
        api_logger.removeHandler(collector)
        api_logger.setLevel(level)

    assert body["status"] == "failed"
    assert body["fields"] == []
    assert _outcomes(db_session, body["id"]) == []
    [event] = collector.events("extraction.unexpected_error")
    assert event.event_data == {"error_type": "RuntimeError"}
    assert getattr(event, "claim_id", None) == body["id"]


def test_when_the_failure_update_itself_fails_the_answer_is_still_201(
    intake: IntakeFactory, db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never a 500: the claim stays `extracting` for the startup step to fail,
    and both log lines name only an error class."""

    def broken_update(*args: object, **kwargs: object) -> bool:
        raise OperationalError("UPDATE claim", {"secret": "Tariq Whitfield"}, Exception("down"))

    monkeypatch.setattr(claims_api, "fail_if_extracting", broken_update)
    collector = LogCollector()
    api_logger = logging.getLogger("claim_intake.api.claims")
    level = api_logger.level
    api_logger.setLevel(logging.INFO)
    api_logger.addHandler(collector)
    try:
        body = _post(intake())
    finally:
        api_logger.removeHandler(collector)
        api_logger.setLevel(level)

    assert body["status"] == "extracting"
    assert body["fields"] == []
    [unexpected] = collector.events("extraction.unexpected_error")
    [update_failed] = collector.events("extraction.fail_update_failed")
    assert unexpected.event_data == {"error_type": "RuntimeError"}
    assert update_failed.event_data == {"error_type": "OperationalError"}
    status = db_session.execute(
        select(Claim.status).where(Claim.id == uuid.UUID(body["id"]))
    ).scalar_one()
    assert status is ClaimStatus.EXTRACTING


def test_a_failure_after_the_fields_are_saved_leaves_the_claim_pending(
    intake: IntakeFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The conditional update changes nothing once the claim left `extracting`."""
    real_log_event = extract.log_event

    def failing_after_save(logger: Any, event: str, **data: EventValue) -> None:
        if event == "extraction.finished":
            raise RuntimeError("after transaction 3")
        real_log_event(logger, event, **data)

    monkeypatch.setattr(extract, "log_event", failing_after_save)
    body = _post(intake(_good()))
    assert body["status"] == "pending_review"
    assert len(body["fields"]) == 19
