"""Rejections before any paid call (AC-8) and the startup step (AC-9)."""

import logging
import secrets
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import DBAPIError, OperationalError
from sqlalchemy.orm import Session, sessionmaker

from claim_intake.api import app as app_module
from claim_intake.api.app import create_app, fail_stranded_claims
from claim_intake.config import Settings
from claim_intake.db.claims import create_claim
from claim_intake.db.models import Claim
from claim_intake.db.states import ClaimStatus, DocumentKind
from claim_intake.fields import FieldName
from claim_intake.llm.fake import FakeModelClient, ScriptedLine, scripted_reply
from conftest import IntakeFactory, LogCollector, build_settings

ALL_ABSENT = scripted_reply([ScriptedLine(f.value, None) for f in FieldName])
LIMIT = 100


def _claims(session: Session) -> int:
    return session.execute(select(func.count()).select_from(Claim)).scalar_one()


@pytest.mark.parametrize(
    ("body", "overrides", "code", "detail"),
    [
        (
            {"text": "A" * (LIMIT + 1), "kind": "email"},
            {},
            413,
            f"document is longer than {LIMIT} characters",
        ),
        ({"text": " \n\t\n  ", "kind": "email"}, {}, 422, "document has no non blank line"),
        ({"text": "", "kind": "form"}, {}, 422, "document has no non blank line"),
        ({"text": "Hello", "kind": "email"}, {"anthropic_api_key": None}, 503, None),
        ({"text": "Hello", "kind": "email"}, {"anthropic_api_key": "   "}, 503, None),
        # The key is checked before the length, the length before blank lines.
        ({"text": "A" * (LIMIT + 1), "kind": "email"}, {"anthropic_api_key": None}, 503, None),
        ({"text": " " * (LIMIT + 1), "kind": "email"}, {}, 413, None),
    ],
)
def test_a_rejected_request_stores_nothing_and_calls_no_model(
    intake: IntakeFactory,
    db_session: Session,
    body: dict[str, str],
    overrides: dict[str, Any],
    code: int,
    detail: str | None,
) -> None:
    app = intake(ALL_ABSENT, max_document_chars=LIMIT, **overrides)
    before = _claims(db_session)
    response = app.client.post("/api/claims", json=body)
    assert response.status_code == code, response.text
    if detail is not None:
        assert response.json() == {"detail": detail}
    if code == 503:
        assert response.json() == {"detail": "extraction is not configured"}
    assert _claims(db_session) == before
    assert app.fake.calls == 0


def test_the_413_message_states_the_limit_never_the_content(intake: IntakeFactory) -> None:
    text = "Secret claim line about Tariq " * 10
    app = intake(ALL_ABSENT, max_document_chars=LIMIT)
    response = app.client.post("/api/claims", json={"text": text, "kind": "email"})
    assert response.status_code == 413
    assert "Tariq" not in response.text
    assert "Secret" not in response.text


@pytest.mark.parametrize(
    "body",
    [
        {"text": "Hello"},
        {"text": "Hello", "kind": "letter"},
        {"kind": "email"},
        {"text": 5, "kind": "email"},
        # Postgres text cannot hold NUL: refused here, never a 500 at insert.
        {"text": "Policy P-1\x00\nLoss date 2026-01-02", "kind": "email"},
        {"text": "\x00", "kind": "form"},
    ],
)
def test_an_invalid_body_gets_422_from_validation(
    intake: IntakeFactory, db_session: Session, body: dict[str, Any]
) -> None:
    app = intake(ALL_ABSENT)
    before = _claims(db_session)
    response = app.client.post("/api/claims", json=body)
    assert response.status_code == 422
    assert _claims(db_session) == before
    assert app.fake.calls == 0


@pytest.mark.parametrize(
    "body",
    [
        # A NUL in the text: the error's input would be the text itself.
        lambda marker: {"text": f"{marker}\x00", "kind": "email"},
        # A missing kind: the error's input would be the whole body.
        lambda marker: {"text": marker, "source_ref": marker},
        # A wrong kind: the error's input would be the kind sent.
        lambda marker: {"text": marker, "kind": marker},
    ],
)
def test_a_422_never_echoes_the_submitted_values(
    intake: IntakeFactory, body: Callable[[str], dict[str, Any]]
) -> None:
    marker = f"Claim {secrets.token_hex(8)}"
    app = intake(ALL_ABSENT)
    response = app.client.post("/api/claims", json=body(marker))
    assert response.status_code == 422
    assert marker not in response.text
    for error in response.json()["detail"]:
        assert set(error) == {"loc", "msg", "type"}


def test_a_nul_in_source_ref_gets_422_and_stores_nothing(
    intake: IntakeFactory, db_session: Session
) -> None:
    app = intake(ALL_ABSENT)
    response = app.client.post(
        "/api/claims",
        json={"text": "Policy P-1\nLoss date 2026-01-02", "kind": "email", "source_ref": "P-1\x00"},
    )
    assert response.status_code == 422
    assert [error["loc"] for error in response.json()["detail"]] == [["body", "source_ref"]]
    assert _claims(db_session) == 0
    assert app.fake.calls == 0


def test_a_database_error_never_carries_the_bound_values(
    sessions: sessionmaker[Session],
) -> None:
    """The engine hides parameters, so a statement that fails on the document
    text (here a NUL, written past the api check) names no claim value."""
    marker = f"Claim text {secrets.token_hex(8)}"
    with pytest.raises(DBAPIError) as caught, sessions.begin() as session:
        create_claim(
            session,
            kind=DocumentKind.EMAIL,
            text=f"{marker}\x00",
            source_ref=marker,
            units=[marker],
        )
    message = str(caught.value)
    assert marker not in message
    assert "hide_parameters" in message


def test_the_length_is_counted_in_code_points_on_the_text_as_received(
    intake: IntakeFactory,
) -> None:
    """Exactly at the limit passes: "é" is one code point (two bytes in UTF-8)."""
    app = intake(ALL_ABSENT, max_document_chars=LIMIT)
    response = app.client.post("/api/claims", json={"text": "é" * LIMIT, "kind": "email"})
    assert response.status_code == 201
    assert app.fake.calls == 1


# --- the startup step (AC-9) -------------------------------------------------


def _claim_at(sessions: sessionmaker[Session], status: ClaimStatus) -> Claim:
    with sessions.begin() as session:
        claim = Claim(status=status)
        session.add(claim)
    return claim


def test_the_startup_step_fails_only_claims_still_extracting(
    sessions: sessionmaker[Session], db_session: Session
) -> None:
    stranded = _claim_at(sessions, ClaimStatus.EXTRACTING)
    pending = _claim_at(sessions, ClaimStatus.PENDING_REVIEW)
    failed = _claim_at(sessions, ClaimStatus.FAILED)

    assert fail_stranded_claims(sessions) >= 1

    def status_of(claim: Claim) -> ClaimStatus:
        return db_session.execute(select(Claim.status).where(Claim.id == claim.id)).scalar_one()

    assert status_of(stranded) is ClaimStatus.FAILED
    assert status_of(pending) is ClaimStatus.PENDING_REVIEW
    assert status_of(failed) is ClaimStatus.FAILED


def test_the_app_runs_the_startup_step_and_logs_the_count(
    settings: Settings, sessions: sessionmaker[Session], db_session: Session
) -> None:
    stranded = _claim_at(sessions, ClaimStatus.EXTRACTING)
    collector = LogCollector()
    app_logger = logging.getLogger("claim_intake.api.app")
    app = create_app(
        build_settings(settings.database_url),
        model_client=FakeModelClient([]),
        sessions=sessions,
        run_startup_sweep=True,
    )
    level = app_logger.level
    app_logger.setLevel(logging.INFO)
    app_logger.addHandler(collector)
    try:
        with TestClient(app):
            pass
    finally:
        app_logger.removeHandler(collector)
        app_logger.setLevel(level)

    status = db_session.execute(select(Claim.status).where(Claim.id == stranded.id)).scalar_one()
    assert status is ClaimStatus.FAILED
    [event] = collector.events("startup.stranded_claims_failed")
    count = event.event_data["count"]
    assert isinstance(count, int) and count >= 1


def test_a_database_error_in_the_startup_step_still_lets_the_app_start(
    settings: Settings,
    sessions: sessionmaker[Session],
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The app comes up so /health can report the database; the claim stays
    `extracting` for the next start; the log names only the error class."""
    stranded = _claim_at(sessions, ClaimStatus.EXTRACTING)

    def database_down(session: Session) -> int:
        raise OperationalError("UPDATE claim", {}, Exception("host db, user claim_app"))

    monkeypatch.setattr(app_module, "fail_extracting_claims", database_down)
    collector = LogCollector()
    app_logger = logging.getLogger("claim_intake.api.app")
    level = app_logger.level
    app_logger.setLevel(logging.INFO)
    app_logger.addHandler(collector)
    app = create_app(
        build_settings(settings.database_url),
        model_client=FakeModelClient([]),
        sessions=sessions,
        run_startup_sweep=True,
    )
    try:
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
    finally:
        app_logger.removeHandler(collector)
        app_logger.setLevel(level)

    [event] = collector.events("startup.sweep_skipped")
    assert event.event_data == {"error_type": "OperationalError"}
    assert collector.events("startup.stranded_claims_failed") == []
    status = db_session.execute(select(Claim.status).where(Claim.id == stranded.id)).scalar_one()
    assert status is ClaimStatus.EXTRACTING
