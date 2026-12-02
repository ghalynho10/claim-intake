"""Shared fixtures. Tests run against a real PostgreSQL test database.

Needs TEST_DATABASE_URL (the claim_app role on a database whose name ends in
`_test`), MIGRATE_DATABASE_URL and ADMIN_DATABASE_URL, from the environment
only: tests never read `.env` (run `uv run --env-file .env pytest` to load it
into the environment yourself). The owner URL is pointed at the test database automatically. The
session bootstraps and migrates the test database once (creating it if missing).
"""

import logging
import secrets
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import psycopg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import Connection, Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from claim_intake.api.app import create_app
from claim_intake.claims_system.client import ClaimsSystemClient
from claim_intake.config import (
    DEFAULT_MODEL,
    ExtractionSettings,
    MigrateSettings,
    PostgresUrl,
    Settings,
)
from claim_intake.db import migrate
from claim_intake.db.engine import make_engine
from claim_intake.db.models import Claim, Document, EvidenceUnit
from claim_intake.db.states import ClaimStatus, DocumentKind
from claim_intake.db.urls import CHECKPOINT_SCHEMA, database_name, with_database
from claim_intake.graph.flow import IntakeGraph
from claim_intake.llm.client import ModelCallError, ModelReply
from claim_intake.llm.fake import FakeModelClient
from claim_intake.logging import ContextFilter

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")


class _TestEnv(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")

    test_database_url: PostgresUrl | None = None
    migrate_database_url: PostgresUrl | None = None
    admin_database_url: PostgresUrl | None = None


@pytest.fixture(scope="session")
def migrate_settings() -> MigrateSettings:
    env = _TestEnv()
    missing = [
        name
        for name in ("test_database_url", "migrate_database_url", "admin_database_url")
        if getattr(env, name) is None
    ]
    if missing:
        pytest.fail(f"set {', '.join(n.upper() for n in missing)} (see .env.example)")
    assert env.test_database_url and env.migrate_database_url and env.admin_database_url

    test_db = database_name(env.test_database_url)
    if not test_db.endswith("_test"):
        pytest.fail("refusing to run: the TEST_DATABASE_URL database name must end in _test")

    return MigrateSettings(
        _env_file=None,
        database_url=env.test_database_url,
        migrate_database_url=with_database(env.migrate_database_url, test_db),
        admin_database_url=env.admin_database_url,
        log_level="WARNING",
    )


def _extraction_values() -> dict[str, object]:
    """Every extraction setting, so nothing comes from the shell or .env.

    The API key is a fresh random token: fakes and mock transports never send
    it anywhere.
    """
    return {
        "anthropic_api_key": SecretStr(secrets.token_hex(8)),
        "extraction_model": DEFAULT_MODEL,
        "extraction_effort": "medium",
        "extraction_max_tokens": 2000,
        "extraction_max_attempts": 2,
        "anthropic_max_retries": 0,
        "anthropic_timeout_seconds": 60,
        "max_document_chars": 5000,
    }


def build_extraction_settings(**overrides: object) -> ExtractionSettings:
    """Extraction settings with every field given (the loader's and the client's)."""
    values = _extraction_values() | overrides
    return ExtractionSettings(_env_file=None, **values)  # type: ignore[arg-type]


def build_settings(database_url: str, **overrides: object) -> Settings:
    """App settings with every field given, so nothing comes from the shell or .env."""
    values = {"database_url": database_url, "log_level": "WARNING"} | _extraction_values()
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


@pytest.fixture(scope="session")
def settings(migrate_settings: MigrateSettings) -> Iterator[Settings]:
    migrate.run(migrate_settings, pyproject=ROOT / "pyproject.toml")
    yield build_settings(migrate_settings.database_url)
    # Checkpointer tests use uuid thread ids; clear their rows at the end.
    with psycopg.connect(migrate_settings.migrate_database_url, autocommit=True) as conn:
        tables = ", ".join(f"{CHECKPOINT_SCHEMA}.{t}" for t in CHECKPOINT_TABLES)
        conn.execute(f"TRUNCATE {tables}")


@pytest.fixture(scope="session")
def engine(settings: Settings) -> Iterator[Engine]:
    """Connects as claim_app, so tests exercise the real grants."""
    engine = make_engine(settings.database_url)
    yield engine
    engine.dispose()


@pytest.fixture
def db_connection(engine: Engine) -> Iterator[Connection]:
    """One connection inside an outer transaction that is rolled back after the test."""
    with engine.connect() as conn:
        outer = conn.begin()
        try:
            yield conn
        finally:
            outer.rollback()


@pytest.fixture
def db_session(db_connection: Connection) -> Iterator[Session]:
    """A session whose work is rolled back after the test (SAVEPOINT based)."""
    session = Session(bind=db_connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def sessions(db_connection: Connection) -> sessionmaker[Session]:
    """The session factory the app and graph get in tests: bound to the test
    connection, so a commit only releases a savepoint and every layer sees the
    same rows, all rolled back at the end."""
    return sessionmaker(
        bind=db_connection, join_transaction_mode="create_savepoint", expire_on_commit=False
    )


@dataclass
class ClaimChain:
    claim: Claim
    document: Document
    units: list[EvidenceUnit]


ChainFactory = Callable[..., ClaimChain]
Violates = Callable[[str], AbstractContextManager[None]]


@pytest.fixture
def claim_chain(db_session: Session) -> ChainFactory:
    """Builds a claim, one document at the claim's version, and its ordered
    evidence units: the chain most data model tests stand on."""

    def make(
        unit_texts: Sequence[str] = ("Policy number: P-1", "Loss date: 2026-01-02"),
        claim: Claim | None = None,
        claim_version: int = 1,
    ) -> ClaimChain:
        if claim is None:
            claim = Claim(status=ClaimStatus.EXTRACTING)
            db_session.add(claim)
            db_session.flush()
        document = Document(
            claim_id=claim.id,
            claim_version=claim_version,
            kind=DocumentKind.EMAIL,
            text="\n".join(unit_texts),
        )
        db_session.add(document)
        db_session.flush()
        units = [
            EvidenceUnit(document_id=document.id, position=i, text=t)
            for i, t in enumerate(unit_texts)
        ]
        db_session.add_all(units)
        db_session.flush()
        return ClaimChain(claim, document, units)

    return make


@pytest.fixture
def violates(db_session: Session) -> Violates:
    """`with violates("uq_x"): ...` expects the block's flush or statement to
    fail on exactly that constraint, inside a savepoint so the test goes on."""

    @contextmanager
    def check(constraint: str) -> Iterator[None]:
        with pytest.raises(IntegrityError) as caught, db_session.begin_nested():
            yield
            db_session.flush()
        diag = getattr(caught.value.orig, "diag", None)
        assert diag is not None and diag.constraint_name == constraint

    return check


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as client:
        yield client


class LogCollector(logging.Handler):
    """Keeps the extract step's log records, with the context filter applied so
    each carries `request_id` and `claim_id` as the real handler would."""

    def __init__(self) -> None:
        super().__init__()
        self.addFilter(ContextFilter())
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def events(self, name: str) -> list[logging.LogRecord]:
        return [r for r in self.records if r.getMessage() == name]


@pytest.fixture
def app_log() -> Iterator[LogCollector]:
    """Every `claim_intake` log record at INFO and above, for checks on what
    the logs carry and never carry."""
    handler = LogCollector()
    logger = logging.getLogger("claim_intake")
    level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)


@pytest.fixture
def no_graph_client(settings: Settings, sessions: sessionmaker[Session]) -> Iterator[TestClient]:
    """The app with no API key and no model client, so it has no graph."""
    app_settings = build_settings(settings.database_url, anthropic_api_key=None)
    app = create_app(app_settings, sessions=sessions, run_startup_sweep=False)
    with TestClient(app) as client:
        assert app.state.graph is None
        yield client


@pytest.fixture
def extract_log() -> Iterator[LogCollector]:
    handler = LogCollector()
    logger = logging.getLogger("claim_intake.graph.extract")
    level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)


@dataclass
class Intake:
    """A running app wired to a scripted model client and the test connection."""

    client: TestClient
    fake: FakeModelClient
    app: FastAPI

    @property
    def graph(self) -> IntakeGraph:
        graph: IntakeGraph | None = self.app.state.graph
        assert graph is not None
        return graph


IntakeFactory = Callable[..., Intake]


@pytest.fixture
def intake(settings: Settings, sessions: sessionmaker[Session]) -> Iterator[IntakeFactory]:
    """`intake(reply, ...)` starts the app with a fake client that returns those
    replies in order. `claims_system=` swaps the claims system client; other
    keyword arguments override settings."""
    with ExitStack() as stack:

        def make(
            *script: ModelReply | ModelCallError,
            claims_system: ClaimsSystemClient | None = None,
            **overrides: object,
        ) -> Intake:
            fake = FakeModelClient(list(script))
            app_settings = build_settings(settings.database_url, **overrides)
            app = create_app(
                app_settings,
                model_client=fake,
                sessions=sessions,
                claims_system=claims_system,
                run_startup_sweep=False,
            )
            client = stack.enter_context(TestClient(app))
            return Intake(client, fake, app)

        yield make
