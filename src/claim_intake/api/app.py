"""The FastAPI app factory.

Run with `uvicorn claim_intake.api.app:create_app --factory`. Settings are built
here, so a bad value stops the process before it serves anything. The lifespan
first fails any claim stranded at `extracting`, then builds the intake graph
once, with its checkpointer, model client, claims system client and the one
session factory that routes and graph nodes share. The review pages and their
static files are mounted here too.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import Connection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import ConnectionPool
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from claim_intake import __version__
from claim_intake.api import claims, health
from claim_intake.api.errors import register_error_handlers
from claim_intake.api.middleware import RequestIdMiddleware
from claim_intake.claims_system.client import ClaimsSystemClient, PostgresClaimsSystem
from claim_intake.config import Settings, load_or_exit
from claim_intake.db.claims import fail_extracting_claims
from claim_intake.db.engine import make_engine
from claim_intake.db.urls import checkpointer_conninfo
from claim_intake.graph.extract import GraphDeps
from claim_intake.graph.flow import build_graph
from claim_intake.llm.anthropic_client import AnthropicModelClient
from claim_intake.llm.client import ModelClient
from claim_intake.logging import configure, log_event
from claim_intake.ui import router as review
from claim_intake.ui.errors import register_review_error_handlers
from claim_intake.ui.pages import STATIC_DIR

logger = logging.getLogger(__name__)

# One Uvicorn worker (spec 0001); checkpoint reads and writes are short, so a
# few connections cover the thread pool. None open until the first request.
CHECKPOINT_POOL_MAX = 4


def _checkpoint_pool(database_url: str) -> ConnectionPool[Connection[DictRow]]:
    return ConnectionPool(
        checkpointer_conninfo(database_url),
        connection_class=Connection[DictRow],
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        min_size=0,
        max_size=CHECKPOINT_POOL_MAX,
        open=False,
    )


def fail_stranded_claims(sessions: sessionmaker[Session]) -> int:
    """The startup step: every claim still `extracting` is set to `failed`.

    This rests on the one worker assumption (spec 0001: one Uvicorn worker).
    When this process starts, none of its own requests is running and no other
    process extracts, so any claim at `extracting` was stranded by a process
    that died mid call. With more than one worker this would fail claims that
    are still being extracted; a lease replaces it at the Phase 2 queue.
    """
    with sessions.begin() as session:
        count = fail_extracting_claims(session)
    log_event(logger, "startup.stranded_claims_failed", count=count)
    return count


def create_app(
    settings: Settings | None = None,
    *,
    model_client: ModelClient | None = None,
    sessions: sessionmaker[Session] | None = None,
    claims_system: ClaimsSystemClient | None = None,
    run_startup_sweep: bool = True,
) -> FastAPI:
    """Build the app. Tests pass `run_startup_sweep=False`, so starting an app
    never touches claims a test has set up, and may pass a claims system client
    that fails on purpose."""
    if settings is None:
        settings = load_or_exit(Settings)
    # The Uvicorn CLI cannot pass log_config=None, so this replaces Uvicorn's
    # handlers instead: the factory runs before Uvicorn logs its first line.
    configure(settings.log_level)
    engine = make_engine(settings.database_url)
    if sessions is None:
        sessions = sessionmaker(engine, expire_on_commit=False)
    pool = _checkpoint_pool(settings.database_url)
    if claims_system is None:
        claims_system = PostgresClaimsSystem()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info("claim-intake %s starting", __version__)
        if run_startup_sweep:
            try:
                fail_stranded_claims(sessions)
            except SQLAlchemyError as exc:
                # The app still starts, so /health can report the database as
                # unavailable (spec 0001); the next start runs the step again.
                # The class name only: driver messages can name hosts and users.
                log_event(logger, "startup.sweep_skipped", error_type=type(exc).__name__)
        pool.open(wait=False)
        # Tests pass a fake; otherwise the real client, when a key is set.
        # Without either, the graph stays None and intake answers 503.
        client = model_client
        if client is None and settings.anthropic_api_key is not None:
            client = AnthropicModelClient(settings)
        if client is not None:
            deps = GraphDeps(
                model_client=client,
                sessions=sessions,
                settings=settings,
                claims_system=claims_system,
            )
            app.state.graph = build_graph(deps, PostgresSaver(pool))
        yield
        pool.close()
        engine.dispose()
        logger.info("claim-intake stopped")

    app = FastAPI(title="claim-intake", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.engine = engine
    app.state.sessions = sessions
    app.state.graph = None
    app.state.claims_system = claims_system
    app.add_middleware(RequestIdMiddleware)
    register_error_handlers(app)
    register_review_error_handlers(app)
    app.include_router(health.router)
    app.include_router(claims.router)
    app.include_router(review.router)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
