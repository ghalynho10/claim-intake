"""The FastAPI app factory.

Run with `uvicorn claim_intake.api.app:create_app --factory`. Settings are built
here, so a bad value stops the process before it serves anything. The lifespan
builds the intake graph once, with its checkpointer, model client and the one
session factory that routes and graph nodes share.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import Connection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import ConnectionPool
from sqlalchemy.orm import Session, sessionmaker

from claim_intake import __version__
from claim_intake.api import claims, health
from claim_intake.api.middleware import RequestIdMiddleware
from claim_intake.config import Settings, load_or_exit
from claim_intake.db.engine import make_engine
from claim_intake.db.urls import checkpointer_conninfo
from claim_intake.graph.extract import GraphDeps
from claim_intake.graph.flow import build_graph
from claim_intake.llm.client import ModelClient
from claim_intake.logging import configure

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


def create_app(
    settings: Settings | None = None,
    *,
    model_client: ModelClient | None = None,
    sessions: sessionmaker[Session] | None = None,
) -> FastAPI:
    if settings is None:
        settings = load_or_exit(Settings)
    # The Uvicorn CLI cannot pass log_config=None, so this replaces Uvicorn's
    # handlers instead: the factory runs before Uvicorn logs its first line.
    configure(settings.log_level)
    engine = make_engine(settings.database_url)
    if sessions is None:
        sessions = sessionmaker(engine, expire_on_commit=False)
    pool = _checkpoint_pool(settings.database_url)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info("claim-intake %s starting", __version__)
        pool.open(wait=False)
        if model_client is not None:
            deps = GraphDeps(model_client=model_client, sessions=sessions, settings=settings)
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
    app.add_middleware(RequestIdMiddleware)
    app.include_router(health.router)
    app.include_router(claims.router)
    return app
