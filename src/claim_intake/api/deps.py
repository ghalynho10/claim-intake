"""Shared FastAPI dependencies.

Each one hands a route something the app factory or lifespan built once, read
from `app.state`, so tests can swap any of them per app.
"""

from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from claim_intake.claims_system.client import ClaimsSystemClient
from claim_intake.config import Settings
from claim_intake.graph.flow import IntakeGraph


def get_engine(request: Request) -> Engine:
    """Hand routes the one engine the lifespan built, so tests can swap it per app."""
    engine: Engine = request.app.state.engine
    return engine


def get_sessions(request: Request) -> sessionmaker[Session]:
    """The one session factory shared by routes and the graph's nodes."""
    sessions: sessionmaker[Session] = request.app.state.sessions
    return sessions


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_graph(request: Request) -> IntakeGraph | None:
    """The compiled intake graph, or None when no model client is configured."""
    graph: IntakeGraph | None = request.app.state.graph
    return graph


def get_claims_system(request: Request) -> ClaimsSystemClient:
    """The one claims system client, shared with the graph's `save` node."""
    client: ClaimsSystemClient = request.app.state.claims_system
    return client


EngineDep = Annotated[Engine, Depends(get_engine)]
SessionsDep = Annotated[sessionmaker[Session], Depends(get_sessions)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
GraphDep = Annotated[IntakeGraph | None, Depends(get_graph)]
ClaimsSystemDep = Annotated[ClaimsSystemClient, Depends(get_claims_system)]
