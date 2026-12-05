"""The intake graph: `extract`, then `review`, which pauses for a person, then `save`.

The pause has its own node, so resuming re runs only that node and never the
paid extraction. A failed claim skips `review`, so it leaves no paused thread.
The database is the source of truth: the decision (approve or reject) is
committed before the graph resumes, and `save` reads the decision from the
database by claim id, so after a reject it finds nothing to save.
"""

import logging
import uuid
from typing import Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt
from sqlalchemy.orm import Session, sessionmaker

from claim_intake.claims_system.client import ClaimsSystemClient
from claim_intake.db.claims import claim_status
from claim_intake.db.states import ClaimStatus
from claim_intake.graph.extract import GraphDeps, run_extraction
from claim_intake.graph.save import save_approved
from claim_intake.logging import log_event

logger = logging.getLogger(__name__)


class IntakeState(TypedDict):
    """Only the claim id: checkpoints are stored, so no claim text goes here."""

    claim_id: str


IntakeGraph = CompiledStateGraph[IntakeState, None, IntakeState, IntakeState]


def thread_config(claim_id: uuid.UUID) -> RunnableConfig:
    """The LangGraph `thread_id` is the claim id (spec 0001)."""
    return {"configurable": {"thread_id": str(claim_id)}}


def build_graph(deps: GraphDeps, checkpointer: BaseCheckpointSaver[str]) -> IntakeGraph:
    def extract(state: IntakeState) -> dict[str, str]:
        run_extraction(deps, uuid.UUID(state["claim_id"]))
        return {}

    def after_extract(state: IntakeState) -> Literal["review", "__end__"]:
        with deps.sessions() as session:
            status = claim_status(session, uuid.UUID(state["claim_id"]))
        return "review" if status == ClaimStatus.PENDING_REVIEW else "__end__"

    def review(state: IntakeState) -> dict[str, str]:
        # Nothing before the interrupt: on resume LangGraph runs this node again
        # from the top, so any work placed here would repeat.
        interrupt({"claim_id": state["claim_id"]})
        return {}

    def save(state: IntakeState) -> dict[str, str]:
        # save_approved returns FAILED for a write error and never raises for
        # one, so a failed save still ends the thread cleanly; Retry goes
        # around the graph.
        save_approved(deps.sessions, deps.claims_system, uuid.UUID(state["claim_id"]))
        return {}

    builder = StateGraph(IntakeState)
    builder.add_node("extract", extract)
    builder.add_node("review", review)
    builder.add_node("save", save)
    builder.add_edge(START, "extract")
    builder.add_conditional_edges("extract", after_extract, ["review", END])
    builder.add_edge("review", "save")
    builder.add_edge("save", END)
    return builder.compile(checkpointer=checkpointer)


def resume_after_decision(
    graph: IntakeGraph | None,
    sessions: sessionmaker[Session],
    client: ClaimsSystemClient,
    claim_id: uuid.UUID,
) -> None:
    """Resume the paused thread, or run the same save directly (spec 0005, step 3).

    Called only after the decision has committed, so whatever fails here, the
    decision is already stored. After an approval the save writes the record;
    after a reject it finds no approved decision and writes nothing, and the
    thread ends (spec 0007, AC-4). With no graph, no thread paused at
    `review`, or an error reading or resuming the thread, the save function
    runs directly; a second call after a save that already committed is a no op.
    """
    if graph is None:
        log_event(logger, "review.resume_fallback", reason="no_graph", error_type=None)
        save_approved(sessions, client, claim_id)
        return
    config = thread_config(claim_id)
    try:
        paused = "review" in graph.get_state(config).next
        if paused:
            graph.invoke(Command(resume=True), config, durability="sync")
            return
    except Exception as error:
        log_event(logger, "review.resume_fallback", reason="error", error_type=type(error).__name__)
        save_approved(sessions, client, claim_id)
        return
    log_event(logger, "review.resume_fallback", reason="no_paused_thread", error_type=None)
    save_approved(sessions, client, claim_id)
