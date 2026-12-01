"""The intake graph: `extract`, then `review`, which pauses for a person.

The pause has its own node, so resuming re runs only that node and never the
paid extraction. A failed claim skips `review`, so it leaves no paused thread.
The save node arrives with feature 6.
"""

import uuid
from typing import Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from claim_intake.db.claims import claim_status
from claim_intake.db.states import ClaimStatus
from claim_intake.graph.extract import GraphDeps, run_extraction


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

    builder = StateGraph(IntakeState)
    builder.add_node("extract", extract)
    builder.add_node("review", review)
    builder.add_edge(START, "extract")
    builder.add_conditional_edges("extract", after_extract, ["review", END])
    builder.add_edge("review", END)
    return builder.compile(checkpointer=checkpointer)
