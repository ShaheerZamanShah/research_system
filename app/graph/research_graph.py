"""
app/graph/research_graph.py
LangGraph stateful multi-agent workflow.

Graph topology:
  START → planner → retriever → reranker → critic → writer → END
                      ↑___________________________|
                         (reflection loop if needs_more)
"""

from __future__ import annotations

import time
from typing import Literal

from app.schemas.state import ResearchState
from app.agents.planner import PlannerAgent
from app.agents.retriever import RetrieverAgent
from app.agents.critic import CriticAgent
from app.agents.writer import WriterAgent
from app.agents.memory import MemoryAgent
from app.rag.reranker import CrossEncoderReranker
from app.utils.logger import get_logger

log = get_logger("ResearchGraph")


# ─── Node wrappers ────────────────────────────────────────────────────────────
# LangGraph nodes receive the state dict and return a partial update dict.
# We use Pydantic models internally and convert at the boundary.

def _state_to_dict(state: ResearchState) -> dict:
    return state.model_dump()

def _dict_to_state(d: dict) -> ResearchState:
    return ResearchState(**d)


def make_planner_node(agent: PlannerAgent):
    def node(state: dict) -> dict:
        s = _dict_to_state(state)
        updated = agent.run(s)
        return _state_to_dict(updated)
    return node


def make_retriever_node(agent: RetrieverAgent):
    def node(state: dict) -> dict:
        s = _dict_to_state(state)
        # Use agent's run method which properly handles async
        updated = agent.run(s)
        return _state_to_dict(updated)
    return node


def make_reranker_node(reranker: CrossEncoderReranker):
    def node(state: dict) -> dict:
        s = _dict_to_state(state)
        t0 = time.perf_counter()
        if s.ranked_docs:
            s.latency_ms["reranker"] = 0.0
            log.info("Reranker skipped (ranked docs already present)")
            return _state_to_dict(s)
        if s.retrieved_docs:
            ranked = reranker.rerank(s.user_query, s.retrieved_docs)
            s.ranked_docs = ranked
        s.latency_ms["reranker"] = (time.perf_counter() - t0) * 1000
        log.info(f"Reranker: {len(s.ranked_docs)} docs ranked")
        return _state_to_dict(s)
    return node


def make_critic_node(agent: CriticAgent):
    def node(state: dict) -> dict:
        s = _dict_to_state(state)
        updated = agent.run(s)
        return _state_to_dict(updated)
    return node


def make_writer_node(agent: WriterAgent):
    def node(state: dict) -> dict:
        s = _dict_to_state(state)
        updated = agent.run(s)
        return _state_to_dict(updated)
    return node


# ─── Conditional edge ─────────────────────────────────────────────────────────

def should_loop(state: dict) -> Literal["retriever", "writer"]:
    """
    After the critic runs, decide whether to loop back for more retrieval
    or proceed to writing.
    """
    s = _dict_to_state(state)
    fb = s.critic_feedback
    if fb and fb.needs_more_retrieval and s.iteration_count < s.max_iterations:
        log.info(
            f"Reflection loop: confidence={fb.confidence_score:.2f} "
            f"needs_more=True → back to retriever"
        )
        return "retriever"
    log.info("Critic satisfied → proceeding to writer")
    return "writer"


# ─── Graph builder ────────────────────────────────────────────────────────────

def build_research_graph(
    planner: PlannerAgent,
    retriever: RetrieverAgent,
    reranker: CrossEncoderReranker,
    critic: CriticAgent,
    writer: WriterAgent,
):
    """
    Construct and compile the LangGraph StateGraph.
    Returns a compiled runnable.
    """
    try:
        from langgraph.graph import StateGraph, END, START
    except ImportError:
        log.error("langgraph not installed — cannot build graph")
        raise

    # LangGraph needs a TypedDict or Annotated state; we use plain dict here
    # and convert at node boundaries via Pydantic models.
    graph = StateGraph(dict)

    # Register nodes
    graph.add_node("planner", make_planner_node(planner))
    graph.add_node("retriever", make_retriever_node(retriever))
    graph.add_node("reranker", make_reranker_node(reranker))
    graph.add_node("critic", make_critic_node(critic))
    graph.add_node("writer", make_writer_node(writer))

    # Edges
    graph.set_entry_point("planner")
    graph.add_edge("planner", "retriever")
    graph.add_edge("retriever", "reranker")
    graph.add_edge("reranker", "critic")

    # Conditional: critic decides loop vs write
    graph.add_conditional_edges(
        "critic",
        should_loop,
        {"retriever": "retriever", "writer": "writer"},
    )
    graph.add_edge("writer", END)

    compiled = graph.compile()
    log.info("Research graph compiled successfully")
    return compiled


# ─── High-level runner ────────────────────────────────────────────────────────

def run_research(
    query: str,
    compiled_graph,
    memory: MemoryAgent | None = None,
    max_iterations: int = 3,
) -> ResearchState:
    """
    Execute the full research pipeline for a query.
    Returns the final ResearchState.
    """
    log.info(f"Starting research: '{query[:80]}'")
    t_start = time.perf_counter()

    # Inject memory context as seed documents (best-effort)
    seed_docs = memory.inject_context(query) if memory else []

    initial_state = ResearchState(
        user_query=query,
        retrieved_docs=seed_docs,
        max_iterations=max_iterations,
    )

    result_dict = compiled_graph.invoke(_state_to_dict(initial_state))
    result = _dict_to_state(result_dict)

    total_ms = (time.perf_counter() - t_start) * 1000
    result.latency_ms["total"] = total_ms

    # Persist to memory
    if memory and result.final_report:
        sources = [d.url for d in result.verified_docs if d.url]
        summary = result.final_report[:500]
        memory.save(query, summary, sources)

    log.info(
        f"Research complete | iterations={result.iteration_count} | "
        f"docs={len(result.verified_docs)} | total={total_ms:.0f}ms"
    )
    return result
