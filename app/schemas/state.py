"""
app/schemas/state.py
LangGraph shared state — the single source of truth flowing through every node.
"""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


class ResearchDocument(BaseModel):
    """A single retrieved document with provenance."""
    id: str = Field(default="", description="Unique doc id")
    content: str
    source: str = Field(default="unknown")
    url: str = Field(default="")
    title: str = Field(default="")
    score: float = Field(default=0.0, description="Relevance score")
    retrieval_method: str = Field(default="unknown", description="vector|bm25|web|arxiv")
    verified: bool = Field(default=False)
    credibility_score: float = Field(default=0.5)


class ResearchPlan(BaseModel):
    """Structured plan produced by the Planner agent."""
    title: str
    objective: str
    sub_queries: list[str] = Field(default_factory=list)
    key_themes: list[str] = Field(default_factory=list)
    expected_sections: list[str] = Field(default_factory=list)


class CriticFeedback(BaseModel):
    """Feedback produced by the Critic agent."""
    confidence_score: float = Field(ge=0.0, le=1.0)
    issues: list[str] = Field(default_factory=list)
    approved_doc_ids: list[str] = Field(default_factory=list)
    needs_more_retrieval: bool = False
    hallucination_risk: str = Field(default="low", description="low|medium|high")


class ResearchState(BaseModel):
    """
    The complete shared state for the multi-agent research graph.
    Every node reads from and writes to this object.
    """

    # ── Input ────────────────────────────────────────────────────────────────
    user_query: str = Field(description="Original user research query")

    # ── Planning ─────────────────────────────────────────────────────────────
    research_plan: Optional[ResearchPlan] = None

    # ── Retrieval pipeline ────────────────────────────────────────────────────
    retrieved_docs: list[ResearchDocument] = Field(default_factory=list)
    ranked_docs: list[ResearchDocument] = Field(default_factory=list)
    verified_docs: list[ResearchDocument] = Field(default_factory=list)

    # ── Generation ────────────────────────────────────────────────────────────
    report_draft: str = Field(default="")
    final_report: str = Field(default="")

    # ── Control flow ─────────────────────────────────────────────────────────
    iteration_count: int = Field(default=0)
    max_iterations: int = Field(default=3)
    critic_feedback: Optional[CriticFeedback] = None
    error: Optional[str] = None

    # ── Observability ─────────────────────────────────────────────────────────
    agent_logs: list[dict[str, Any]] = Field(default_factory=list)
    token_usage: dict[str, int] = Field(
        default_factory=lambda: {"prompt": 0, "completion": 0, "total": 0}
    )
    latency_ms: dict[str, float] = Field(default_factory=dict)
