"""
tests/test_pipeline.py
Unit and integration tests for the research system.
Run with: pytest tests/ -v
"""

from __future__ import annotations

import pytest
import asyncio
from unittest.mock import MagicMock, patch

from app.schemas.state import ResearchState, ResearchDocument, ResearchPlan, CriticFeedback


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_docs():
    return [
        ResearchDocument(
            id="doc1",
            content="Quantum computing uses qubits to perform computations exponentially faster.",
            title="Intro to Quantum Computing",
            url="https://example.com/qc",
            source="web",
            credibility_score=0.8,
        ),
        ResearchDocument(
            id="doc2",
            content="Error correction in quantum systems remains a significant challenge.",
            title="Quantum Error Correction",
            url="https://arxiv.org/abs/1234",
            source="arxiv",
            credibility_score=0.95,
        ),
        ResearchDocument(
            id="doc3",
            content="IBM and Google are leading the quantum computing race with 1000+ qubit systems.",
            title="Quantum Computing Industry",
            url="https://example.com/ibm",
            source="web",
            credibility_score=0.7,
        ),
    ]

@pytest.fixture
def base_state():
    return ResearchState(user_query="What are the latest advances in quantum computing?")


# ── Unit: BM25 Retriever ──────────────────────────────────────────────────────

def test_bm25_retriever(sample_docs):
    from app.rag.bm25_retriever import BM25Retriever
    
    bm25 = BM25Retriever()
    bm25.add_documents(sample_docs)
    
    results = bm25.retrieve("quantum error correction", top_k=3)
    
    assert len(results) > 0
    # Error correction doc should rank high
    assert any("error" in r.content.lower() for r in results)

def test_bm25_empty_index():
    from app.rag.bm25_retriever import BM25Retriever
    
    bm25 = BM25Retriever()
    results = bm25.retrieve("anything")
    assert results == []


# ── Unit: Query Rewriter ──────────────────────────────────────────────────────

def test_query_rewriter_fallback():
    """Without API key, should return original query."""
    from app.rag.query_rewriter import QueryRewriter
    
    qr = QueryRewriter(api_key="", n_queries=3)
    qr._client = None  # Force no-client path
    
    result = qr.rewrite("quantum computing advances")
    assert isinstance(result, list)
    assert len(result) >= 1
    assert "quantum computing advances" in result


# ── Unit: Hybrid Retriever ────────────────────────────────────────────────────

def test_rrf_merge():
    from app.rag.hybrid_retriever import reciprocal_rank_fusion
    
    docs_a = [
        ResearchDocument(id="a", content="alpha", source="web"),
        ResearchDocument(id="b", content="beta", source="web"),
    ]
    docs_b = [
        ResearchDocument(id="b", content="beta", source="web"),
        ResearchDocument(id="c", content="gamma", source="web"),
    ]
    
    merged = reciprocal_rank_fusion([docs_a, docs_b])
    
    # "b" appears in both lists → should rank high
    assert merged[0].id == "b"
    assert len(merged) <= 3


# ── Unit: Planner ─────────────────────────────────────────────────────────────

def test_planner_fallback(base_state):
    from app.agents.planner import PlannerAgent
    
    planner = PlannerAgent(api_key="")
    planner._client = None  # Force fallback
    
    result = planner.run(base_state)
    
    assert result.research_plan is not None
    assert len(result.research_plan.sub_queries) >= 1
    assert result.research_plan.title != ""
    assert "planner" in result.latency_ms


# ── Unit: Critic ──────────────────────────────────────────────────────────────

def test_critic_heuristic(base_state, sample_docs):
    from app.agents.critic import CriticAgent
    
    critic = CriticAgent(api_key="")
    critic._client = None
    
    base_state.ranked_docs = sample_docs
    result = critic.run(base_state)
    
    assert result.critic_feedback is not None
    assert 0 <= result.critic_feedback.confidence_score <= 1
    assert len(result.verified_docs) > 0

def test_critic_needs_more_when_no_docs(base_state):
    from app.agents.critic import CriticAgent
    
    critic = CriticAgent(api_key="")
    critic._client = None
    
    base_state.ranked_docs = []
    result = critic.run(base_state)
    
    assert result.critic_feedback.needs_more_retrieval is True
    assert result.critic_feedback.confidence_score == 0.0


# ── Unit: Writer ──────────────────────────────────────────────────────────────

def test_writer_fallback(base_state, sample_docs):
    from app.agents.writer import WriterAgent
    
    writer = WriterAgent(api_key="")
    writer._client = None
    
    base_state.verified_docs = sample_docs
    base_state.research_plan = ResearchPlan(
        title="Quantum Computing Advances",
        objective="Understand latest quantum computing developments",
        sub_queries=["quantum breakthroughs"],
        key_themes=["qubits", "error correction"],
        expected_sections=["Introduction", "Key Findings", "Conclusion"],
    )
    
    result = writer.run(base_state)
    
    assert result.final_report != ""
    assert "Quantum" in result.final_report
    assert len(result.final_report) > 100


# ── Unit: Memory Agent ────────────────────────────────────────────────────────

def test_memory_save_and_recall(tmp_path, monkeypatch):
    from app.agents.memory import MemoryAgent
    import app.agents.memory as mem_module
    
    monkeypatch.setattr(mem_module, "_MEMORY_FILE", tmp_path / "memory.jsonl")
    
    mem = MemoryAgent()
    mem.save("quantum computing", "Summary about quantum.", ["https://example.com"])
    
    recalled = mem.recall("quantum")
    assert len(recalled) >= 1
    assert "quantum" in recalled[0]["query"].lower()


# ── Unit: Helpers ─────────────────────────────────────────────────────────────

def test_chunk_text():
    from app.utils.helpers import chunk_text
    
    text = " ".join(["word"] * 1000)
    chunks = chunk_text(text, chunk_size=100, overlap=10)
    
    assert len(chunks) > 1
    for c in chunks:
        assert len(c) > 0

def test_deduplicate_docs():
    from app.utils.helpers import deduplicate_docs
    
    docs = [
        {"content": "same content", "source": "web"},
        {"content": "same content", "source": "arxiv"},  # duplicate
        {"content": "different", "source": "web"},
    ]
    unique = deduplicate_docs(docs)
    assert len(unique) == 2


# ── Integration: Schema validation ────────────────────────────────────────────

def test_state_schema_validation():
    state = ResearchState(user_query="test query")
    assert state.iteration_count == 0
    assert state.retrieved_docs == []
    assert state.token_usage == {"prompt": 0, "completion": 0, "total": 0}

def test_research_document_schema():
    doc = ResearchDocument(
        content="Test content",
        source="web",
        credibility_score=0.8,
    )
    assert doc.id == ""  # Default empty
    assert doc.verified is False


# ── Integration: Full pipeline (mock LLM) ────────────────────────────────────

def test_full_pipeline_no_llm():
    """
    Integration test of the full graph with no LLM (all agents use fallback).
    Tests the orchestration logic end-to-end.
    """
    from app.rag.vector_store import FAISSVectorStore
    from app.rag.bm25_retriever import BM25Retriever
    from app.rag.reranker import CrossEncoderReranker
    from app.rag.query_rewriter import QueryRewriter
    from app.rag.hybrid_retriever import HybridRetriever
    from app.agents.planner import PlannerAgent
    from app.agents.retriever import RetrieverAgent
    from app.agents.critic import CriticAgent
    from app.agents.writer import WriterAgent
    from app.agents.memory import MemoryAgent
    from app.graph.research_graph import build_research_graph, run_research

    # No-LLM setup
    vs = FAISSVectorStore(openai_api_key="")
    bm25 = BM25Retriever()
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker._model = None  # Skip model load
    reranker.model_name = "test"
    qr = QueryRewriter(api_key="")
    qr._client = None

    hybrid = HybridRetriever(vs, bm25, reranker, qr)

    planner = PlannerAgent(api_key="")
    planner._client = None

    retriever = RetrieverAgent(hybrid)
    
    critic = CriticAgent(api_key="", max_iterations=1)
    critic._client = None

    writer = WriterAgent(api_key="")
    writer._client = None

    memory = MemoryAgent()

    graph = build_research_graph(planner, retriever, reranker, critic, writer)
    result = run_research("quantum computing advances", graph, memory, max_iterations=1)

    assert result.user_query == "quantum computing advances"
    assert result.research_plan is not None
    assert result.final_report != ""
    assert result.iteration_count >= 1
