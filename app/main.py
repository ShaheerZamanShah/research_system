"""
app/main.py
FastAPI application entry point.
Initializes all agents, RAG components, and the LangGraph pipeline on startup.
"""

from __future__ import annotations

import os
from functools import lru_cache
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config.settings import get_settings
from app.utils.logger import get_logger

log = get_logger("Main")


# ─── Pipeline factory ─────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_research_pipeline():
    """
    Build and return (compiled_graph, memory_agent).
    Called once on startup and cached.
    """
    settings = get_settings()

    # ── RAG components ────────────────────────────────────────────────────────
    from app.rag.vector_store import FAISSVectorStore
    from app.rag.bm25_retriever import BM25Retriever
    from app.rag.reranker import CrossEncoderReranker
    from app.rag.query_rewriter import QueryRewriter
    from app.rag.hybrid_retriever import HybridRetriever

    vector_store = FAISSVectorStore(
        embedding_model=settings.embedding_model,
        index_path=settings.faiss_index_path,
        openai_api_key=settings.openai_api_key,
        openai_base_url=settings.openai_base_url,
    )
    vector_store.load()  # Load any persisted index

    bm25 = BM25Retriever()
    reranker = CrossEncoderReranker(model_name=settings.reranker_model)
    query_rewriter = QueryRewriter(
        llm_model=settings.llm_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        timeout_seconds=settings.llm_timeout_seconds,
    )

    hybrid = HybridRetriever(
        vector_store=vector_store,
        bm25=bm25,
        reranker=reranker,
        query_rewriter=query_rewriter,
        top_k_vector=settings.top_k_vector,
        top_k_bm25=settings.top_k_bm25,
        top_k_rerank=settings.top_k_rerank,
        max_rerank_candidates=settings.max_rerank_candidates,
    )

    # ── Agents ───────────────────────────────────────────────────────────────
    from app.agents.planner import PlannerAgent
    from app.agents.retriever import RetrieverAgent
    from app.agents.critic import CriticAgent
    from app.agents.writer import WriterAgent
    from app.agents.memory import MemoryAgent

    llm_kwargs = dict(
        llm_model=settings.llm_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        timeout_seconds=settings.llm_timeout_seconds,
    )

    planner = PlannerAgent(**llm_kwargs)
    retriever = RetrieverAgent(
        hybrid_retriever=hybrid,
        serp_api_key=settings.serp_api_key,
        max_web_results=settings.max_web_results,
        max_arxiv_results=settings.max_arxiv_results,
        max_sub_queries=settings.max_sub_queries,
        search_timeout_seconds=settings.search_timeout_seconds,
        index_external_docs=settings.index_external_docs,
    )
    critic = CriticAgent(
        **llm_kwargs,
        confidence_threshold=settings.confidence_threshold,
        min_docs=settings.min_docs_required,
        max_iterations=settings.max_iterations,
    )
    writer = WriterAgent(**llm_kwargs, max_tokens=settings.llm_max_tokens)
    memory = MemoryAgent(vector_store=vector_store)

    # ── Graph ─────────────────────────────────────────────────────────────────
    from app.graph.research_graph import build_research_graph

    compiled = build_research_graph(
        planner=planner,
        retriever=retriever,
        reranker=reranker,
        critic=critic,
        writer=writer,
    )

    log.info("Research pipeline initialized ✓")
    return compiled, memory


# ─── App lifecycle ────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Starting Research System API …")
    try:
        get_research_pipeline()
        log.info("Pipeline warm-up complete")
    except Exception as e:
        log.error(f"Pipeline init failed: {e}")
    yield
    log.info("Shutting down …")


# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Autonomous Research System",
    description="Multi-agent AI research pipeline with hybrid RAG",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

from app.api.routes import router
app.include_router(router, prefix="/api/v1")


if __name__ == "__main__":
    import uvicorn
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
        log_level="info",
    )
