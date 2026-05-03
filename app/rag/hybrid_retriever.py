"""
app/rag/hybrid_retriever.py
Hybrid retrieval: merges FAISS (dense) + BM25 (sparse) results using
Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Optional

from app.rag.vector_store import FAISSVectorStore
from app.rag.bm25_retriever import BM25Retriever
from app.rag.query_rewriter import QueryRewriter
from app.rag.reranker import CrossEncoderReranker
from app.schemas.state import ResearchDocument
from app.utils.logger import get_logger
from app.utils.helpers import deduplicate_docs

log = get_logger("HybridRetriever")

_RRF_K = 60  # RRF constant — typically 60


def _rrf_score(rank: int, k: int = _RRF_K) -> float:
    return 1.0 / (k + rank)


def reciprocal_rank_fusion(
    ranked_lists: list[list[ResearchDocument]],
) -> list[ResearchDocument]:
    """
    Merge multiple ranked lists using Reciprocal Rank Fusion.
    Docs appearing in multiple lists get a score boost.
    """
    scores: dict[str, float] = defaultdict(float)
    doc_map: dict[str, ResearchDocument] = {}

    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            key = doc.id or (doc.url or doc.content[:64])
            scores[key] += _rrf_score(rank)
            if key not in doc_map:
                doc_map[key] = doc

    sorted_keys = sorted(scores, key=lambda k: scores[k], reverse=True)
    return [
        doc_map[k].model_copy(update={"score": scores[k]})
        for k in sorted_keys
    ]


class HybridRetriever:
    """
    Orchestrates dense + sparse retrieval with query rewriting.
    Provides a single `retrieve(query)` interface to the rest of the system.
    """

    def __init__(
        self,
        vector_store: FAISSVectorStore,
        bm25: BM25Retriever,
        reranker: Optional[CrossEncoderReranker] = None,
        query_rewriter: Optional[QueryRewriter] = None,
        top_k_vector: int = 10,
        top_k_bm25: int = 10,
        top_k_rerank: int = 5,
        max_rerank_candidates: int = 20,
    ) -> None:
        self.vector_store = vector_store
        self.bm25 = bm25
        self.reranker = reranker
        self.query_rewriter = query_rewriter
        self.top_k_vector = top_k_vector
        self.top_k_bm25 = top_k_bm25
        self.top_k_rerank = top_k_rerank
        self.max_rerank_candidates = max_rerank_candidates
        self.last_latency_ms: dict[str, float] = {}

    async def retrieve(
        self,
        query: str,
        external_docs: Optional[list[ResearchDocument]] = None,
        sub_queries: Optional[list[str]] = None,
    ) -> list[ResearchDocument]:
        """
        Full hybrid retrieval pipeline:
        1. Rewrite query into sub-queries
        2. Parallel FAISS + BM25 search for each sub-query
        3. Merge with RRF
        4. Optional cross-encoder reranking
        5. Merge external (web/arxiv) docs
        """
        # Step 1: Query rewriting
        t0 = asyncio.get_running_loop().time()

        if sub_queries:
            sqs = sub_queries
        else:
            sqs = (
                self.query_rewriter.rewrite(query)
                if self.query_rewriter
                else [query]
            )
        if not sqs:
            sqs = [query]
        log.info(f"Sub-queries: {sqs}")
        t_rewrite = (asyncio.get_running_loop().time() - t0) * 1000

        # Step 2: Parallel retrieval per sub-query
        ranked_lists: list[list[ResearchDocument]] = []
        tasks = []
        for sq in sqs:
            tasks.append(self._retrieve_one(sq))

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for r in results:
            if isinstance(r, Exception):
                log.error(f"Sub-query retrieval failed: {r}")
            elif r:
                ranked_lists.append(r)

        # Step 3: RRF merge
        merged = reciprocal_rank_fusion(ranked_lists)

        # Step 4: Include external docs (from web/arxiv) in fusion
        if external_docs:
            merged = reciprocal_rank_fusion([merged, external_docs])

        # Dedup
        merged = deduplicate_docs([d.model_dump() for d in merged])  # type: ignore
        # Re-hydrate
        merged_docs = [
            ResearchDocument(**d) if isinstance(d, dict) else d
            for d in merged
        ]

        # Limit candidates before reranking for speed.
        if self.max_rerank_candidates and len(merged_docs) > self.max_rerank_candidates:
            merged_docs = merged_docs[: self.max_rerank_candidates]

        # Step 5: Rerank
        t_rerank_start = asyncio.get_running_loop().time()
        if self.reranker and merged_docs:
            merged_docs = self.reranker.rerank(query, merged_docs, top_k=self.top_k_rerank)
        else:
            merged_docs = merged_docs[: self.top_k_rerank]
        t_rerank = (asyncio.get_running_loop().time() - t_rerank_start) * 1000

        total_ms = (asyncio.get_running_loop().time() - t0) * 1000
        self.last_latency_ms = {
            "hybrid_total": total_ms,
            "hybrid_rewrite": t_rewrite,
            "hybrid_rerank": t_rerank,
        }

        log.info(f"Hybrid retrieval: {len(merged_docs)} final docs")
        return merged_docs

    async def _retrieve_one(self, query: str) -> list[ResearchDocument]:
        """Run FAISS + BM25 for a single query and RRF-merge them."""
        vector_results = await asyncio.to_thread(
            self.vector_store.search, query, self.top_k_vector
        )
        bm25_results = await asyncio.to_thread(
            self.bm25.retrieve, query, self.top_k_bm25
        )
        return reciprocal_rank_fusion([vector_results, bm25_results])
