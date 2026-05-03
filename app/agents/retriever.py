"""
app/agents/retriever.py
Retriever Agent — orchestrates web search, arXiv, and hybrid RAG retrieval
for all sub-queries in the research plan.
"""

from __future__ import annotations

import asyncio
import time
import uuid

from app.schemas.state import ResearchState, ResearchDocument
from app.rag.hybrid_retriever import HybridRetriever
from app.tools.web_search import web_search
from app.tools.arxiv_search import arxiv_search
from app.tools.browser_tool import fetch_page_text
from app.utils.logger import get_logger
from app.utils.helpers import deduplicate_docs

log = get_logger("RetrieverAgent")


class RetrieverAgent:
    """
    Retrieves information from:
    - Web search (DuckDuckGo / SerpAPI)
    - arXiv (academic papers)
    - Hybrid RAG (FAISS + BM25 on local knowledge base)

    Results are deduplicated and returned as a unified list.
    """

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        serp_api_key: str = "",
        max_web_results: int = 5,
        max_arxiv_results: int = 3,
        max_sub_queries: int = 3,
        search_timeout_seconds: int = 12,
        index_external_docs: bool = False,
        enrich_with_browser: bool = False,  # Set True to fetch full page content
    ) -> None:
        self.hybrid_retriever = hybrid_retriever
        self.serp_api_key = serp_api_key
        self.max_web = max_web_results
        self.max_arxiv = max_arxiv_results
        self.max_sub_queries = max_sub_queries
        self.search_timeout_seconds = search_timeout_seconds
        self.index_external_docs = index_external_docs
        self.enrich_with_browser = enrich_with_browser

    def run(self, state: ResearchState) -> ResearchState:
        """LangGraph node: synchronous wrapper around async retrieval."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No running loop, safe to use run_until_complete
            return asyncio.run(self._run_async(state))
        else:
            # Loop is already running, use nest_asyncio or run in thread
            try:
                import nest_asyncio
                nest_asyncio.apply()
                return loop.run_until_complete(self._run_async(state))
            except ImportError:
                # Fallback: run in thread pool
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, self._run_async(state))
                    return future.result()

    async def _run_async(self, state: ResearchState) -> ResearchState:
        log.info(f"Retrieval iteration {state.iteration_count + 1}")
        t0 = time.perf_counter()

        plan = state.research_plan
        queries = plan.sub_queries if plan else [state.user_query]
        primary_query = state.user_query

        # Ensure primary query is included and cap total sub-queries.
        queries = [primary_query] + [q for q in queries if q != primary_query]
        if self.max_sub_queries:
            queries = queries[: self.max_sub_queries]

        # --- Parallel external search for all sub-queries ---
        async def _bounded(coro, label: str):
            try:
                return await asyncio.wait_for(coro, timeout=self.search_timeout_seconds)
            except asyncio.TimeoutError:
                log.warning(f"{label} timed out after {self.search_timeout_seconds}s")
                return []

        web_tasks = [
            _bounded(web_search(q, self.max_web, self.serp_api_key), "web_search")
            for q in queries
        ]
        arxiv_tasks = [
            _bounded(arxiv_search(q, self.max_arxiv), "arxiv_search")
            for q in queries
        ]

        t_external = time.perf_counter()
        all_results = await asyncio.gather(
            *web_tasks, *arxiv_tasks, return_exceptions=True
        )
        external_ms = (time.perf_counter() - t_external) * 1000

        external_docs: list[ResearchDocument] = []
        for result in all_results:
            if isinstance(result, Exception):
                log.error(f"External search error: {result}")
            elif result:
                external_docs.extend(result)

        # Assign IDs to any docs missing them
        for doc in external_docs:
            if not doc.id:
                doc.id = str(uuid.uuid4())

        # Optionally enrich top web results with full page text
        if self.enrich_with_browser:
            external_docs = await self._enrich_docs(external_docs[:5])

        # Add external docs to local RAG indices for future retrieval
        if external_docs and self.index_external_docs:
            self.hybrid_retriever.vector_store.add_documents(external_docs)
            self.hybrid_retriever.bm25.add_documents(external_docs)

        # --- Hybrid RAG retrieval ---
        t_hybrid = time.perf_counter()
        hybrid_docs = await self.hybrid_retriever.retrieve(
            primary_query,
            external_docs=external_docs,
            sub_queries=queries,
        )
        hybrid_ms = (time.perf_counter() - t_hybrid) * 1000

        # --- Merge and deduplicate ---
        t_dedup = time.perf_counter()
        all_docs = external_docs + hybrid_docs
        unique_dicts = deduplicate_docs([d.model_dump() for d in all_docs])
        unique_docs = [ResearchDocument(**d) for d in unique_dicts]
        dedup_ms = (time.perf_counter() - t_dedup) * 1000

        elapsed = (time.perf_counter() - t0) * 1000
        state.retrieved_docs = unique_docs
        state.ranked_docs = hybrid_docs  # Already ranked by hybrid retriever
        state.iteration_count += 1
        state.latency_ms["retriever"] = elapsed
        state.latency_ms["retriever_external"] = external_ms
        state.latency_ms["retriever_hybrid"] = hybrid_ms
        state.latency_ms["retriever_dedup"] = dedup_ms
        if hasattr(self.hybrid_retriever, "last_latency_ms"):
            state.latency_ms.update(self.hybrid_retriever.last_latency_ms)
        state.agent_logs.append({
            "agent": "retriever",
            "iteration": state.iteration_count,
            "total_docs": len(unique_docs),
            "web_docs": len([d for d in external_docs if "web" in d.retrieval_method]),
            "arxiv_docs": len([d for d in external_docs if d.retrieval_method == "arxiv"]),
            "hybrid_docs": len(hybrid_docs),
            "external_ms": external_ms,
            "hybrid_ms": hybrid_ms,
            "dedup_ms": dedup_ms,
        })

        log.info(
            f"Retriever: {len(unique_docs)} unique docs "
            f"(web={len(external_docs)}, rag={len(hybrid_docs)}) | {elapsed:.0f}ms"
        )
        return state

    async def _enrich_docs(
        self, docs: list[ResearchDocument]
    ) -> list[ResearchDocument]:
        """Fetch full page content for top docs to replace short snippets."""
        tasks = [fetch_page_text(doc.url) for doc in docs]
        pages = await asyncio.gather(*tasks, return_exceptions=True)
        enriched = []
        for doc, page in zip(docs, pages):
            if isinstance(page, str) and len(page) > 200:
                doc = doc.model_copy(update={"content": page})
            enriched.append(doc)
        return enriched
