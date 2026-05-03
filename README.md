# Autonomous Research and Report Generation System

This repository contains a production-grade, multi-agent research system that plans, retrieves, validates, and writes citation-grounded reports. It is built on a LangGraph workflow, uses a hybrid retrieval stack (dense + sparse), and exposes both a FastAPI API and a Streamlit UI.

This README is deliberately detailed. It explains what the system does, how each agent works, how data flows through the pipeline, how performance is managed, and which settings control behavior.

---

1. High-Level Goal

The system accepts a natural-language research query and produces a structured report with:

1. A research plan (title, objectives, sub-queries, themes, sections)
2. Source-grounded evidence collected from the web, arXiv, and a local vector store
3. A final report with inline citations and a references section

The goal is high accuracy, high transparency, and predictable performance.

---

2. Architecture Overview

The core execution is a LangGraph state machine with five agent nodes:

User Query
-> Planner -> Retriever -> Reranker -> Critic -> Writer -> Final Report
^----------------------------------|
(reflection loop)

The reflection loop is controlled by the Critic. If the Critic decides that the retrieved evidence is insufficient, the workflow loops back to the Retriever and performs another retrieval pass.

---

3. Workflow, Step by Step

This section describes the exact runtime flow for a research query.

3.1 Intent Routing

File: app/utils/intent.py

Purpose:

- Distinguish between casual conversation and research requests.
- Avoid wasting time on full retrieval for simple greetings.

How it works:

- A lightweight heuristic checks the query for obvious research triggers ("explain", "in detail", "analysis", etc.).
- If the heuristic signals research, the full pipeline runs immediately.
- Otherwise, a short LLM call asks whether the query requires research.
- If the API key is missing, the system defaults to the research pipeline.

Why this matters:

- It prevents long responses for messages like "hi".
- It prevents accidental skipping for genuine research queries.

  3.2 Planner Agent

File: app/agents/planner.py

Inputs:

- user_query

Outputs:

- ResearchPlan (title, objective, sub_queries, key_themes, expected_sections)

Method:

- Calls the LLM with a strict JSON schema.
- Produces 3-5 sub-queries to support multi-angle retrieval.
- Falls back to a heuristic plan if the LLM is unavailable.

Why it matters:

- The plan guides retrieval and report structure.
- Sub-queries improve recall and coverage.

  3.3 Retriever Agent

File: app/agents/retriever.py

Inputs:

- ResearchPlan sub_queries (or user_query if no plan)

Outputs:

- retrieved_docs (deduplicated)
- ranked_docs (hybrid-ranked)

Method:

- Runs web search and arXiv search in parallel for each sub-query.
- Applies timeouts to prevent slow third-party calls from stalling the pipeline.
- Optionally enriches top results by fetching full page text.
- Feeds external results into the hybrid retriever.
- Deduplicates results by content hash.

Performance controls:

- max_sub_queries caps the total number of sub-queries.
- search_timeout_seconds limits external call duration.
- index_external_docs controls whether external results are embedded and indexed (disabled by default for speed).

  3.4 Hybrid Retriever

File: app/rag/hybrid_retriever.py

Purpose:

- Merge dense (FAISS) and sparse (BM25) retrieval.
- Improve ranking via reciprocal rank fusion and optional cross-encoder reranking.

Steps:

1. Query rewrite (if sub-queries are not already provided)
2. Parallel FAISS search and BM25 search for each sub-query
3. Reciprocal Rank Fusion (RRF)
4. Merge in external documents (web/arXiv) via RRF
5. Limit candidates before reranking for performance
6. Cross-encoder rerank (top_k_rerank)

Performance controls:

- max_rerank_candidates caps how many docs go to the cross-encoder.
- top_k_vector, top_k_bm25, top_k_rerank control recall and latency.

  3.5 Reranker Node

File: app/graph/research_graph.py

The LangGraph workflow includes a reranker node. It is now smart enough to skip its work if the Retriever already produced ranked_docs. This prevents redundant reranking.

3.6 Critic Agent

File: app/agents/critic.py

Purpose:

- Validate document quality and decide whether to loop for more retrieval.

Method:

- LLM-based evaluation of consistency, credibility, coverage, hallucination risk.
- Approves specific doc IDs when possible.
- Applies a minimum-doc threshold for safety.
- Enforces a max iteration cap to prevent infinite loops.

  3.7 Writer Agent

File: app/agents/writer.py

Purpose:

- Generate the final report using only verified documents.

Method:

- Assembles a structured prompt with citations.
- Builds a numbered source list, respecting a token budget.
- Produces an Executive Summary, Key Findings, detailed sections, and References.
- Falls back to a basic report if the LLM is unavailable.

  3.8 Memory Agent

File: app/agents/memory.py

Purpose:

- Persist past research and re-inject relevant summaries as context.

Method:

- Stores a JSONL record for each completed run.
- Optionally adds those summaries into the vector store for semantic recall.
- When a new query arrives, injects relevant past summaries as seed documents.

---

4. Tools and External Data Sources

4.1 Web Search
File: app/tools/web_search.py

- Uses SerpAPI if an API key is configured; otherwise uses DuckDuckGo.
- Results are converted into ResearchDocument objects.
- A TTL cache reduces repeated query latency.

  4.2 arXiv Search
  File: app/tools/arxiv_search.py

- Calls the arXiv API directly and parses Atom XML.
- Returns paper titles and abstracts as ResearchDocument objects.
- A TTL cache reduces repeated query latency.

  4.3 Browser Enrichment
  File: app/tools/browser_tool.py

- Optionally fetches full HTML pages and extracts text.
- Truncates content to a token budget.

---

5. Performance and Reliability Techniques

This repository now includes several performance-oriented techniques:

1. Intent heuristics
   - Bypass unnecessary LLM calls for obvious research queries.

2. Timeouts
   - LLM calls: configurable timeout via llm_timeout_seconds.
   - Web and arXiv calls: bounded by search_timeout_seconds.

3. Sub-query caps
   - max_sub_queries prevents overly large retrieval fan-out.

4. Rerank candidate caps
   - max_rerank_candidates keeps cross-encoder latency predictable.

5. Caching
   - Web and arXiv TTL caches reduce repeated query latency.

6. Reranker skip
   - If ranked_docs already exist from HybridRetriever, the graph reranker node skips work.

7. Optional indexing
   - index_external_docs disables embedding external docs per request for faster runs.

---

6. Observability and Profiling

The system records per-agent timing and key metrics:

- state.latency_ms includes:
  - planner, retriever, retriever_external, retriever_hybrid, retriever_dedup
  - hybrid_total, hybrid_rewrite, hybrid_rerank
  - critic, writer, total

- state.agent_logs includes rich per-agent details:
  - planner: plan title, sub-queries, elapsed_ms
  - retriever: doc counts and time breakdown
  - critic: confidence and elapsed_ms
  - writer: output length and elapsed_ms

Logs are written to:

- logs/research_system_YYYY-MM-DD.log

The Streamlit UI exposes this data under the Agent Logs tab.

---

7. API Surface

POST /api/v1/research

Request schema:
{
"query": "Explain carbon dating in detail",
"max_iterations": 3,
"force_research": false
}

force_research allows you to bypass intent detection.

Response schema:
{
"report": "...",
"sources": [{"title": "...", "url": "...", "source": "...", "credibility_score": 0.9}],
"plan_summary": "...",
"iteration_count": 1,
"token_usage": {"prompt": 1000, "completion": 700, "total": 1700},
"latency_ms": {"planner": 300, "retriever": 1800, "writer": 1200, "total": 3600}
}

GET /api/v1/health

---

8. Streamlit UI Behavior

File: frontend/streamlit_app.py

Key features:

- Force research pipeline checkbox for deterministic research execution
- Agent step visualization during execution
- Report tab (final report)
- Plan tab (planner output)
- Sources tab (verified docs with scores)
- Logs tab (latency and agent logs)

---

9. Configuration Reference

All settings are in app/config/settings.py and are overrideable via .env.

Core LLM:

- OPENAI_API_KEY
- OPENAI_BASE_URL
- LLM_MODEL (default gpt-4o-mini)
- LLM_TEMPERATURE
- LLM_MAX_TOKENS
- LLM_TIMEOUT_SECONDS

RAG and Retrieval:

- EMBEDDING_MODEL
- FAISS_INDEX_PATH
- TOP_K_VECTOR
- TOP_K_BM25
- TOP_K_RERANK
- MAX_RERANK_CANDIDATES
- MAX_SUB_QUERIES
- SEARCH_TIMEOUT_SECONDS
- CHUNK_SIZE
- CHUNK_OVERLAP

Agent Loop:

- MAX_ITERATIONS
- MIN_DOCS_REQUIRED
- CONFIDENCE_THRESHOLD

Tools:

- SERP_API_KEY
- MAX_WEB_RESULTS
- MAX_ARXIV_RESULTS
- INDEX_EXTERNAL_DOCS

---

10. Running the System

Install dependencies:

python -m venv .venv
source .venv/bin/activate # Windows: .venv\Scripts\activate
pip install -r requirements.txt

Run API server:

python -m app.main
http://localhost:8000
http://localhost:8000/docs

Run Streamlit UI:

streamlit run frontend/streamlit_app.py
http://localhost:8501

Run tests:

pytest tests/ -v

---

11. Troubleshooting

Problem: The app replies with a short direct answer and no plan/sources.
Solution: Enable "Force research pipeline" in the UI or pass force_research=true in the API request.

Problem: Responses are slow.
Possible fixes:

- Reduce MAX_SUB_QUERIES
- Reduce MAX_RERANK_CANDIDATES
- Reduce TOP_K_VECTOR / TOP_K_BM25
- Disable INDEX_EXTERNAL_DOCS
- Lower LLM_MAX_TOKENS

Problem: Retrieval returns no sources.
Possible fixes:

- Ensure SERP_API_KEY is set or DuckDuckGo access is available
- Increase MAX_WEB_RESULTS
- Increase MAX_ARXIV_RESULTS

---

12. Project Structure

research_system/
app/
main.py
api/routes.py
agents/
planner.py
retriever.py
critic.py
writer.py
memory.py
graph/research_graph.py
rag/
hybrid_retriever.py
vector_store.py
bm25_retriever.py
reranker.py
query_rewriter.py
tools/
web_search.py
arxiv_search.py
browser_tool.py
schemas/
state.py
outputs.py
config/settings.py
utils/
intent.py
helpers.py
logger.py
frontend/streamlit_app.py
tests/test_pipeline.py
requirements.txt
.env.example
README.md

# Specific test

pytest tests/test_pipeline.py::test_full_pipeline_no_llm -v

# With coverage

pytest tests/ --cov=app --cov-report=html

```

All tests run **without an API key** using heuristic fallbacks — no cost incurred.

---

## 🔮 Extension Ideas

- **Redis caching**: Enable `USE_REDIS_CACHE=true` to cache identical queries
- **Custom knowledge base**: Pre-index PDFs/docs with `vector_store.add_documents()`
- **Multi-modal**: Add image search for visual research
- **Streaming**: Stream report tokens via SSE for real-time UI updates
- **Self-hosted LLM**: Point `OPENAI_BASE_URL` at Ollama/vLLM endpoint
```
