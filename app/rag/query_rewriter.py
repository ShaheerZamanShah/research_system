"""
app/rag/query_rewriter.py
LLM-powered query rewriter that expands a single query into multiple sub-queries
to improve recall across diverse retrieval backends.
"""

from __future__ import annotations

import json
from openai import OpenAI

from app.utils.logger import get_logger

log = get_logger("QueryRewriter")

_SYSTEM = """You are an expert research assistant.
Your task: given a user research query, generate {n} distinct sub-queries
that together fully cover the research topic.
Sub-queries should be specific, varied, and suitable for web/academic search.

Respond ONLY with a JSON object: {{"sub_queries": ["query1", "query2", ...]}}
No preamble, no markdown fences."""


class QueryRewriter:
    """
    Rewrites a complex user query into multiple targeted sub-queries.
    Improves retrieval recall for multi-hop reasoning.
    """

    def __init__(
        self,
        llm_model: str = "gpt-4o-mini",
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        n_queries: int = 3,
        timeout_seconds: int = 25,
    ) -> None:
        self.model = llm_model
        self.n_queries = n_queries
        self.timeout_seconds = timeout_seconds
        try:
            self._client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout_seconds,
            )
        except Exception as e:
            log.warning(f"QueryRewriter: OpenAI init failed: {e}")
            self._client = None

    def rewrite(self, query: str) -> list[str]:
        """Return a list of sub-queries for the given query."""
        if self._client is None:
            return [query]

        system_msg = _SYSTEM.format(n=self.n_queries)
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": f"Research query: {query}"},
                ],
                temperature=0.3,
                max_tokens=512,
                timeout=self.timeout_seconds,
            )
            raw = response.choices[0].message.content or "{}"
            data = json.loads(raw)
            sub_queries: list[str] = data.get("sub_queries", [query])
            log.info(f"Expanded '{query[:60]}' → {len(sub_queries)} sub-queries")
            return sub_queries or [query]
        except Exception as e:
            log.error(f"Query rewriting failed: {e} — falling back to original")
            return [query]
