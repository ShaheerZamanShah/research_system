"""
app/agents/writer.py
Writer Agent — synthesizes verified documents into a structured research report
with inline citations and a bibliography.
"""

from __future__ import annotations

import time
from openai import OpenAI

from app.schemas.state import ResearchState, ResearchDocument
from app.utils.logger import get_logger
from app.utils.helpers import count_tokens, truncate_to_tokens

log = get_logger("WriterAgent")

_SYSTEM = """You are an expert research writer who produces clear, well-structured, citation-grounded reports.

INSTRUCTIONS:
- Write a comprehensive research report based ONLY on the provided documents
- Use inline citations like [1], [2] etc. corresponding to the numbered sources
- Structure the report exactly as:
  # {title}
  
  ## Executive Summary
  (2-3 sentences)
  
  ## Key Findings
  (bullet list of 4-6 main insights with citations)
  
  ## {section_1}
  ...detailed paragraphs with inline citations...
  
  ## {section_N}
  ...
  
  ## Conclusion
  ...
  
  ## References
  [1] Title — URL/Source
  [2] ...
  
- Every major claim MUST have a citation
- Be specific, analytical, and professional
- Avoid hallucination — only state what the sources support"""

_USER_TEMPLATE = """Research topic: {query}

Report title: {title}
Expected sections: {sections}

Source documents:
{sources_text}

Write the full research report now."""


class WriterAgent:
    """
    Generates a complete structured research report with citations
    from verified documents. Handles context length via smart truncation.
    """

    def __init__(
        self,
        llm_model: str = "gpt-4o-mini",
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        max_tokens: int = 4096,
        timeout_seconds: int = 25,
    ) -> None:
        self.model = llm_model
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        try:
            self._client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout_seconds,
            )
        except Exception as e:
            log.error(f"WriterAgent init failed: {e}")
            self._client = None

    def run(self, state: ResearchState) -> ResearchState:
        docs = state.verified_docs or state.ranked_docs or state.retrieved_docs
        log.info(f"Writer generating report from {len(docs)} docs")
        t0 = time.perf_counter()

        plan = state.research_plan
        title = plan.title if plan else f"Research: {state.user_query[:60]}"
        sections = plan.expected_sections if plan else [
            "Background", "Key Findings", "Analysis", "Conclusion"
        ]

        report = self._write_report(state.user_query, title, sections, docs)

        elapsed = (time.perf_counter() - t0) * 1000
        state.report_draft = report
        state.final_report = report  # Updated if reflection loops refine it
        state.latency_ms["writer"] = elapsed
        state.agent_logs.append({
            "agent": "writer",
            "report_length": len(report),
            "doc_count": len(docs),
            "elapsed_ms": elapsed,
        })

        # Track tokens
        tokens = count_tokens(report)
        state.token_usage["completion"] = state.token_usage.get("completion", 0) + tokens

        log.info(f"Writer: report generated ({len(report)} chars, ~{tokens} tokens) | {elapsed:.0f}ms")
        return state

    def _write_report(
        self,
        query: str,
        title: str,
        sections: list[str],
        docs: list[ResearchDocument],
    ) -> str:
        """Call LLM to generate the report."""
        if self._client is None:
            return self._fallback_report(query, title, docs)

        # Build numbered source list (context-window aware)
        sources_text, _ = self._build_sources_text(docs)

        user_msg = _USER_TEMPLATE.format(
            query=query,
            title=title,
            sections=", ".join(sections),
            sources_text=sources_text,
        )

        system_msg = _SYSTEM.format(
            title=title,
            section_1=sections[0] if sections else "Analysis",
            section_N=sections[-1] if sections else "Conclusion",
        )

        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.4,
                max_tokens=self.max_tokens,
                timeout=self.timeout_seconds,
            )
            report = response.choices[0].message.content or ""

            usage = response.usage
            if usage:
                log.debug(
                    f"Writer tokens — prompt: {usage.prompt_tokens}, "
                    f"completion: {usage.completion_tokens}"
                )
            return report

        except Exception as e:
            log.error(f"Writer LLM call failed: {e}")
            return self._fallback_report(query, title, docs)

    def _build_sources_text(
        self, docs: list[ResearchDocument], max_chars_per_doc: int = 600
    ) -> tuple[str, list[ResearchDocument]]:
        """
        Build a numbered source list that fits within token budget.
        Returns (text, selected_docs).
        """
        lines: list[str] = []
        used: list[ResearchDocument] = []
        total_tokens = 0
        budget = 6000  # Leave room for system prompt + response

        for i, doc in enumerate(docs, start=1):
            content = doc.content[:max_chars_per_doc]
            entry = (
                f"[{i}] {doc.title or 'Untitled'}\n"
                f"Source: {doc.source} | URL: {doc.url}\n"
                f"{content}\n"
            )
            toks = count_tokens(entry)
            if total_tokens + toks > budget:
                log.debug(f"Truncating source list at doc {i}/{len(docs)} (token budget)")
                break
            lines.append(entry)
            used.append(doc)
            total_tokens += toks

        return "\n".join(lines), used

    @staticmethod
    def _fallback_report(
        query: str, title: str, docs: list[ResearchDocument]
    ) -> str:
        """Minimal fallback report when LLM is unavailable."""
        refs = "\n".join(
            f"[{i}] {d.title or 'Untitled'} — {d.url or d.source}"
            for i, d in enumerate(docs[:10], 1)
        )
        snippets = "\n\n".join(
            f"**Source [{i}]** ({d.source})\n{d.content[:300]}"
            for i, d in enumerate(docs[:5], 1)
        )
        return (
            f"# {title}\n\n"
            f"## Executive Summary\n"
            f"Research on: {query}\n\n"
            f"## Key Findings\n{snippets}\n\n"
            f"## References\n{refs}"
        )
