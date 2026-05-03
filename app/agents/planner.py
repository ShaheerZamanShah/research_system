"""
app/agents/planner.py
Planner Agent — decomposes the user query into a structured research plan
using chain-of-thought prompting with structured Pydantic output.
"""

from __future__ import annotations

import json
import time
from openai import OpenAI

from app.schemas.state import ResearchState, ResearchPlan
from app.utils.logger import get_logger

log = get_logger("PlannerAgent")

_SYSTEM = """You are a world-class research strategist. 
Given a user's research query, produce a detailed research plan.

Your plan must include:
1. A concise title for the research
2. A clear objective statement
3. 3–5 specific sub-queries to retrieve information (diverse angles)
4. 3–5 key themes / concepts to explore
5. 4–6 expected report sections

Respond ONLY with a JSON object matching exactly this schema:
{
  "title": "string",
  "objective": "string",
  "sub_queries": ["string", ...],
  "key_themes": ["string", ...],
  "expected_sections": ["string", ...]
}
No markdown, no preamble."""


class PlannerAgent:
    """
    Generates a structured research plan from the user's query.
    Uses chain-of-thought style system prompt to encourage thorough planning.
    """

    def __init__(
        self,
        llm_model: str = "gpt-4o-mini",
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: int = 25,
    ) -> None:
        self.model = llm_model
        self.timeout_seconds = timeout_seconds
        try:
            self._client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout_seconds,
            )
        except Exception as e:
            log.error(f"PlannerAgent init failed: {e}")
            self._client = None

    def run(self, state: ResearchState) -> ResearchState:
        """LangGraph node: receives state, returns updated state."""
        log.info(f"Planning research for: '{state.user_query[:80]}'")
        t0 = time.perf_counter()

        plan = self._generate_plan(state.user_query)
        elapsed = (time.perf_counter() - t0) * 1000

        state.research_plan = plan
        state.latency_ms["planner"] = elapsed
        state.agent_logs.append({
            "agent": "planner",
            "status": "completed",
            "plan_title": plan.title,
            "sub_queries": plan.sub_queries,
            "elapsed_ms": elapsed,
        })

        log.info(
            f"Plan created: '{plan.title}' | "
            f"{len(plan.sub_queries)} sub-queries | {elapsed:.0f}ms"
        )
        return state

    def _generate_plan(self, query: str) -> ResearchPlan:
        """Call LLM and parse structured plan."""
        if self._client is None:
            return self._fallback_plan(query)

        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user", "content": f"Research query: {query}"},
                ],
                temperature=0.3,
                max_tokens=1024,
                timeout=self.timeout_seconds,
            )
            raw = response.choices[0].message.content or "{}"

            # Track token usage
            usage = response.usage
            if usage:
                log.debug(
                    f"Planner tokens — prompt: {usage.prompt_tokens}, "
                    f"completion: {usage.completion_tokens}"
                )

            data = json.loads(raw)
            return ResearchPlan(**data)

        except json.JSONDecodeError as e:
            log.error(f"Plan JSON parse error: {e}")
            return self._fallback_plan(query)
        except Exception as e:
            log.error(f"Planner LLM call failed: {e}")
            return self._fallback_plan(query)

    @staticmethod
    def _fallback_plan(query: str) -> ResearchPlan:
        """Minimal fallback plan if LLM is unavailable."""
        return ResearchPlan(
            title=f"Research: {query[:60]}",
            objective=query,
            sub_queries=[query, f"overview of {query}", f"latest developments in {query}"],
            key_themes=["overview", "applications", "challenges"],
            expected_sections=[
                "Introduction",
                "Background",
                "Key Findings",
                "Analysis",
                "Conclusion",
            ],
        )
