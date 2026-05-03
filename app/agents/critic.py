"""
app/agents/critic.py
Critic Agent — validates retrieved documents for factual consistency,
source credibility, and hallucination risk. Decides whether to continue
to writing or loop back for more retrieval.
"""

from __future__ import annotations

import json
import time
from openai import OpenAI

from app.schemas.state import ResearchState, CriticFeedback, ResearchDocument
from app.utils.logger import get_logger

log = get_logger("CriticAgent")

_SYSTEM = """You are a rigorous research quality analyst.
Evaluate the provided documents for use in a research report about the given topic.

Assess:
1. Factual consistency — do documents contradict each other?
2. Source credibility — are sources reliable? (arxiv > news > unknown)
3. Coverage — are the key themes adequately covered?
4. Hallucination risk — any unsupported claims?

Respond ONLY with a JSON object:
{
  "confidence_score": <float 0-1>,
  "issues": ["issue1", ...],
  "approved_doc_ids": ["id1", "id2", ...],
  "needs_more_retrieval": <bool>,
  "hallucination_risk": "<low|medium|high>"
}"""

_USER_TEMPLATE = """Research topic: {query}

Documents to evaluate ({n} total):
{docs_text}

Key themes to cover: {themes}"""


class CriticAgent:
    """
    Evaluates document quality and decides:
    - Which docs to approve
    - Whether confidence is sufficient to write the report
    - Whether another retrieval iteration is needed
    """

    def __init__(
        self,
        llm_model: str = "gpt-4o-mini",
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        confidence_threshold: float = 0.6,
        min_docs: int = 3,
        max_iterations: int = 3,
        timeout_seconds: int = 25,
    ) -> None:
        self.model = llm_model
        self.confidence_threshold = confidence_threshold
        self.min_docs = min_docs
        self.max_iterations = max_iterations
        self.timeout_seconds = timeout_seconds
        try:
            self._client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout_seconds,
            )
        except Exception as e:
            log.error(f"CriticAgent init failed: {e}")
            self._client = None

    def run(self, state: ResearchState) -> ResearchState:
        log.info(
            f"Critic evaluating {len(state.ranked_docs)} docs "
            f"(iteration {state.iteration_count})"
        )
        t0 = time.perf_counter()

        docs = state.ranked_docs or state.retrieved_docs
        feedback = self._evaluate(state.user_query, docs, state.research_plan)

        # Apply iteration cap
        if state.iteration_count >= self.max_iterations:
            feedback.needs_more_retrieval = False
            log.warning(f"Max iterations ({self.max_iterations}) reached — forcing write")

        # Filter to approved docs
        approved_ids = set(feedback.approved_doc_ids)
        if approved_ids:
            state.verified_docs = [d for d in docs if d.id in approved_ids]
        else:
            # If critic didn't specify IDs, take all docs above credibility threshold
            state.verified_docs = [d for d in docs if d.credibility_score >= 0.5]

        # Ensure minimum doc count
        if len(state.verified_docs) < self.min_docs:
            state.verified_docs = docs[: max(self.min_docs, len(docs))]
            if not feedback.needs_more_retrieval:
                feedback.needs_more_retrieval = len(docs) < self.min_docs

        elapsed = (time.perf_counter() - t0) * 1000
        state.critic_feedback = feedback
        state.latency_ms["critic"] = elapsed
        state.agent_logs.append({
            "agent": "critic",
            "confidence": feedback.confidence_score,
            "approved_docs": len(state.verified_docs),
            "needs_more": feedback.needs_more_retrieval,
            "hallucination_risk": feedback.hallucination_risk,
            "issues": feedback.issues,
            "elapsed_ms": elapsed,
        })

        log.info(
            f"Critic: confidence={feedback.confidence_score:.2f} | "
            f"approved={len(state.verified_docs)} | "
            f"needs_more={feedback.needs_more_retrieval} | {elapsed:.0f}ms"
        )
        return state

    def _evaluate(
        self,
        query: str,
        docs: list[ResearchDocument],
        plan,
    ) -> CriticFeedback:
        if not docs:
            return CriticFeedback(
                confidence_score=0.0,
                issues=["No documents retrieved"],
                needs_more_retrieval=True,
                hallucination_risk="high",
            )

        if self._client is None:
            # Heuristic fallback
            return self._heuristic_evaluate(docs)

        docs_text = "\n\n".join(
            f"[ID: {d.id}] [{d.source}] {d.title}\n{d.content[:400]}"
            for d in docs[:8]  # Limit to avoid context overflow
        )
        themes = ", ".join(plan.key_themes) if plan else "general research"

        user_msg = _USER_TEMPLATE.format(
            query=query,
            n=len(docs),
            docs_text=docs_text,
            themes=themes,
        )

        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.1,
                max_tokens=512,
                timeout=self.timeout_seconds,
            )
            raw = response.choices[0].message.content or "{}"
            data = json.loads(raw)
            return CriticFeedback(**data)
        except Exception as e:
            log.error(f"Critic LLM call failed: {e}")
            return self._heuristic_evaluate(docs)

    @staticmethod
    def _heuristic_evaluate(docs: list[ResearchDocument]) -> CriticFeedback:
        """Rule-based fallback evaluation."""
        high_cred = [d for d in docs if d.credibility_score >= 0.7]
        confidence = min(len(docs) / 5.0, 1.0)
        return CriticFeedback(
            confidence_score=confidence,
            issues=[] if confidence > 0.5 else ["Low document count"],
            approved_doc_ids=[d.id for d in high_cred or docs],
            needs_more_retrieval=len(docs) < 3,
            hallucination_risk="medium" if confidence < 0.6 else "low",
        )
