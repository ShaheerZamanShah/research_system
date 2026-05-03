"""
app/utils/intent.py
LLM-based intent classifier + direct conversational responder.
Keeps non-research messages out of the expensive pipeline.
"""

from __future__ import annotations

import re

from openai import OpenAI
from app.utils.logger import get_logger

log = get_logger("Intent")
_INTENT_TIMEOUT_SECONDS = 8


def _heuristic_is_research(query: str) -> bool:
    """Heuristic classifier for research intent."""
    q = query.strip().lower()
    if not q:
        return False

    # Treat short greetings/chit-chat as conversational.
    conversational = {
        "hi", "hello", "hey", "yo", "sup", "hola", "namaste",
        "good morning", "good afternoon", "good evening",
        "how are you", "how r u", "what's up", "whats up",
        "thanks", "thank you", "ok", "okay", "bye",
    }
    if q in conversational:
        return False

    if len(q.split()) <= 3 and re.fullmatch(r"[a-z\s!?.,']+", q):
        return False

    research_triggers = [
        "explain",
        "in detail",
        "detailed",
        "overview",
        "analysis",
        "research",
        "report",
        "compare",
        "difference",
        "history",
        "timeline",
        "how does",
        "why",
        "what is",
        "mechanism",
        "process",
        "methods",
        "applications",
        "advantages",
        "disadvantages",
        "limitations",
    ]
    if any(trigger in q for trigger in research_triggers):
        return True

    # Longer queries are more likely to be research requests.
    if len(q.split()) >= 5:
        return True

    return False


def is_research_query(query: str, api_key: str, base_url: str, model: str) -> bool:
    """
    Returns True  → genuine research request → run full pipeline
    Returns False → chit-chat / greeting / simple question → answer directly

    Fails safe to True so no real query ever gets silently dropped.
    """
    # Use heuristics first to avoid an unnecessary LLM call for obvious cases.
    heuristic = _heuristic_is_research(query)
    if heuristic is True:
        return True

    if not api_key:
        log.warning("No API key set — defaulting all queries to research pipeline")
        return True

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=_INTENT_TIMEOUT_SECONDS)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{
                "role": "user",
                "content": (
                    "Does this message require searching the web and generating "
                    "a detailed research report to answer properly? "
                    "Reply with only YES or NO — no other words.\n\n"
                    f'Message: "{query}"'
                ),
            }],
            max_tokens=5,
            temperature=0,
            timeout=_INTENT_TIMEOUT_SECONDS,
        )
        answer = (resp.choices[0].message.content or "").strip().upper()
        is_research = answer.startswith("YES")
        log.info(
            f"Intent: '{query[:60]}' → "
            f"{'RESEARCH PIPELINE' if is_research else 'DIRECT REPLY'} (model said: {answer})"
        )
        return is_research

    except Exception as e:
        log.warning(
            f"Intent check failed ({e}) — using heuristic: "
            f"{'RESEARCH PIPELINE' if heuristic else 'DIRECT REPLY'}"
        )
        return heuristic


def get_direct_response(query: str, api_key: str, base_url: str, model: str) -> str:
    """
    Sends the message straight to the LLM for a natural, instant reply.
    No retrieval, no pipeline — just a normal chat response.
    """
    if not api_key:
        return "Hello! I'm your AI research assistant. Ask me to research any topic and I'll generate a detailed report."

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=_INTENT_TIMEOUT_SECONDS)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful AI research assistant. "
                        "For casual messages, greetings, or simple questions, "
                        "reply naturally and conversationally. Keep it brief and friendly. "
                        "If it seems like the user wants in-depth information on a topic, "
                        "encourage them to ask you to 'research' it so you can generate "
                        "a full cited report."
                    ),
                },
                {
                    "role": "user",
                    "content": query,
                },
            ],
            max_tokens=256,
            temperature=0.7,
            timeout=_INTENT_TIMEOUT_SECONDS,
        )
        reply = resp.choices[0].message.content or ""
        log.info(f"Direct reply generated ({len(reply)} chars)")
        return reply

    except Exception as e:
        log.error(f"Direct response failed: {e}")
        return "Hello! How can I help you? Ask me to research any topic for a detailed report."
