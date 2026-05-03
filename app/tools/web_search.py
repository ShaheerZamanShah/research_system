"""
app/tools/web_search.py
Web search tool using SerpAPI or DuckDuckGo (no API key required).
"""

from __future__ import annotations

import asyncio
import uuid

import aiohttp

from app.schemas.state import ResearchDocument
from app.utils.logger import get_logger

log = get_logger("WebSearch")

_CACHE_TTL_SECONDS = 900
_CACHE: dict[str, tuple[float, list[ResearchDocument]]] = {}


def _cache_key(query: str, max_results: int, serp_api_key: str) -> str:
    key = f"{query.lower()}|{max_results}|{'serp' if serp_api_key else 'ddg'}"
    return key


def _cache_get(key: str) -> list[ResearchDocument] | None:
    cached = _CACHE.get(key)
    if not cached:
        return None
    ts, docs = cached
    if (asyncio.get_running_loop().time() - ts) > _CACHE_TTL_SECONDS:
        _CACHE.pop(key, None)
        return None
    return [d.model_copy() for d in docs]


def _cache_set(key: str, docs: list[ResearchDocument]) -> None:
    _CACHE[key] = (asyncio.get_running_loop().time(), docs)


async def web_search(
    query: str,
    max_results: int = 5,
    serp_api_key: str = "",
) -> list[ResearchDocument]:
    """Search the web and return ResearchDocuments."""
    key = _cache_key(query, max_results, serp_api_key)
    cached = _cache_get(key)
    if cached is not None:
        log.info(f"Web search cache hit for: '{query[:60]}'")
        return cached

    if serp_api_key:
        docs = await _serp_search(query, max_results, serp_api_key)
    else:
        docs = await _duckduckgo_search(query, max_results)

    if docs:
        _cache_set(key, docs)
    return docs


async def _serp_search(
    query: str, max_results: int, api_key: str
) -> list[ResearchDocument]:
    """SerpAPI Google Search."""
    url = "https://serpapi.com/search"
    params = {
        "q": query,
        "api_key": api_key,
        "num": max_results,
        "engine": "google",
    }
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(
                url,
                params=params,
                timeout=aiohttp.ClientTimeout(total=15),
            ) as resp:
                data = await resp.json()
    except Exception as e:
        log.error(f"SerpAPI error: {e}")
        return []

    docs: list[ResearchDocument] = []
    for item in data.get("organic_results", [])[:max_results]:
        docs.append(
            ResearchDocument(
                id=str(uuid.uuid4()),
                content=item.get("snippet", ""),
                title=item.get("title", ""),
                url=item.get("link", ""),
                source="web:serpapi",
                retrieval_method="web",
                credibility_score=0.7,
            )
        )

    log.info(f"SerpAPI returned {len(docs)} results for: '{query[:60]}'")
    return docs


async def _duckduckgo_search(query: str, max_results: int) -> list[ResearchDocument]:
    """DuckDuckGo search via duckduckgo-search library."""
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS

        def _search_sync() -> list[dict]:
            with DDGS() as ddgs:
                return list(ddgs.text(query, max_results=max_results))

        loop = asyncio.get_running_loop()
        results = await loop.run_in_executor(None, _search_sync)

        docs: list[ResearchDocument] = []
        for item in results:
            body = item.get("body", "")
            if not body:
                continue
            docs.append(
                ResearchDocument(
                    id=str(uuid.uuid4()),
                    content=body,
                    title=item.get("title", ""),
                    url=item.get("href", ""),
                    source="web:duckduckgo",
                    retrieval_method="web",
                    credibility_score=0.65,
                )
            )

        log.info(f"DuckDuckGo returned {len(docs)} results for: '{query[:60]}'")
        return docs
    except ImportError:
        log.error("duckduckgo-search library not installed")
        return []
    except Exception as e:
        log.error(f"DuckDuckGo search error: {e}")
        return []
