"""
app/tools/arxiv_search.py
Fetches papers from the arXiv API for academic/scientific queries.
"""

from __future__ import annotations

import uuid
import asyncio
import aiohttp
import xml.etree.ElementTree as ET

from app.schemas.state import ResearchDocument
from app.utils.logger import get_logger

log = get_logger("ArxivSearch")

_CACHE_TTL_SECONDS = 1800
_CACHE: dict[str, tuple[float, list[ResearchDocument]]] = {}


def _cache_key(query: str, max_results: int) -> str:
    return f"{query.lower()}|{max_results}"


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

_ARXIV_API = "http://export.arxiv.org/api/query"
_NS = "{http://www.w3.org/2005/Atom}"


async def _fetch_arxiv_xml(params: dict) -> str:
    """Fetch arXiv API response, retrying without SSL verification if needed."""
    timeout = aiohttp.ClientTimeout(total=20)

    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(_ARXIV_API, params=params, timeout=timeout) as resp:
                return await resp.text()
    except Exception as e:
        # Some Windows environments fail certificate validation for arXiv endpoints.
        msg = str(e)
        if "CERTIFICATE_VERIFY_FAILED" not in msg and "SSLCertVerificationError" not in msg:
            raise

    async with aiohttp.ClientSession() as session:
        async with session.get(_ARXIV_API, params=params, timeout=timeout, ssl=False) as resp:
            return await resp.text()


async def arxiv_search(
    query: str, max_results: int = 3
) -> list[ResearchDocument]:
    """Search arXiv and return paper abstracts as ResearchDocuments."""
    key = _cache_key(query, max_results)
    cached = _cache_get(key)
    if cached is not None:
        log.info(f"arXiv cache hit for: '{query[:60]}'")
        return cached
    params = {
        "search_query": f"all:{query}",
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }

    try:
        xml_text = await _fetch_arxiv_xml(params)
    except Exception as e:
        log.error(f"arXiv request failed: {e}")
        return []

    try:
        root = ET.fromstring(xml_text)
        entries = root.findall(f"{_NS}entry")
        docs: list[ResearchDocument] = []

        for entry in entries:
            title_el = entry.find(f"{_NS}title")
            summary_el = entry.find(f"{_NS}summary")
            id_el = entry.find(f"{_NS}id")

            title = (title_el.text or "").strip() if title_el is not None else ""
            summary = (summary_el.text or "").strip() if summary_el is not None else ""
            arxiv_url = (id_el.text or "").strip() if id_el is not None else ""

            if summary:
                docs.append(
                    ResearchDocument(
                        id=str(uuid.uuid4()),
                        content=f"[arXiv] {title}\n\n{summary}",
                        title=title,
                        url=arxiv_url,
                        source="arxiv",
                        retrieval_method="arxiv",
                        credibility_score=0.9,  # Academic papers are high-credibility
                    )
                )

        log.info(f"arXiv returned {len(docs)} papers for: '{query[:60]}'")
        if docs:
            _cache_set(key, docs)
        return docs
    except Exception as e:
        log.error(f"arXiv parse error: {e}")
        return []
