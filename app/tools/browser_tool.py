"""
app/tools/browser_tool.py
Minimal async URL fetcher that extracts plain text from HTML pages.
Used to enrich snippets with full page content when needed.
"""

from __future__ import annotations

import aiohttp
from bs4 import BeautifulSoup

from app.utils.logger import get_logger
from app.utils.helpers import truncate_to_tokens

log = get_logger("BrowserTool")

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; ResearchBot/1.0; +https://github.com/research-system)"
}


async def fetch_page_text(url: str, max_tokens: int = 1500) -> str:
    """
    Fetch a URL and return its main textual content, truncated to max_tokens.
    Returns empty string on any failure.
    """
    if not url or not url.startswith("http"):
        return ""

    try:
        async with aiohttp.ClientSession(headers=_HEADERS) as session:
            async with session.get(
                url, timeout=aiohttp.ClientTimeout(total=15), allow_redirects=True
            ) as resp:
                if resp.status != 200:
                    log.warning(f"HTTP {resp.status} for {url}")
                    return ""
                content_type = resp.headers.get("Content-Type", "")
                if "html" not in content_type:
                    return ""
                html = await resp.text(errors="ignore")
    except Exception as e:
        log.debug(f"fetch_page_text failed for {url}: {e}")
        return ""

    try:
        soup = BeautifulSoup(html, "html.parser")
        # Remove boilerplate
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        text = "\n".join(line for line in text.splitlines() if len(line) > 30)
        return truncate_to_tokens(text, max_tokens)
    except Exception as e:
        log.debug(f"HTML parse error for {url}: {e}")
        return ""
