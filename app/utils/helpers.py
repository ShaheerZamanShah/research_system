"""
app/utils/helpers.py
Shared helper functions: timing, token counting, text chunking, deduplication.
"""

import time
import hashlib
import functools
from typing import Any, Callable, TypeVar
import tiktoken

from app.utils.logger import get_logger

log = get_logger("helpers")

F = TypeVar("F", bound=Callable[..., Any])


# ── Timing Decorator ─────────────────────────────────────────────────────────

def timeit(label: str = ""):
    """Decorator that logs wall-clock latency of a function."""
    def decorator(fn: F) -> F:
        @functools.wraps(fn)
        async def async_wrapper(*args, **kwargs):
            start = time.perf_counter()
            result = await fn(*args, **kwargs)
            elapsed = (time.perf_counter() - start) * 1000
            log.info(f"{label or fn.__name__} completed in {elapsed:.1f}ms")
            return result

        @functools.wraps(fn)
        def sync_wrapper(*args, **kwargs):
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            elapsed = (time.perf_counter() - start) * 1000
            log.info(f"{label or fn.__name__} completed in {elapsed:.1f}ms")
            return result

        import asyncio
        if asyncio.iscoroutinefunction(fn):
            return async_wrapper  # type: ignore
        return sync_wrapper  # type: ignore
    return decorator


# ── Token Counting ────────────────────────────────────────────────────────────

_enc_cache: dict[str, tiktoken.Encoding] = {}


def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """Count tokens for a given model."""
    try:
        if model not in _enc_cache:
            _enc_cache[model] = tiktoken.encoding_for_model(model)
        return len(_enc_cache[model].encode(text))
    except Exception:
        # Rough fallback
        return len(text.split()) * 4 // 3


def truncate_to_tokens(text: str, max_tokens: int, model: str = "gpt-4o-mini") -> str:
    """Truncate text to fit within max_tokens."""
    try:
        enc = _enc_cache.get(model) or tiktoken.encoding_for_model(model)
        _enc_cache[model] = enc
        tokens = enc.encode(text)
        if len(tokens) <= max_tokens:
            return text
        return enc.decode(tokens[:max_tokens])
    except Exception:
        words = text.split()
        return " ".join(words[:max_tokens])


# ── Text Chunking ─────────────────────────────────────────────────────────────

def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
    model: str = "gpt-4o-mini",
) -> list[str]:
    """Split text into overlapping token-based chunks."""
    try:
        enc = _enc_cache.get(model) or tiktoken.encoding_for_model(model)
        _enc_cache[model] = enc
        tokens = enc.encode(text)
    except Exception:
        tokens = text.split()  # type: ignore

    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        try:
            chunks.append(enc.decode(chunk_tokens))  # type: ignore
        except Exception:
            chunks.append(" ".join(chunk_tokens))  # type: ignore
        start += chunk_size - overlap

    return chunks


# ── Deduplication ─────────────────────────────────────────────────────────────

def deduplicate_docs(docs: list[dict]) -> list[dict]:
    """Remove duplicate documents by content hash."""
    seen: set[str] = set()
    unique: list[dict] = []
    for doc in docs:
        content = doc.get("content", "")
        h = hashlib.md5(content.encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append(doc)
    log.debug(f"Dedup: {len(docs)} → {len(unique)} documents")
    return unique


# ── Misc ──────────────────────────────────────────────────────────────────────

def safe_get(d: dict, *keys: str, default: Any = None) -> Any:
    """Safely traverse nested dicts."""
    for key in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(key, default)  # type: ignore
    return d
