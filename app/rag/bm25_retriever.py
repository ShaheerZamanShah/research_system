"""
app/rag/bm25_retriever.py
BM25 sparse keyword retriever using rank_bm25.
"""

from __future__ import annotations

import re
from typing import Optional

from rank_bm25 import BM25Okapi

from app.schemas.state import ResearchDocument
from app.utils.logger import get_logger

log = get_logger("BM25Retriever")


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + lower tokenizer."""
    return re.findall(r"\b\w+\b", text.lower())


class BM25Retriever:
    """
    In-memory BM25 index over a corpus of ResearchDocuments.
    Rebuild is cheap for small corpora; can be swapped for ElasticSearch for scale.
    """

    def __init__(self) -> None:
        self._corpus: list[ResearchDocument] = []
        self._bm25: Optional[BM25Okapi] = None

    def add_documents(self, docs: list[ResearchDocument]) -> None:
        """Add documents and rebuild index."""
        if not docs:
            return
        self._corpus.extend(docs)
        tokenized = [_tokenize(d.content) for d in self._corpus]
        # BM25Okapi requires at least one non-empty document
        if not any(tokenized):
            return
        self._bm25 = BM25Okapi(tokenized)
        log.info(f"BM25 index rebuilt with {len(self._corpus)} documents")

    def retrieve(self, query: str, top_k: int = 10) -> list[ResearchDocument]:
        """Return top-k documents by BM25 score."""
        if not self._bm25 or not self._corpus:
            log.warning("BM25 index is empty — returning []")
            return []

        tokens = _tokenize(query)
        scores = self._bm25.get_scores(tokens)

        ranked = sorted(
            zip(scores, self._corpus), key=lambda x: x[0], reverse=True
        )[:top_k]

        results: list[ResearchDocument] = []
        for score, doc in ranked:
            if score > 0:
                results.append(
                    doc.model_copy(
                        update={"score": float(score), "retrieval_method": "bm25"}
                    )
                )

        log.debug(f"BM25 returned {len(results)} docs for query: '{query[:60]}'")
        return results

    def clear(self) -> None:
        self._corpus = []
        self._bm25 = None
