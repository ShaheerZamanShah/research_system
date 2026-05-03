"""
app/rag/reranker.py
Cross-encoder reranker using sentence-transformers ms-marco model.
"""

from __future__ import annotations

from app.schemas.state import ResearchDocument
from app.utils.logger import get_logger

log = get_logger("Reranker")


class CrossEncoderReranker:
    """
    Reranks candidate documents using a cross-encoder model.
    Cross-encoders are slower but much more accurate than bi-encoders
    because they jointly encode the (query, document) pair.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._load_model()

    def _load_model(self) -> None:
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
            log.info(f"Cross-encoder loaded: {self.model_name}")
        except Exception as e:
            log.warning(f"Cross-encoder unavailable ({e}) — will use score pass-through")

    def rerank(
        self, query: str, docs: list[ResearchDocument], top_k: int = 5
    ) -> list[ResearchDocument]:
        """
        Re-score and reorder documents.
        Falls back to original score ordering if model unavailable.
        """
        if not docs:
            return []

        if self._model is None:
            log.warning("No reranker model — returning by original score")
            return sorted(docs, key=lambda d: d.score, reverse=True)[:top_k]

        pairs = [(query, doc.content[:512]) for doc in docs]
        try:
            scores = self._model.predict(pairs)
        except Exception as e:
            log.error(f"Reranker prediction failed: {e}")
            return sorted(docs, key=lambda d: d.score, reverse=True)[:top_k]

        ranked = sorted(
            zip(scores, docs), key=lambda x: x[0], reverse=True
        )[:top_k]

        reranked: list[ResearchDocument] = []
        for score, doc in ranked:
            reranked.append(
                doc.model_copy(update={"score": float(score)})
            )

        log.info(f"Reranker: {len(docs)} → {len(reranked)} docs (top_k={top_k})")
        return reranked
