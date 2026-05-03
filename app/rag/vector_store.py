"""
app/rag/vector_store.py
FAISS-backed dense vector store.
Uses google-genai (new SDK) for Google embeddings, openai for OpenAI embeddings.
"""

from __future__ import annotations

import json
import numpy as np
from pathlib import Path
from typing import Optional

from app.schemas.state import ResearchDocument
from app.utils.logger import get_logger

log = get_logger("VectorStore")

_GOOGLE_BASE_URL = "generativelanguage.googleapis.com"


class FAISSVectorStore:
    """
    Dense embedding store using FAISS.
    Auto-detects Google vs OpenAI backend from the base URL.
    """

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        index_path: str = "data/faiss_index",
        openai_api_key: str = "",
        openai_base_url: str = "https://api.openai.com/v1",
    ) -> None:
        self.embedding_model = embedding_model
        self.index_path = Path(index_path)
        self._api_key = openai_api_key
        self._base_url = openai_base_url
        self._docs: list[ResearchDocument] = []
        self._embeddings: Optional[np.ndarray] = None
        self._index = None
        self._google_client = None
        self._openai_client = None

        self._use_google = _GOOGLE_BASE_URL in openai_base_url

        # Load FAISS
        try:
            import faiss
            self._faiss = faiss
        except ImportError:
            log.error("faiss-cpu not installed — vector search disabled")
            self._faiss = None

        if self._use_google:
            self._init_google_client()
        else:
            self._init_openai_client()

    def _init_openai_client(self) -> None:
        try:
            from openai import OpenAI
            self._openai_client = OpenAI(api_key=self._api_key, base_url=self._base_url)
            log.info("VectorStore: using OpenAI embeddings")
        except Exception as e:
            log.warning(f"OpenAI client init failed: {e}")

    def _init_google_client(self) -> None:
        # Try new SDK first (google-genai), fall back to old (google-generativeai)
        try:
            from google import genai
            self._google_client = genai.Client(api_key=self._api_key)
            self._google_sdk = "new"
            log.info(f"VectorStore: using Google embeddings via google-genai ({self.embedding_model})")
            return
        except ImportError:
            pass

        try:
            import google.generativeai as genai_old
            genai_old.configure(api_key=self._api_key)
            self._google_client = genai_old
            self._google_sdk = "old"
            log.warning("VectorStore: using deprecated google-generativeai SDK — run: pip install google-genai")
            return
        except ImportError:
            pass

        log.error(
            "No Google AI SDK found. Run: pip install google-genai\n"
            "Falling back to random embeddings."
        )
        self._google_sdk = None

    def _embed(self, texts: list[str]) -> np.ndarray:
        if self._use_google:
            return self._embed_google(texts)
        return self._embed_openai(texts)

    def _embed_openai(self, texts: list[str]) -> np.ndarray:
        if self._openai_client is None:
            log.warning("No OpenAI client — using random embeddings (testing mode)")
            return np.random.rand(len(texts), 1536).astype("float32")
        try:
            response = self._openai_client.embeddings.create(
                model=self.embedding_model,
                input=texts,
            )
            return np.array([item.embedding for item in response.data], dtype="float32")
        except Exception as e:
            log.error(f"OpenAI embedding failed: {e}")
            return np.random.rand(len(texts), 1536).astype("float32")

    def _embed_google(self, texts: list[str]) -> np.ndarray:
        if self._google_client is None or self._google_sdk is None:
            log.warning("No Google client — using random embeddings")
            return np.random.rand(len(texts), 768).astype("float32")

        try:
            if self._google_sdk == "new":
                # New google-genai SDK
                result = self._google_client.models.embed_content(
                    model=self.embedding_model,
                    contents=texts,
                )
                # result.embeddings is a list of ContentEmbedding objects
                vectors = [e.values for e in result.embeddings]
                return np.array(vectors, dtype="float32")

            else:
                # Old google-generativeai SDK (deprecated fallback)
                result = self._google_client.embed_content(
                    model=f"models/{self.embedding_model}",
                    content=texts,
                    task_type="retrieval_document",
                )
                embeddings = result["embedding"]
                if isinstance(embeddings[0], float):
                    embeddings = [embeddings]
                return np.array(embeddings, dtype="float32")

        except Exception as e:
            log.error(f"Google embedding failed: {e}")
            return np.random.rand(len(texts), 768).astype("float32")

    def add_documents(self, docs: list[ResearchDocument]) -> None:
        if not docs:
            return
        if self._faiss is None:
            log.error("FAISS unavailable — skipping vector indexing")
            return

        vectors = self._embed([d.content for d in docs])

        if vectors.size == 0:
            return

        dim = vectors.shape[1]
        if self._index is None:
            self._index = self._faiss.IndexFlatIP(dim)

        self._faiss.normalize_L2(vectors)
        self._index.add(vectors)
        self._docs.extend(docs)

        if self._embeddings is None:
            self._embeddings = vectors
        else:
            self._embeddings = np.vstack([self._embeddings, vectors])

        log.info(f"FAISS index now has {self._index.ntotal} vectors")

    def search(self, query: str, top_k: int = 10) -> list[ResearchDocument]:
        if self._index is None or not self._docs:
            log.warning("FAISS index empty — returning []")
            return []
        if self._faiss is None:
            return []

        query_vec = self._embed([query])
        if query_vec.size == 0:
            return []

        self._faiss.normalize_L2(query_vec)
        scores, indices = self._index.search(query_vec, min(top_k, len(self._docs)))

        results: list[ResearchDocument] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            doc = self._docs[idx].model_copy(
                update={"score": float(score), "retrieval_method": "vector"}
            )
            results.append(doc)

        log.debug(f"FAISS returned {len(results)} docs")
        return results

    def persist(self) -> None:
        if self._index is None or self._faiss is None:
            return
        self.index_path.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(self._index, str(self.index_path / "index.faiss"))
        docs_data = [d.model_dump() for d in self._docs]
        (self.index_path / "docs.json").write_text(json.dumps(docs_data))
        log.info(f"FAISS index persisted to {self.index_path}")

    def load(self) -> None:
        idx_file = self.index_path / "index.faiss"
        docs_file = self.index_path / "docs.json"
        if not idx_file.exists() or not docs_file.exists():
            log.info("No existing FAISS index found — starting fresh")
            return
        if self._faiss is None:
            return
        self._index = self._faiss.read_index(str(idx_file))
        docs_data = json.loads(docs_file.read_text())
        self._docs = [ResearchDocument(**d) for d in docs_data]
        log.info(f"FAISS index loaded: {len(self._docs)} documents")
