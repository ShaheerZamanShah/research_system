"""
app/agents/memory.py
Memory Agent — stores past queries and report summaries in a vector store
for long-term retrieval and context injection.
"""

from __future__ import annotations

import json
import uuid
import time
from pathlib import Path

from app.schemas.state import ResearchDocument
from app.utils.logger import get_logger

log = get_logger("MemoryAgent")

_MEMORY_FILE = Path("data/memory.jsonl")


class MemoryAgent:
    """
    Long-term memory using:
    - A JSONL file for persistence (human-readable)
    - FAISS for semantic search over past summaries
    
    Allows the system to recall relevant prior research when a new
    query is submitted, enabling iterative knowledge building.
    """

    def __init__(self, vector_store=None) -> None:
        self._store = vector_store  # Optional FAISSVectorStore
        self._records: list[dict] = []
        self._load()

    def _load(self) -> None:
        """Load persisted memory from disk."""
        if _MEMORY_FILE.exists():
            with open(_MEMORY_FILE) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            self._records.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
            log.info(f"Memory loaded: {len(self._records)} past queries")

    def save(self, query: str, report_summary: str, sources: list[str]) -> None:
        """Persist a completed research session."""
        record = {
            "id": str(uuid.uuid4()),
            "timestamp": time.time(),
            "query": query,
            "summary": report_summary[:500],
            "sources": sources[:5],
        }
        self._records.append(record)

        _MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(_MEMORY_FILE, "a") as f:
            f.write(json.dumps(record) + "\n")

        # Index in vector store for semantic recall
        if self._store:
            doc = ResearchDocument(
                id=record["id"],
                content=f"Query: {query}\nSummary: {report_summary[:500]}",
                title=query[:80],
                source="memory",
                retrieval_method="memory",
                credibility_score=1.0,
            )
            self._store.add_documents([doc])

        log.info(f"Memory saved: '{query[:60]}'")

    def recall(self, query: str, top_k: int = 3) -> list[dict]:
        """Find similar past queries using semantic or keyword search."""
        if self._store:
            docs = self._store.search(query, top_k=top_k)
            return [
                r for r in self._records
                if any(d.id == r["id"] for d in docs)
            ]

        # Fallback: simple substring match
        q_lower = query.lower()
        matches = [
            r for r in self._records
            if any(word in r["query"].lower() for word in q_lower.split())
        ]
        return matches[:top_k]

    def inject_context(self, query: str) -> list[ResearchDocument]:
        """
        Return relevant past summaries as ResearchDocuments
        so they can seed the current retrieval pipeline.
        """
        past = self.recall(query)
        docs: list[ResearchDocument] = []
        for r in past:
            docs.append(
                ResearchDocument(
                    id=r["id"],
                    content=f"[Past Research] {r['query']}\n{r['summary']}",
                    title=r["query"][:80],
                    source="memory",
                    retrieval_method="memory",
                    credibility_score=0.8,
                    url="",
                )
            )
        if docs:
            log.info(f"Memory injecting {len(docs)} past summaries for '{query[:60]}'")
        return docs
