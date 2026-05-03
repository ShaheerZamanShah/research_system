"""
app/config/settings.py
Application-wide configuration using Pydantic Settings.
All values can be overridden via environment variables or a .env file.
"""

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM ──────────────────────────────────────────────────────────────────
    openai_api_key: str = Field(default="", description="OpenAI API key")
    openai_base_url: str = Field(
        default="https://api.openai.com/v1", description="OpenAI-compatible base URL"
    )
    llm_model: str = Field(default="gpt-4o-mini", description="Chat model to use")
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=4096, ge=256)
    llm_timeout_seconds: int = Field(default=25, description="LLM request timeout")

    # ── RAG ──────────────────────────────────────────────────────────────────
    embedding_model: str = Field(
        default="text-embedding-3-small", description="OpenAI embedding model"
    )
    faiss_index_path: str = Field(default="data/faiss_index", description="Persist path")
    top_k_vector: int = Field(default=10, description="FAISS top-k")
    top_k_bm25: int = Field(default=10, description="BM25 top-k")
    top_k_rerank: int = Field(default=5, description="After cross-encoder rerank")
    max_rerank_candidates: int = Field(
        default=20, description="Max candidates passed into cross-encoder rerank"
    )
    max_sub_queries: int = Field(default=3, description="Max sub-queries per plan")
    chunk_size: int = Field(default=512)
    chunk_overlap: int = Field(default=64)
    search_timeout_seconds: int = Field(default=12, description="Timeout for web/arXiv")

    # ── Reranker ─────────────────────────────────────────────────────────────
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="HuggingFace cross-encoder model",
    )

    # ── Agent Loop ────────────────────────────────────────────────────────────
    max_iterations: int = Field(default=3, description="Max reflection loops")
    min_docs_required: int = Field(default=3, description="Min docs before writing")
    confidence_threshold: float = Field(
        default=0.6, description="Critic confidence gate"
    )

    # ── Tools ─────────────────────────────────────────────────────────────────
    serp_api_key: str = Field(default="", description="SerpAPI key for web search")
    max_web_results: int = Field(default=5)
    max_arxiv_results: int = Field(default=3)
    index_external_docs: bool = Field(
        default=False, description="Index external docs into local stores"
    )

    # ── API ──────────────────────────────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)

    # ── Redis (optional) ─────────────────────────────────────────────────────
    redis_url: str = Field(default="redis://localhost:6379/0")
    cache_ttl_seconds: int = Field(default=3600)
    use_redis_cache: bool = Field(default=False)

    # ── LangSmith (optional) ─────────────────────────────────────────────────
    langchain_tracing_v2: bool = Field(default=False)
    langchain_api_key: str = Field(default="")
    langchain_project: str = Field(default="research-system")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached singleton settings loader."""
    return Settings()
