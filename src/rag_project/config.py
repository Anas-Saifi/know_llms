"""Central configuration for the RAG core and the FastAPI backend.

Values come from environment variables (or a ``.env`` file at the project
root). Nothing here is instantiated at import time beyond the ``Settings``
class definition; heavy clients (LLM, embeddings, Chroma, BM25) are built
lazily by ``retrieval``/``agent`` on first use.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]


def _default_database_url() -> str:
    # Vercel functions have an ephemeral, mostly read-only filesystem;
    # /tmp is writable there (but data does not persist across instances).
    # Set DATABASE_URL to an external database for durable production data.
    if os.getenv("VERCEL"):
        return "sqlite+aiosqlite:////tmp/know-llms.db"
    return f"sqlite+aiosqlite:///{PROJECT_ROOT / 'data' / 'app.db'}"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Providers ------------------------------------------------------- #
    openrouter_api_key: Optional[str] = None
    cohere_api_key: Optional[str] = None
    chat_model: str = "nvidia/nemotron-3-ultra-550b-a55b:free"
    embedding_model: str = "nvidia/nemotron-3.5-embed-8b:free"
    judge_model: str = "nvidia/nemotron-3-ultra-550b:free"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    rerank_top_n: int = 8

    # --- Corpus / retrieval ------------------------------------------------ #
    # Dense vectors live in Pinecone; chunk texts + citation metadata live in
    # the local slim corpus (corpus.jsonl) used for BM25 and hydration.
    pinecone_api_key: Optional[str] = None
    # e.g. https://<index>-<project>.svc.<env>.pinecone.io (from
    # scripts/build_corpus.py output or the Pinecone console)
    pinecone_index_host: Optional[str] = None
    pinecone_namespace: str = "papers"
    corpus_path: Path = PACKAGE_DIR / "corpus.jsonl"

    # --- Backend ---------------------------------------------------------- #
    database_url: str = Field(default_factory=_default_database_url)
    cors_origins: str = "http://localhost:3000"
    history_limit: int = 20  # messages replayed into the graph per turn
    guest_rate_limit_per_minute: int = 10
    auth_rate_limit_per_minute: int = 60
    max_concurrent_generations: int = 4
    trust_proxy_headers: bool = False  # honor X-Forwarded-For for rate limiting

    # --- Clerk auth -------------------------------------------------------- #
    clerk_jwks_url: Optional[str] = None
    clerk_issuer: Optional[str] = None
    clerk_audience: Optional[str] = None
    clerk_secret_key: Optional[str] = None
    # Local-development escape hatch: when set, authenticated endpoints act
    # as this user without a token. Never set this in production.
    dev_user_id: Optional[str] = None

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def clerk_configured(self) -> bool:
        return bool(self.clerk_jwks_url and self.clerk_issuer)


@lru_cache
def get_settings() -> Settings:
    return Settings()
