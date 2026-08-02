"""
searchengine.config
~~~~~~~~~~~~~~~~~~~
Centralised configuration loaded from environment variables / .env file manually.
Removes pydantic dependency.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


class Settings:
    def __init__(self) -> None:
        # Load from .env if it exists
        env_path = Path(".env")
        if env_path.exists():
            with env_path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" in line:
                        k, v = line.split("=", 1)
                        k = k.strip()
                        v = v.strip()
                        # Strip quotes
                        if len(v) >= 2 and v[0] in ('"', "'") and v[-1] == v[0]:
                            v = v[1:-1]
                        os.environ.setdefault(k, v)

        # ── PostgreSQL ─────────────────────────────────────────────────────────
        self.postgres_host: str = os.environ.get("POSTGRES_HOST", "localhost")
        self.postgres_port: int = int(os.environ.get("POSTGRES_PORT", "5432"))
        self.postgres_db: str = os.environ.get("POSTGRES_DB", "searchengine")
        self.postgres_user: str = os.environ.get("POSTGRES_USER", "searchengine")
        self.postgres_password: str = os.environ.get("POSTGRES_PASSWORD", "changeme")

        # ── Redis ──────────────────────────────────────────────────────────────────
        self.redis_url: str = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
        self.redis_query_ttl_seconds: int = int(os.environ.get("REDIS_QUERY_TTL_SECONDS", "300"))

        # ── Index ──────────────────────────────────────────────────────────────────
        self.index_dir: Path = Path(os.environ.get("INDEX_DIR", "./data/index"))
        self.segment_max_postings: int = int(os.environ.get("SEGMENT_MAX_POSTINGS", "2000000"))

        # ── API ────────────────────────────────────────────────────────────────────
        self.api_host: str = os.environ.get("API_HOST", "0.0.0.0")
        self.api_port: int = int(os.environ.get("API_PORT", "8000"))
        self.api_workers: int = int(os.environ.get("API_WORKERS", "2"))

        # ── Ingestion ──────────────────────────────────────────────────────────────
        self.wiki_dump_path: Path = Path(os.environ.get("WIKI_DUMP_PATH", "./data/raw/simplewiki-latest-articles.xml.bz2"))
        self.ingest_batch_size: int = int(os.environ.get("INGEST_BATCH_SIZE", "500"))

        # ── BM25 hyperparameters ───────────────────────────────────────────────────
        self.bm25_k1: float = float(os.environ.get("BM25_K1", "1.5"))
        self.bm25_b: float = float(os.environ.get("BM25_B", "0.75"))

    @property
    def postgres_dsn(self) -> str:
        """SQLAlchemy connection string using the pg8000 pure-python driver."""
        return (
            f"postgresql+pg8000://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def postgres_dsn_sync(self) -> str:
        """Sync DSN used by Alembic CLI and Ingest script."""
        return self.postgres_dsn


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton Settings instance (cached after first call)."""
    return Settings()
