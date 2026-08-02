"""
searchengine.db.models
~~~~~~~~~~~~~~~~~~~~~~~
SQLAlchemy ORM models for the document store.

Schema
------
documents
    id          BIGSERIAL PRIMARY KEY
    title       TEXT NOT NULL
    url         TEXT
    raw_text    TEXT NOT NULL
    doc_length  INTEGER NOT NULL DEFAULT 0   -- token count (for BM25)
    indexed_at  TIMESTAMPTZ DEFAULT NOW()

Design decisions
----------------
* ``raw_text`` is stored in PostgreSQL (not in the index) so that:
  - Snippet generation doesn't require reading the index (which is optimised
    for term lookup, not sequential text retrieval).
  - Documents can be re-indexed (e.g., after a tokenizer change) without
    re-ingesting from the source.
* ``doc_length`` is stored here rather than in the index to avoid a separate
  doc-length array file.  At 100× corpus, move to a memory-mapped uint32
  array indexed by doc_id for O(1) lookup without DB overhead.
* No full-text search columns — we deliberately avoid PostgreSQL's ``tsvector``
  since we implement our own ranking.
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import BigInteger, DateTime, Integer, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    url: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    doc_length: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    indexed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    def __repr__(self) -> str:
        return f"<Document id={self.id} title={self.title!r}>"
