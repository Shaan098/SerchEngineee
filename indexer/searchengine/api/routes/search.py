"""
searchengine.api.routes.search
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
/search route — the main query endpoint.
"""
from __future__ import annotations

import time
from typing import Annotated, Any


from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse
from sqlalchemy import select, text

from searchengine.db.session import get_session
from searchengine.db.models import Document

router = APIRouter(tags=["search"])


async def _fetch_doc_lengths(doc_ids: list[int]) -> dict[int, int]:
    """Fetch doc_length for each doc_id from PostgreSQL."""
    if not doc_ids:
        return {}
    async with get_session() as session:
        result = await session.execute(
            select(Document.id, Document.doc_length).where(Document.id.in_(doc_ids))
        )
        return {row.id: row.doc_length for row in result}


async def _fetch_doc_meta(doc_ids: list[int]) -> dict[int, dict]:
    """Fetch title, url, raw_text for a list of doc_ids."""
    if not doc_ids:
        return {}
    async with get_session() as session:
        result = await session.execute(
            select(Document.id, Document.title, Document.url, Document.raw_text)
            .where(Document.id.in_(doc_ids))
        )
        return {
            row.id: {"title": row.title, "url": row.url, "raw_text": row.raw_text}
            for row in result
        }


@router.get("")
async def search(
    request: Request,
    q: Annotated[str, Query(min_length=1, max_length=500, description="Search query")],
    page: Annotated[int, Query(ge=1, le=100)] = 1,
    page_size: Annotated[int, Query(ge=1, le=50)] = 10,
) -> JSONResponse:
    """Execute a search query and return ranked results.

    Supports AND/OR/phrase/fuzzy syntax. Examples:
    - `python tutorial`          → AND search
    - `python OR ruby`           → OR search
    - `"machine learning"`       → exact phrase
    - `machien~2`                → fuzzy (edit distance ≤ 2)
    """
    executor = request.app.state.executor
    cache: Any = request.app.state.query_cache

    # ── Cache lookup ──────────────────────────────────────────────────────────
    cache_key = f"{q}|p={page}|ps={page_size}"
    cached = await cache.get(cache_key)
    if cached is not None:
        cached["_cache_hit"] = True
        return JSONResponse(content=cached)

    # ── Execute query ─────────────────────────────────────────────────────────
    response = await executor.search(
        q,
        doc_length_fetcher=_fetch_doc_lengths,
        doc_meta_fetcher=_fetch_doc_meta,
        page=page,
        page_size=page_size,
    )

    payload = {
        "query": q,
        "total_hits": response.total_hits,
        "page": response.page,
        "page_size": response.page_size,
        "query_time_ms": round(response.query_time_ms, 2),
        "_cache_hit": False,
        "results": [
            {
                "doc_id": r.doc_id,
                "title": r.title,
                "url": r.url,
                "snippet": r.snippet,
                "score": round(r.score, 4),
            }
            for r in response.results
        ],
    }

    # ── Cache result ──────────────────────────────────────────────────────────
    await cache.set(cache_key, payload)

    return JSONResponse(content=payload)
