"""
searchengine.api.routes.suggest
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
/suggest route — prefix-based autocomplete suggestions.

Returns up to 5 terms from the index vocabulary that start with the query
prefix.  This is a simple prefix scan on the sorted term list — fast because
the term list is loaded in RAM.

For a production system with a 100× corpus, replace with a Trie stored in
Redis or a prefix hash-map pre-computed at index build time.
"""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse

router = APIRouter(tags=["suggest"])


@router.get("")
async def suggest(
    request: Request,
    q: Annotated[str, Query(min_length=1, max_length=100)],
    limit: Annotated[int, Query(ge=1, le=20)] = 5,
) -> JSONResponse:
    """Return vocabulary terms that start with the prefix *q*."""
    reader = request.app.state.reader
    prefix = q.lower().strip()
    # Binary search into the sorted term list for the prefix start
    all_terms = reader.all_terms()  # already sorted; cached in reader
    results = [t for t in all_terms if t.startswith(prefix)][:limit]
    return JSONResponse(content={"suggestions": results})
