"""
searchengine.api.main
~~~~~~~~~~~~~~~~~~~~~~
Flask application — entry point for the search API.
"""
from __future__ import annotations

import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request
from sqlalchemy import select

from searchengine.api.cache import QueryCache, get_redis_client
from searchengine.config import get_settings
from searchengine.db.session import get_session
from searchengine.db.models import Document
from searchengine.index.reader import IndexReader
from searchengine.query.executor import QueryExecutor
from searchengine.ranking.bm25 import BM25Scorer, CorpusStats

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, stream=sys.stdout)

settings = get_settings()

app = Flask(__name__)

# CORS setup
@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response


# Load resources
index_dir = settings.index_dir
meta_path = index_dir / "metadata.json"
if not meta_path.exists():
    # Allow starting up in dev/tests if index hasn't been built yet
    meta = {"n_docs": 0, "avgdl": 1.0, "total_tokens": 0}
else:
    with meta_path.open() as f:
        meta = json.load(f)

corpus_stats = CorpusStats(
    n_docs=meta["n_docs"],
    avgdl=meta["avgdl"],
    total_tokens=meta["total_tokens"],
)

# Initialize components
if meta_path.exists():
    reader = IndexReader(index_dir)
    scorer = BM25Scorer(corpus_stats, k1=settings.bm25_k1, b=settings.bm25_b)
    
    tri_path = index_dir / "trigram_index.pkl"
    trigram_index = None
    if tri_path.exists():
        with tri_path.open("rb") as f:
            trigram_index = pickle.load(f)

    # Redis Client
    try:
        redis_client = get_redis_client()
        query_cache = QueryCache(redis_client)
    except Exception as e:
        logger.warning(f"Failed to connect to Redis: {e}")
        query_cache = None

    executor = QueryExecutor(reader, scorer, trigram_index)
else:
    reader = None
    scorer = None
    query_cache = None
    executor = None


def _fetch_doc_lengths(doc_ids: list[int]) -> dict[int, int]:
    """Fetch doc_length for each doc_id from PostgreSQL."""
    if not doc_ids:
        return {}
    with get_session() as session:
        result = session.execute(
            select(Document.id, Document.doc_length).where(Document.id.in_(doc_ids))
        )
        return {row.id: row.doc_length for row in result}


def _fetch_doc_meta(doc_ids: list[int]) -> dict[int, dict]:
    """Fetch title, url, raw_text for a list of doc_ids."""
    if not doc_ids:
        return {}
    with get_session() as session:
        result = session.execute(
            select(Document.id, Document.title, Document.url, Document.raw_text)
            .where(Document.id.in_(doc_ids))
        )
        return {
            row.id: {"title": row.title, "url": row.url, "raw_text": row.raw_text}
            for row in result
        }


@app.route("/search", methods=["GET"])
def search():
    """Execute a search query and return ranked results."""
    q = request.args.get("q", "").strip()
    if not q:
        return jsonify({"error": "Empty query"}), 400

    try:
        page = int(request.args.get("page", 1))
        page_size = int(request.args.get("page_size", 10))
    except ValueError:
        return jsonify({"error": "Invalid pagination params"}), 400

    if executor is None:
        return jsonify({"error": "Index not initialized"}), 500

    # ── Cache lookup ──────────────────────────────────────────────────────────
    cache_key = f"{q}|p={page}|ps={page_size}"
    if query_cache is not None:
        try:
            cached = query_cache.get(cache_key)
            if cached is not None:
                cached["_cache_hit"] = True
                return jsonify(cached)
        except Exception as e:
            logger.warning(f"Cache get failed: {e}")

    # ── Execute query ─────────────────────────────────────────────────────────
    response = executor.search(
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
    if query_cache is not None:
        try:
            query_cache.set(cache_key, payload)
        except Exception as e:
            logger.warning(f"Cache set failed: {e}")

    return jsonify(payload)


@app.route("/suggest", methods=["GET"])
def suggest():
    """Return vocabulary terms that start with the prefix."""
    q = request.args.get("q", "").lower().strip()
    if not q:
        return jsonify({"suggestions": []})

    try:
        limit = int(request.args.get("limit", 5))
    except ValueError:
        limit = 5

    if reader is None:
        return jsonify({"suggestions": []})

    all_terms = reader.all_terms()
    # Find matching terms
    results = [t for t in all_terms if t.startswith(q)][:limit]
    return jsonify({"suggestions": results})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "vocab_size": reader.vocab_size() if reader else 0,
        "n_docs": corpus_stats.n_docs,
    })


if __name__ == "__main__":
    app.run(
        host=settings.api_host,
        port=settings.api_port,
        debug=False,
    )
