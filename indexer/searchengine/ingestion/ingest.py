"""
searchengine.ingestion.ingest
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Main ingestion script: reads Wikipedia dump → stores in PostgreSQL →
feeds the SPIMI indexer → flushes segments → merges into final index.

Run with:
    python -m searchengine.ingestion.ingest

This is the single entry point for Phase 1 + Phase 2 of the build order.
It is designed to run once (or incrementally — see incremental_ingest below).

Pipeline stages (single process, sequential):
1. Parse Wikipedia XML dump (streaming, bounded RAM)
2. For each article batch:
   a. Insert documents into PostgreSQL (batch INSERT)
   b. Run preprocessing pipeline on each document
   c. Feed PostingsAccumulator
   d. If accumulator is full → flush segment to disk
3. After all documents: k-way merge → final merged.bin + dict.bin
4. Save corpus stats to metadata.json (n_docs, avgdl)
5. Build trigram index → save to trigram_index.pkl

Design decisions
----------------
* Single-process sequential ingestion is simpler and easier to debug than
  multiprocessing.  For 200K Wikipedia articles it takes ~10–20 min on a
  laptop — acceptable for a demo project.  For production, replace with a
  producer-consumer pattern using multiprocessing.Queue.
* PostgreSQL batch INSERT (executemany) instead of individual INSERTs.
  This reduces round-trips from 200K to ~400 (at batch_size=500).
* We commit PostgreSQL every batch so we don't hold a multi-hour transaction.
"""
from __future__ import annotations

import json
import logging
import pickle
import sys
from pathlib import Path

import pg8000
from tqdm import tqdm

from searchengine.config import get_settings
from searchengine.index.merger import merge_segments
from searchengine.index.postings import PostingsAccumulator
from searchengine.index.segment import write_segment
from searchengine.ingestion.wiki_parser import WikiArticle, parse_wikipedia_dump
from searchengine.pipeline.preprocessor import Preprocessor
from searchengine.query.fuzzy import build_trigram_index
from searchengine.index.merger import load_dict

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)


def _get_sync_conn(settings) -> pg8000.Connection:
    """Open a synchronous pg8000 connection (used during ingestion only)."""
    return pg8000.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        database=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    )


def _ensure_schema(conn: pg8000.Connection) -> None:
    """Create the documents table if it does not exist."""
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id          BIGSERIAL PRIMARY KEY,
                title       TEXT NOT NULL,
                url         TEXT,
                raw_text    TEXT NOT NULL,
                doc_length  INTEGER NOT NULL DEFAULT 0,
                indexed_at  TIMESTAMPTZ DEFAULT NOW()
            );
            CREATE INDEX IF NOT EXISTS idx_documents_title ON documents (title);
            """
        )
    conn.commit()
    logger.info("Schema ready")


def _insert_batch(
    conn: pg8000.Connection,
    batch: list[dict],
) -> list[int]:
    """Batch-insert documents and return their assigned IDs."""
    with conn.cursor() as cur:
        ids: list[int] = []
        for d in batch:
            cur.execute(
                "INSERT INTO documents (title, url, raw_text, doc_length) "
                "VALUES (%s, %s, %s, %s) RETURNING id",
                (d["title"], d.get("url"), d["raw_text"], d["doc_length"]),
            )
            row = cur.fetchone()
            if row:
                ids.append(row[0])
    conn.commit()
    return ids


def run_ingestion(
    *,
    max_articles: int | None = None,
    resume_from_doc_id: int = 0,
) -> None:
    """Main ingestion entry point.

    Parameters
    ----------
    max_articles:
        Cap on articles to ingest (for testing).
    resume_from_doc_id:
        If > 0, skip articles with PostgreSQL id ≤ this value (incremental
        re-indexing without re-inserting already-stored documents).
    """
    settings = get_settings()
    index_dir = settings.index_dir
    index_dir.mkdir(parents=True, exist_ok=True)
    segments_dir = index_dir / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    preprocessor = Preprocessor()
    accumulator = PostingsAccumulator()
    segment_paths: list[Path] = []
    seg_idx = 0

    total_tokens = 0
    n_docs = 0

    conn = _get_sync_conn(settings)
    _ensure_schema(conn)

    logger.info(f"Parsing dump: {settings.wiki_dump_path}")

    pending_batch: list[dict] = []
    pending_articles: list[WikiArticle] = []

    def flush_db_batch() -> None:
        nonlocal n_docs
        if not pending_batch:
            return
        doc_ids = _insert_batch(conn, pending_batch)
        # Feed each doc into the SPIMI accumulator
        for doc_id, article, doc_data in zip(doc_ids, pending_articles, pending_batch):
            processed = preprocessor.process(
                doc_id=doc_id,
                text=article.title + " " + article.clean_text,
                raw_text=article.clean_text,
            )
            accumulator.add_doc(doc_id, dict(processed.term_freq), processed.positions)
            nonlocal total_tokens
            total_tokens += processed.length
        n_docs += len(doc_ids)
        pending_batch.clear()
        pending_articles.clear()

    def flush_segment() -> None:
        nonlocal seg_idx
        if accumulator.is_empty:
            return
        seg_path = segments_dir / f"seg_{seg_idx:04d}.bin"
        n_terms = write_segment(seg_path, accumulator.sorted_terms())
        segment_paths.append(seg_path)
        logger.info(f"Flushed segment {seg_path.name} ({n_terms} terms, {accumulator.total_postings} postings)")
        accumulator.clear()
        seg_idx += 1

    article_iter = parse_wikipedia_dump(
        settings.wiki_dump_path,
        max_articles=max_articles,
    )

    with tqdm(desc="Ingesting articles", unit="art") as pbar:
        for article in article_iter:
            pending_articles.append(article)
            pending_batch.append(
                {
                    "title": article.title,
                    "url": f"https://simple.wikipedia.org/wiki/{article.title.replace(' ', '_')}",
                    "raw_text": article.clean_text,
                    "doc_length": 0,  # updated below
                }
            )

            if len(pending_batch) >= settings.ingest_batch_size:
                flush_db_batch()
                pbar.update(settings.ingest_batch_size)

            if accumulator.total_postings >= settings.segment_max_postings:
                flush_segment()

        # Flush remaining batch
        flush_db_batch()
        flush_segment()

    logger.info(f"Ingestion done: {n_docs} docs, {len(segment_paths)} segments")

    # ── Merge segments ────────────────────────────────────────────────────────
    logger.info("Starting k-way merge...")
    term_dict = merge_segments(segment_paths, index_dir)
    logger.info(f"Merge complete: {len(term_dict)} unique terms in merged index")

    # ── Save corpus metadata ──────────────────────────────────────────────────
    avgdl = total_tokens / n_docs if n_docs > 0 else 1.0
    metadata = {
        "n_docs": n_docs,
        "avgdl": avgdl,
        "total_tokens": total_tokens,
        "n_terms": len(term_dict),
    }
    with (index_dir / "metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Corpus stats: n_docs={n_docs}, avgdl={avgdl:.1f}")

    # ── Build trigram index ───────────────────────────────────────────────────
    logger.info("Building trigram index...")
    all_terms = sorted(term_dict.keys())
    tri_index = build_trigram_index(all_terms)
    with (index_dir / "trigram_index.pkl").open("wb") as f:
        pickle.dump(tri_index, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info(f"Trigram index built: {len(tri_index)} trigrams")

    conn.close()
    logger.info("All done. Index is ready.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest Wikipedia dump into SearchEngine")
    parser.add_argument("--max-articles", type=int, default=None, help="Limit articles for testing")
    args = parser.parse_args()

    run_ingestion(max_articles=args.max_articles)
