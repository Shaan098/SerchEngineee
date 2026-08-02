"""
searchengine.query.executor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Query executor: takes a parsed QueryNode and returns ranked results.

Execution model
---------------
1. **Term expansion**: stems are applied to all TermNodes and FuzzyNodes.
   PhraseNodes get stemmed separately (per-token).

2. **Postings retrieval**: for each unique stemmed term, fetch the postings
   list from IndexReader.

3. **Candidate set construction**:
   - AND queries: intersect doc_id sets.
   - OR queries: union doc_id sets.
   - PHRASE queries: intersection + position verification.
   - NOT queries: subtract from the candidate set.

4. **BM25 scoring**: for each candidate document, compute BM25 score.

5. **Ranking + pagination**: sort by score descending, slice.

Document lengths
----------------
We need ``doc_length`` per document for BM25.  This is stored in PostgreSQL
(the ``doc_length`` column on the ``documents`` table).  At query time, we
batch-fetch lengths for the candidate doc_id set.

Design note: for a production system you'd maintain a doc_length array in
a memory-mapped file indexed by doc_id for O(1) lookup without a DB round
trip.  We start with the DB approach for simplicity and mark it as a known
optimisation opportunity.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from searchengine.index.reader import IndexReader
from searchengine.index.segment import SegmentPosting
from searchengine.pipeline import stem, stem_batch
from searchengine.query.fuzzy import fuzzy_candidates
from searchengine.query.parser import (
    AndNode,
    FuzzyNode,
    NotNode,
    OrNode,
    PhraseNode,
    QueryNode,
    QueryType,
    TermNode,
    parse,
)
from searchengine.query.phrase import phrase_candidate_docs, phrase_match_doc
from searchengine.ranking.bm25 import BM25Scorer, CorpusStats


@dataclass
class SearchResult:
    doc_id: int
    score: float
    title: str = ""
    url: str = ""
    snippet: str = ""


@dataclass
class SearchResponse:
    results: list[SearchResult]
    total_hits: int
    query_time_ms: float
    page: int
    page_size: int


class QueryExecutor:
    """Execute parsed queries against the index and return BM25-ranked results.

    Parameters
    ----------
    reader:
        Open :class:`~searchengine.index.reader.IndexReader`.
    scorer:
        Configured :class:`~searchengine.ranking.bm25.BM25Scorer`.
    trigram_index:
        Pre-built trigram index for fuzzy matching.  Pass ``None`` to disable
        fuzzy matching.
    """

    def __init__(
        self,
        reader: IndexReader,
        scorer: BM25Scorer,
        trigram_index: dict[str, set[str]] | None = None,
    ) -> None:
        self._reader = reader
        self._scorer = scorer
        self._trigram_index = trigram_index

    # ------------------------------------------------------------------
    # High-level entry point
    # ------------------------------------------------------------------

    def search(
        self,
        raw_query: str,
        *,
        doc_length_fetcher: Any,  # callable (doc_ids) → dict[int, int]
        doc_meta_fetcher: Any,    # callable (doc_ids) → dict[int, dict]
        page: int = 1,
        page_size: int = 10,
        phrase_boost: float = 2.0,
    ) -> SearchResponse:
        """Execute *raw_query* and return a :class:`SearchResponse`.

        Parameters
        ----------
        raw_query:
            User's query string (not yet parsed).
        doc_length_fetcher:
            Callable ``(list[int]) → dict[int, int]`` returning token
            lengths for the given doc_ids.
        doc_meta_fetcher:
            Callable ``(list[int]) → dict[int, dict]`` returning title,
            url, and raw_text for snippet generation.
        page:
            1-indexed result page number.
        page_size:
            Number of results per page.
        phrase_boost:
            Score multiplier for documents that match a phrase query.
        """
        t0 = time.perf_counter()

        node = parse(raw_query)
        candidates, postings_map, phrase_nodes = self._resolve_candidates(node)

        if not candidates:
            return SearchResponse(
                results=[],
                total_hits=0,
                query_time_ms=(time.perf_counter() - t0) * 1000,
                page=page,
                page_size=page_size,
            )

        candidate_list = list(candidates)

        # Fetch document lengths for BM25
        doc_lengths: dict[int, int] = doc_length_fetcher(candidate_list)

        # Compute BM25 scores
        stemmed_terms = self._all_stemmed_terms(node)
        term_df = {t: self._reader.df(t) for t in stemmed_terms}

        scored: list[tuple[float, int]] = []
        for doc_id in candidate_list:
            doc_length = doc_lengths.get(doc_id, 1)
            term_tf = {
                t: next(
                    (p.tf for p in postings_map.get(t, []) if p.doc_id == doc_id),
                    0,
                )
                for t in stemmed_terms
            }
            score = self._scorer.score_document(
                list(stemmed_terms), term_tf, doc_length, term_df
            )

            # Phrase boost
            for pnode in phrase_nodes:
                stems = stem_batch(pnode.tokens)
                if phrase_match_doc(pnode.tokens, postings_map, doc_id):
                    score *= phrase_boost
                    break

            scored.append((score, doc_id))

        scored.sort(key=lambda x: x[0], reverse=True)
        total_hits = len(scored)

        # Paginate
        start = (page - 1) * page_size
        page_scored = scored[start : start + page_size]
        page_doc_ids = [doc_id for _, doc_id in page_scored]

        # Fetch metadata for result page only
        meta: dict[int, dict] = doc_meta_fetcher(page_doc_ids)

        results = []
        for score, doc_id in page_scored:
            m = meta.get(doc_id, {})
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    score=score,
                    title=m.get("title", ""),
                    url=m.get("url", ""),
                    snippet=_generate_snippet(
                        m.get("raw_text", ""),
                        list(stemmed_terms),
                        max_chars=300,
                    ),
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        return SearchResponse(
            results=results,
            total_hits=total_hits,
            query_time_ms=elapsed_ms,
            page=page,
            page_size=page_size,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_candidates(
        self, node: QueryNode
    ) -> tuple[set[int], dict[str, list[SegmentPosting]], list[PhraseNode]]:
        """Recursively evaluate the QueryNode tree.

        Returns
        -------
        candidates : set[int]
            Doc IDs that match the query.
        postings_map : dict[str, list[SegmentPosting]]
            Cached postings lists (re-used for scoring).
        phrase_nodes : list[PhraseNode]
            Collected phrase nodes for position verification.
        """
        postings_cache: dict[str, list[SegmentPosting]] = {}
        phrase_nodes: list[PhraseNode] = []
        candidates = self._eval_node(node, postings_cache, phrase_nodes)
        return candidates, postings_cache, phrase_nodes

    def _eval_node(
        self,
        node: QueryNode,
        postings_cache: dict[str, list[SegmentPosting]],
        phrase_nodes: list[PhraseNode],
    ) -> set[int]:
        if isinstance(node, TermNode):
            stemmed = stem(node.value)
            return self._fetch_doc_ids(stemmed, postings_cache)

        if isinstance(node, PhraseNode):
            phrase_nodes.append(node)
            stems = stem_batch(node.tokens)
            # Candidate set = intersection of all stem postings
            for s in stems:
                self._fetch_doc_ids(s, postings_cache)
            return phrase_candidate_docs(stems, postings_cache)

        if isinstance(node, FuzzyNode):
            if self._trigram_index is None:
                return self._fetch_doc_ids(stem(node.value), postings_cache)
            candidates_terms = fuzzy_candidates(
                node.value, self._trigram_index, max_edits=node.max_edits
            )
            doc_ids: set[int] = set()
            for term, _ in candidates_terms[:20]:  # cap expansion to 20 terms
                doc_ids |= self._fetch_doc_ids(term, postings_cache)
            return doc_ids

        if isinstance(node, AndNode):
            sets = [self._eval_node(c, postings_cache, phrase_nodes) for c in node.children if not isinstance(c, NotNode)]
            result = sets[0] if sets else set()
            for s in sets[1:]:
                result &= s
            # Apply NOT filters
            for c in node.children:
                if isinstance(c, NotNode):
                    excluded = self._eval_node(c.child, postings_cache, phrase_nodes)
                    result -= excluded
            return result

        if isinstance(node, OrNode):
            result: set[int] = set()
            for c in node.children:
                result |= self._eval_node(c, postings_cache, phrase_nodes)
            return result

        if isinstance(node, NotNode):
            return self._eval_node(node.child, postings_cache, phrase_nodes)

        return set()

    def _fetch_doc_ids(
        self,
        stemmed_term: str,
        cache: dict[str, list[SegmentPosting]],
    ) -> set[int]:
        if stemmed_term not in cache:
            cache[stemmed_term] = self._reader.get_postings(stemmed_term)
        return {p.doc_id for p in cache[stemmed_term]}

    def _all_stemmed_terms(self, node: QueryNode) -> set[str]:
        """Collect all stemmed terms from a query tree (for BM25 scoring)."""
        result: set[str] = set()
        if isinstance(node, TermNode):
            result.add(stem(node.value))
        elif isinstance(node, PhraseNode):
            result.update(stem_batch(node.tokens))
        elif isinstance(node, FuzzyNode):
            result.add(stem(node.value))
        elif isinstance(node, (AndNode, OrNode)):
            for child in node.children:
                result |= self._all_stemmed_terms(child)
        elif isinstance(node, NotNode):
            pass  # NOT terms don't contribute to scoring
        return result


# ---------------------------------------------------------------------------
# Snippet extraction
# ---------------------------------------------------------------------------

def _generate_snippet(
    raw_text: str,
    query_terms: list[str],
    max_chars: int = 300,
) -> str:
    """Extract a relevant snippet from *raw_text* centred on a query term.

    Finds the first occurrence of any query term and returns a window of
    text around it.  Falls back to the first *max_chars* characters.
    """
    lower = raw_text.lower()
    best_pos = len(raw_text)  # default: beginning

    for term in query_terms:
        idx = lower.find(term)
        if idx != -1 and idx < best_pos:
            best_pos = idx

    if best_pos == len(raw_text):
        best_pos = 0

    start = max(0, best_pos - max_chars // 3)
    end = min(len(raw_text), start + max_chars)
    snippet = raw_text[start:end].strip()

    if start > 0:
        snippet = "…" + snippet
    if end < len(raw_text):
        snippet = snippet + "…"

    return snippet
