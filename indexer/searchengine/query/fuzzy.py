"""
searchengine.query.fuzzy
~~~~~~~~~~~~~~~~~~~~~~~~~
Fuzzy (typo-tolerant) query matching using a trigram index.

Algorithm overview
------------------
Two-phase approach:

Phase 1 — Trigram candidate retrieval (fast, high recall)
  * Extract character trigrams from the query term.
  * Look up which indexed terms share those trigrams (O(1) per trigram from
    the trigram index).
  * Candidates sharing ≥ threshold trigrams are likely within edit distance 1-2.

Phase 2 — Levenshtein verification (exact, lower recall)
  * For each candidate from Phase 1, compute the true edit distance.
  * Return candidates with edit_distance ≤ max_edits.

Why trigrams?
-------------
Levenshtein distance on the full vocabulary (500K terms) would be O(500K × L²)
per query — too slow.  Trigrams prune the candidate set to a few hundred
terms in O(1) lookup, then we run the O(L²) DP only on those.

Trigram Jaccard similarity is also used as a pre-filter:
    jaccard(A, B) = |trigrams(A) ∩ trigrams(B)| / |trigrams(A) ∪ trigrams(B)|

A pair is a candidate if jaccard ≥ 0.3 (heuristic; tune for precision/recall).

Trigram index
-------------
The trigram index is a dict: trigram → set of indexed terms.
It is built once after the main index is built (or loaded from disk).

Design decisions
----------------
* We build the trigram index in RAM.  For 500K terms with average 10 trigrams
  each, that is ~5M entries.  At ~100 bytes per entry → ~500 MB.  At 100×
  corpus (5M terms), switch to a disk-backed trigram index (e.g., SQLite FTS5
  or a custom inverted trigram file).
* Edit distance is computed with the standard Wagner-Fischer DP algorithm
  in pure Python.  For a 100× corpus, replace with rapidfuzz (C extension).

Scalability note (100× corpus)
--------------------------------
Phase 1 trigram lookup remains fast.  Phase 2 verification grows with
candidate set size but is bounded by the trigram filter's precision.
"""
from __future__ import annotations

from collections import defaultdict


def _trigrams(term: str) -> set[str]:
    """Return the set of character 3-grams for *term* (with boundary markers)."""
    padded = f"  {term}  "  # two-space padding for boundary trigrams
    return {padded[i:i+3] for i in range(len(padded) - 2)}


def build_trigram_index(terms: list[str]) -> dict[str, set[str]]:
    """Build a trigram → set-of-terms index from a vocabulary.

    Parameters
    ----------
    terms:
        All indexed terms (typically from ``IndexReader.all_terms()``).

    Returns
    -------
    dict[str, set[str]]
        ``trigram → {term1, term2, ...}``
    """
    index: dict[str, set[str]] = defaultdict(set)
    for term in terms:
        for tri in _trigrams(term):
            index[tri].add(term)
    return dict(index)


def levenshtein(a: str, b: str) -> int:
    """Compute the Levenshtein edit distance between strings *a* and *b*.

    Uses Wagner-Fischer DP with O(min(|a|, |b|)) space optimisation.
    """
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a  # ensure a is the longer string
    n, m = len(a), len(b)

    # dp[j] = edit distance between a[:i] and b[:j]
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            curr[j] = min(
                curr[j - 1] + 1,      # insertion
                prev[j] + 1,          # deletion
                prev[j - 1] + cost,   # substitution
            )
        prev = curr
    return prev[m]


def fuzzy_candidates(
    query_term: str,
    trigram_index: dict[str, set[str]],
    max_edits: int = 2,
    min_jaccard: float = 0.3,
) -> list[tuple[str, int]]:
    """Find indexed terms within *max_edits* of *query_term*.

    Parameters
    ----------
    query_term:
        Raw (unstemmed) query term to expand.
    trigram_index:
        Pre-built trigram → set-of-terms mapping.
    max_edits:
        Maximum allowed Levenshtein distance.
    min_jaccard:
        Minimum trigram Jaccard similarity for Phase 1 shortlisting.

    Returns
    -------
    list[tuple[str, int]]
        List of ``(indexed_term, edit_distance)`` pairs sorted by edit distance.
    """
    query_tris = _trigrams(query_term)

    # Phase 1: collect candidates from trigram index
    candidate_counts: dict[str, int] = defaultdict(int)
    for tri in query_tris:
        for term in trigram_index.get(tri, set()):
            candidate_counts[term] += 1

    # Filter by Jaccard ≥ min_jaccard
    shortlist: list[str] = []
    for term, shared in candidate_counts.items():
        term_tris = _trigrams(term)
        jaccard = shared / len(query_tris | term_tris)
        if jaccard >= min_jaccard:
            shortlist.append(term)

    # Phase 2: Levenshtein verification
    results: list[tuple[str, int]] = []
    for term in shortlist:
        dist = levenshtein(query_term, term)
        if dist <= max_edits:
            results.append((term, dist))

    results.sort(key=lambda x: x[1])  # best matches first
    return results
