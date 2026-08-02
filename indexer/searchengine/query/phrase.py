"""
searchengine.query.phrase
~~~~~~~~~~~~~~~~~~~~~~~~~~
Phrase search using position lists from the inverted index.

Algorithm
---------
Given a phrase "machine learning":
1. Look up postings for stem("machine") and stem("learning").
2. Find documents that contain *both* terms (postings intersection).
3. For each candidate document, check whether any position p₁ ∈ positions[machine]
   and p₂ ∈ positions[learning] satisfy: p₂ - p₁ == expected_gap.

"Expected gap" accounts for stopwords between phrase tokens and the fact
that positions are *original* (pre-stopword-removal) positions.  For a
2-token phrase with no stopwords between them, expected_gap = 1.

For a 3-token phrase "state of the art":
  stems: [state, art]  (of, the are stopwords)
  expected_gap between state and art = 3  (positions differ by 3 in original)

Implementation
--------------
We use a two-pointer approach per document to find matching position pairs
in O(|positions_A| + |positions_B|) time.

Design decisions
----------------
* We allow a `gap_tolerance` of ±1 to handle edge cases where the document's
  tokenizer produces slightly different segmentation than the query tokenizer.
* Phrase match boosts the BM25 score by a fixed multiplier (default 2.0)
  rather than replacing it — keeping scores comparable with non-phrase results.

Scalability note (100× corpus)
--------------------------------
Position list intersection is O(n) per candidate document.  For very
high-frequency terms (df > 1M), consider a Galloping search (exponential
stride) which is O(log n) for the skipping step.
"""
from __future__ import annotations

from searchengine.index.segment import SegmentPosting
from searchengine.pipeline import stem_batch


def _check_positions_adjacent(
    pos_a: list[int],
    pos_b: list[int],
    expected_gap: int,
    tolerance: int = 1,
) -> bool:
    """Return True if any pair (a, b) satisfies |b - a - expected_gap| ≤ tolerance.

    Uses a two-pointer approach (O(n+m)).
    """
    i, j = 0, 0
    while i < len(pos_a) and j < len(pos_b):
        gap = pos_b[j] - pos_a[i]
        if abs(gap - expected_gap) <= tolerance:
            return True
        elif gap < expected_gap - tolerance:
            j += 1
        else:
            i += 1
    return False


def phrase_match_doc(
    phrase_tokens: list[str],
    postings_map: dict[str, list[SegmentPosting]],
    doc_id: int,
    gap_tolerance: int = 1,
) -> bool:
    """Return True if *doc_id* contains the phrase.

    Parameters
    ----------
    phrase_tokens:
        Raw (unstemmed) phrase tokens.
    postings_map:
        ``{stemmed_term: postings_list}`` from the index.
    doc_id:
        Document to check.
    gap_tolerance:
        Allow ±tolerance in position gap (handles stopword variability).

    Returns
    -------
    bool
    """
    stems = stem_batch(phrase_tokens)
    unique_stems = list(dict.fromkeys(stems))  # deduplicate preserving order

    # Build {stem: positions_in_this_doc} from the postings map
    doc_positions: dict[str, list[int]] = {}
    for stem in unique_stems:
        postings = postings_map.get(stem, [])
        for posting in postings:
            if posting.doc_id == doc_id:
                doc_positions[stem] = posting.positions
                break

    # Every phrase stem must appear in the document
    if len(doc_positions) < len(unique_stems):
        return False

    # Check consecutive stem pairs have the right positional gap
    for k in range(len(stems) - 1):
        stem_a = stems[k]
        stem_b = stems[k + 1]
        if stem_a == stem_b:
            continue  # repeated term — skip gap check

        # Expected gap = 1 if consecutive; bigger if there's a stopword between
        # We approximate expected_gap = 1 here; the query executor can compute
        # exact gaps by counting stopwords between phrase_tokens[k] and [k+1].
        expected_gap = 1

        pos_a = doc_positions.get(stem_a, [])
        pos_b = doc_positions.get(stem_b, [])
        if not _check_positions_adjacent(pos_a, pos_b, expected_gap, gap_tolerance):
            return False

    return True


def phrase_candidate_docs(
    phrase_stems: list[str],
    postings_map: dict[str, list[SegmentPosting]],
) -> set[int]:
    """Return the set of doc_ids that contain *all* phrase stems.

    This is a postings intersection — the starting candidate set before
    position-based verification.
    """
    if not phrase_stems:
        return set()

    # Start with the smallest postings list (reduces intersection cost)
    sorted_stems = sorted(
        phrase_stems,
        key=lambda s: len(postings_map.get(s, [])),
    )

    candidate_ids = {p.doc_id for p in postings_map.get(sorted_stems[0], [])}
    for stem in sorted_stems[1:]:
        stem_ids = {p.doc_id for p in postings_map.get(stem, [])}
        candidate_ids &= stem_ids
        if not candidate_ids:
            break

    return candidate_ids
