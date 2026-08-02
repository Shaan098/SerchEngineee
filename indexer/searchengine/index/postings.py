"""
searchengine.index.postings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Core data structures for the in-memory postings accumulator.

PostingEntry  — one doc's contribution to a term's postings list.
PostingsAccumulator — collects PostingEntries per term and flushes to disk.

SPIMI algorithm (Single-Pass In-Memory Indexing)
------------------------------------------------
Classic problem: building an inverted index for a multi-GB corpus in RAM.
Naive approach: one big dict mapping every term globally — runs out of RAM.

SPIMI solution:
1. Process documents sequentially.
2. Accumulate postings in an in-memory dict until a RAM limit is hit.
3. Sort the dict by term and *flush* it to a numbered segment file on disk.
4. Clear RAM and repeat.
5. After all documents, *merge* all segment files (k-way merge) into the
   final index.

This implementation tracks a simple postings count instead of actual RAM to
avoid the overhead of sys.getsizeof() on every append.  The
`segment_max_postings` config setting (default 2 000 000) gives ~600 MB
of in-memory postings before a flush, which is safe on an 8 GB machine.

Data format reference (for the on-disk segment writer)
------------------------------------------------------
Per-term postings list entry:
    [doc_id: int, tf: int, positions: list[int]]

Stored in binary segment as (see segment.py for exact layout):
    term_length (2B) | term (UTF-8) | df (4B) |
    for each posting: [doc_id delta-varint | tf varint | n_pos varint |
                       position deltas varint...]
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator


@dataclass(slots=True)
class PostingEntry:
    """A single document's contribution to a term's postings list."""

    doc_id: int
    tf: int                    # term frequency in this document
    positions: list[int]       # sorted original token positions


@dataclass
class PostingsAccumulator:
    """In-memory SPIMI accumulator for one index segment.

    Attributes
    ----------
    postings:
        ``term → list[PostingEntry]`` mapping.  Entries are appended in
        document-processing order (not sorted by doc_id — sorting happens
        at flush time).
    total_postings:
        Running count of individual (term, doc) pairs.  Used to decide
        when to flush.
    """

    postings: dict[str, list[PostingEntry]] = field(default_factory=dict)
    total_postings: int = 0

    def add(
        self,
        term: str,
        doc_id: int,
        tf: int,
        positions: list[int],
    ) -> None:
        """Add a (term, doc_id) posting.

        Parameters
        ----------
        term:
            Stemmed, normalised term string.
        doc_id:
            Document integer primary key.
        tf:
            Term frequency in the document.
        positions:
            Sorted list of original token positions for phrase search.
        """
        entry = PostingEntry(doc_id=doc_id, tf=tf, positions=positions)
        if term not in self.postings:
            self.postings[term] = []
        self.postings[term].append(entry)
        self.total_postings += 1

    def add_doc(self, doc_id: int, term_freq: dict[str, int], positions: dict[str, list[int]]) -> None:
        """Batch-add all terms from a single processed document.

        Parameters
        ----------
        doc_id:
            Document primary key.
        term_freq:
            ``term → frequency`` mapping from :class:`~searchengine.pipeline.preprocessor.ProcessedDoc`.
        positions:
            ``term → sorted position list`` from the same ProcessedDoc.
        """
        for term, tf in term_freq.items():
            pos = positions.get(term, [])
            self.add(term, doc_id, tf, pos)

    def sorted_terms(self) -> Iterator[tuple[str, list[PostingEntry]]]:
        """Yield ``(term, entries)`` pairs sorted lexicographically by term.

        Sorting is required for the k-way merge to work correctly.
        """
        for term in sorted(self.postings.keys()):
            # Sort entries within the list by doc_id (may be out of order if
            # documents were processed in non-monotonic ID order).
            yield term, sorted(self.postings[term], key=lambda e: e.doc_id)

    def clear(self) -> None:
        """Reset the accumulator after a flush."""
        self.postings.clear()
        self.total_postings = 0

    @property
    def is_empty(self) -> bool:
        return self.total_postings == 0
