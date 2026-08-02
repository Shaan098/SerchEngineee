"""
searchengine.index.merger
~~~~~~~~~~~~~~~~~~~~~~~~~~
K-way merge of sorted SPIMI segments into the final on-disk index.

Algorithm
---------
Given K segment files (each with terms in sorted order), the merger produces:
1. A single merged segment file (merged.bin) with all terms and unified
   postings lists.
2. A term dictionary file (dict.bin) for O(log N) term lookup.

The merge uses Python's ``heapq.merge`` which internally does a tournament
tree — O(N log K) total comparisons for N total terms across K segments.

Handling duplicate terms across segments
-----------------------------------------
The same term may appear in multiple segments (because a term appears in
many documents, and we flushed multiple segments during ingestion).  When
the merger encounters the same term from multiple segments, it *merges* the
postings lists by concatenating them in doc_id order (they are already
sorted within each segment).

This gives us a globally sorted, globally unique term list in the final
merged.bin.

dict.bin format
---------------
The dictionary is an array of fixed-size records written in term-sorted
order, enabling binary search:

    ┌──────────────────────────────────────────────────┐
    │ For each term (sorted):                          │
    │   term_len   : uint16  (2 bytes)                 │
    │   term       : bytes   (term_len bytes, UTF-8)   │
    │   df         : uint32  (4 bytes)                 │
    │   byte_offset: uint64  (8 bytes) — position in   │
    │                merged.bin where this term's block │
    │                starts                            │
    └──────────────────────────────────────────────────┘

Because terms vary in length, dict.bin is not directly binary-searchable
by index.  We load it into a Python dict at query startup (RAM cost is
modest: ~100 bytes/term × 500 000 terms ≈ 50 MB).

For a 100× corpus this should be switched to a disk-based B-tree or
a memory-mapped sorted array with an auxiliary offset table.

Design decisions
----------------
* We use ``heapq.merge`` rather than a manual priority queue because its
  C-level implementation is faster for K ≤ 100 segments.
* Segments are read as streaming iterators so only one term block per
  segment is in RAM at any time.
"""
from __future__ import annotations

import heapq
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from searchengine.index.segment import (
    SegmentEntry,
    SegmentPosting,
    read_segment,
    write_segment,
)
from searchengine.index.postings import PostingEntry

# dict.bin per-entry header: term_len(H) | df(I) | byte_offset(Q)
_DICT_ENTRY_HEADER = struct.Struct("!HIQ")  # 2+4+8 = 14 bytes


# ---------------------------------------------------------------------------
# Merge helpers
# ---------------------------------------------------------------------------

def _segment_iterator_with_key(
    seg_path: Path,
) -> Iterator[tuple[str, SegmentEntry]]:
    """Yield ``(term, entry)`` pairs from a segment (for heapq.merge key)."""
    for entry in read_segment(seg_path):
        yield (entry.term, entry)


def _merge_postings(
    lists: list[list[SegmentPosting]],
) -> list[SegmentPosting]:
    """Merge multiple SegmentPosting lists into one sorted by doc_id."""
    merged: list[SegmentPosting] = []
    for lst in lists:
        merged.extend(lst)
    # Sort by doc_id — they may already be sorted across segments if documents
    # were ingested in monotonic order, but we sort defensively.
    merged.sort(key=lambda p: p.doc_id)
    return merged


# ---------------------------------------------------------------------------
# Main merge function
# ---------------------------------------------------------------------------

def merge_segments(
    segment_paths: list[Path],
    output_dir: Path,
) -> dict[str, tuple[int, int]]:  # term → (df, byte_offset)
    """Merge all *segment_paths* into one ``merged.bin`` + ``dict.bin``.

    Parameters
    ----------
    segment_paths:
        Paths to the individual segment files in any order.
    output_dir:
        Directory to write ``merged.bin`` and ``dict.bin``.

    Returns
    -------
    dict[str, tuple[int, int]]
        In-memory term dictionary: ``term → (df, byte_offset_in_merged_bin)``.
        The caller should persist this as ``dict.bin`` (we do so internally)
        and keep it in RAM for the query engine.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    merged_path = output_dir / "merged.bin"
    dict_path = output_dir / "dict.bin"

    # Open all segment iterators and merge them by term (lexicographic order).
    # heapq.merge yields items in sorted order when each input is sorted.
    iters = [_segment_iterator_with_key(p) for p in segment_paths]
    merged_stream = heapq.merge(*iters, key=lambda x: x[0])

    term_dict: dict[str, tuple[int, int]] = {}  # term → (df, offset)

    with merged_path.open("wb") as fh_merged, dict_path.open("wb") as fh_dict:
        byte_offset = 0
        current_term: str | None = None
        accumulated_postings: list[list[SegmentPosting]] = []

        def flush_current() -> None:
            nonlocal byte_offset, current_term, accumulated_postings
            if current_term is None:
                return
            merged_postings = _merge_postings(accumulated_postings)
            df = len(merged_postings)

            # Convert SegmentPosting → PostingEntry for the segment writer
            posting_entries = [
                PostingEntry(doc_id=p.doc_id, tf=p.tf, positions=p.positions)
                for p in merged_postings
            ]

            # Write term block to merged.bin using the segment module's encoder
            from searchengine.index.segment import _encode_postings_blob, _TERM_HEADER
            term_bytes = current_term.encode("utf-8")
            blob = _encode_postings_blob(posting_entries)
            header = _TERM_HEADER.pack(len(term_bytes), df, len(blob))
            fh_merged.write(header)
            fh_merged.write(term_bytes)
            fh_merged.write(blob)

            # Write dict.bin entry
            term_bytes_dict = current_term.encode("utf-8")
            dict_header = _DICT_ENTRY_HEADER.pack(
                len(term_bytes_dict), df, byte_offset
            )
            fh_dict.write(dict_header)
            fh_dict.write(term_bytes_dict)

            # Record in-memory dict
            term_dict[current_term] = (df, byte_offset)

            # Advance offset: header (10B) + term + blob
            byte_offset += _TERM_HEADER.size + len(term_bytes) + len(blob)

            accumulated_postings = []

        for term, entry in merged_stream:
            if term != current_term:
                flush_current()
                current_term = term
                accumulated_postings = []
            accumulated_postings.append(entry.postings)

        flush_current()  # flush the last term

    return term_dict


# ---------------------------------------------------------------------------
# Dictionary loader (used by query engine at startup)
# ---------------------------------------------------------------------------

def load_dict(dict_path: Path) -> dict[str, tuple[int, int]]:
    """Load ``dict.bin`` into a Python dict.

    Returns
    -------
    dict[str, tuple[int, int]]
        ``term → (df, byte_offset_in_merged_bin)``
    """
    term_dict: dict[str, tuple[int, int]] = {}
    header_size = _DICT_ENTRY_HEADER.size

    with dict_path.open("rb") as fh:
        while True:
            raw = fh.read(header_size)
            if not raw:
                break
            term_len, df, offset = _DICT_ENTRY_HEADER.unpack(raw)
            term = fh.read(term_len).decode("utf-8")
            term_dict[term] = (df, offset)

    return term_dict
