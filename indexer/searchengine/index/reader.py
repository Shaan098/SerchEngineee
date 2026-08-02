"""
searchengine.index.reader
~~~~~~~~~~~~~~~~~~~~~~~~~~
Random-access reader for the final merged on-disk index.

Uses ``mmap`` for OS-level page caching so repeated reads of hot terms
(e.g. "python", "machine") are served from RAM without explicit buffering.

Design decisions
----------------
* We memory-map the entire merged.bin at open time.  mmap does *not* read
  the file into RAM — it maps virtual address space.  The OS page cache
  loads pages on demand and evicts them under memory pressure, giving us
  free caching without managing an LRU ourselves.
* The term dictionary (dict.bin) IS loaded fully into RAM at startup.
  For 500 000 terms at ~100 bytes each (term string + two ints) that is
  ~50 MB — acceptable.
* Postings decoding is lazy: we only decode the blob when the caller calls
  ``get_postings``.  The mmap read is essentially a memcpy from kernel page
  cache.

Scalability note (100× corpus)
--------------------------------
dict.bin at 100× grows to ~5 GB — too large for RAM.  Solutions:
1. Replace the in-memory dict with a disk-based hash map (e.g., gdbm, or a
   custom MPHF — Minimal Perfect Hash Function).
2. Or partition the index by first letter / hash bucket so each shard's
   dictionary fits in RAM.
"""
from __future__ import annotations

import mmap
import struct
from pathlib import Path

from searchengine.index.merger import load_dict
from searchengine.index.segment import SegmentPosting, _decode_postings_blob, _TERM_HEADER


class IndexReader:
    """Thread-safe (multiple readers, no writers) access to the merged index.

    Parameters
    ----------
    index_dir:
        Directory containing ``merged.bin``, ``dict.bin``, ``metadata.json``.
    """

    def __init__(self, index_dir: Path) -> None:
        self._index_dir = index_dir
        self._merged_path = index_dir / "merged.bin"
        self._dict_path = index_dir / "dict.bin"

        # Load term dictionary into RAM
        self._term_dict: dict[str, tuple[int, int]] = load_dict(self._dict_path)

        # Memory-map merged.bin
        self._fh = self._merged_path.open("rb")
        self._mm = mmap.mmap(self._fh.fileno(), length=0, access=mmap.ACCESS_READ)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def __contains__(self, term: str) -> bool:
        """Return True if *term* exists in the index."""
        return term in self._term_dict

    def df(self, term: str) -> int:
        """Document frequency of *term* (0 if not in index)."""
        entry = self._term_dict.get(term)
        return entry[0] if entry else 0

    def get_postings(self, term: str) -> list[SegmentPosting]:
        """Return the full postings list for *term*.

        Returns an empty list if the term is not in the index.

        Parameters
        ----------
        term:
            Stemmed, normalised query term.

        Returns
        -------
        list[SegmentPosting]
            List of postings sorted by doc_id.
        """
        entry = self._term_dict.get(term)
        if entry is None:
            return []

        df, byte_offset = entry
        header_size = _TERM_HEADER.size

        # Seek to the term block in the mmap
        mm = self._mm
        pos = byte_offset

        # Read and unpack the block header
        raw_header = mm[pos : pos + header_size]
        term_len, stored_df, blob_len = _TERM_HEADER.unpack(raw_header)
        pos += header_size + term_len  # skip term bytes (we already know the term)

        # Read the VByte blob
        blob = bytes(mm[pos : pos + blob_len])
        return _decode_postings_blob(blob, stored_df)

    def vocab_size(self) -> int:
        """Number of distinct terms in the index."""
        return len(self._term_dict)

    def all_terms(self) -> list[str]:
        """All indexed terms (sorted).  Used for fuzzy matching fallback."""
        return sorted(self._term_dict.keys())

    def close(self) -> None:
        """Release mmap and file handle."""
        self._mm.close()
        self._fh.close()

    # Context manager support
    def __enter__(self) -> "IndexReader":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
