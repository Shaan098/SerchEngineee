"""
searchengine.index.segment
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Binary segment file I/O — the on-disk format for a single SPIMI segment.

Binary layout (one segment file)
---------------------------------
Each segment is a sequence of *term blocks* written in sorted term order.

Term block layout:
┌────────────────────────────────────────────────────┐
│ term_len   : uint16  (2 bytes)  — length of term UTF-8 bytes
│ term       : bytes   (term_len bytes)
│ df         : uint32  (4 bytes)  — document frequency (# docs containing term)
│ postings_blob_len : uint32 (4 bytes) — byte length of the VByte blob below
├────────────────────────────────────────────────────┤
│ POSTINGS BLOB  (VByte compressed)                  │
│   For each of the `df` postings:                   │
│     doc_id_delta : VByte  (delta from previous doc_id, first is absolute)
│     tf           : VByte  (raw, not delta)
│     n_positions  : VByte  (number of positions)
│     pos_0_delta  : VByte  (first position, absolute)
│     pos_1_delta  : VByte  (delta from pos_0)
│     ...                                            │
└────────────────────────────────────────────────────┘

Reading is O(df) per term — we decompress on access, not at open time.
The caller (merger / query engine) reads only the terms it needs.

Design decisions
----------------
* Fixed-size header fields (uint16, uint32) use big-endian byte order for
  portability.  Struct format string: '!HII' (2 + 4 + 4 = 10 bytes).
* VByte blob for the postings: positions within a document are also delta-
  coded relative to the *previous position in that document* (not globally).
  This means position deltas are typically < 20, encoding in 1 byte each.
* No term-level index within the segment file itself — terms are read
  sequentially during the k-way merge.  The global dict.bin is built by
  the merger and enables random access in the final merged index.

Scalability note (100× corpus)
--------------------------------
At 100× corpus, individual segment files may exceed 1 GB.  Switch to a
block-based format (e.g., 64 KB blocks with a per-block offset table) so
the OS page cache is more efficient.  Also consider adding LZ4 block
compression on top of VByte for cold storage.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from searchengine.index.postings import PostingEntry
from searchengine.index.vbyte import decode_int, encode_int, encode_raw

# Header for each term block: term_len(H=uint16) | df(I=uint32) | blob_len(I=uint32)
_TERM_HEADER = struct.Struct("!HII")  # 10 bytes


# ---------------------------------------------------------------------------
# Writing a segment
# ---------------------------------------------------------------------------

def write_segment(path: Path, sorted_terms: Iterator[tuple[str, list[PostingEntry]]]) -> int:
    """Serialise sorted postings to *path*.

    Parameters
    ----------
    path:
        Target file path (created / overwritten).
    sorted_terms:
        Iterator of ``(term, postings_list)`` pairs in **lexicographic order**.
        Postings within each list must be sorted by ``doc_id``.

    Returns
    -------
    int
        Number of distinct terms written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    n_terms = 0

    with path.open("wb") as fh:
        for term, entries in sorted_terms:
            term_bytes = term.encode("utf-8")
            blob = _encode_postings_blob(entries)
            header = _TERM_HEADER.pack(len(term_bytes), len(entries), len(blob))
            fh.write(header)
            fh.write(term_bytes)
            fh.write(blob)
            n_terms += 1

    return n_terms


def _encode_postings_blob(entries: list[PostingEntry]) -> bytes:
    """Encode a list of PostingEntry objects into a VByte byte string."""
    buf = bytearray()
    prev_doc_id = 0

    for entry in entries:
        # doc_id: delta from previous
        doc_delta = entry.doc_id - prev_doc_id
        encode_int(doc_delta, buf)
        prev_doc_id = entry.doc_id

        # tf: raw (not delta-coded — tf values are not monotonic)
        encode_int(entry.tf, buf)

        # positions: count + delta-coded values
        encode_int(len(entry.positions), buf)
        prev_pos = 0
        for pos in entry.positions:
            encode_int(pos - prev_pos, buf)
            prev_pos = pos

    return bytes(buf)


# ---------------------------------------------------------------------------
# Reading a segment
# ---------------------------------------------------------------------------

@dataclass(slots=True, frozen=True)
class SegmentPosting:
    """Decoded posting entry as read from disk."""

    doc_id: int
    tf: int
    positions: list[int]


@dataclass(slots=True)
class SegmentEntry:
    """One term's decoded data as read from a segment."""

    term: str
    df: int
    postings: list[SegmentPosting]


def read_segment(path: Path) -> Iterator[SegmentEntry]:
    """Yield :class:`SegmentEntry` objects from *path* in term order.

    This is a streaming read — only one term block is in memory at a time.
    Suitable for use in the k-way merge without buffering the whole file.
    """
    with path.open("rb") as fh:
        header_size = _TERM_HEADER.size

        while True:
            raw_header = fh.read(header_size)
            if not raw_header:
                break  # EOF
            if len(raw_header) < header_size:
                raise IOError(f"Truncated segment file: {path}")

            term_len, df, blob_len = _TERM_HEADER.unpack(raw_header)
            term = fh.read(term_len).decode("utf-8")
            blob = fh.read(blob_len)

            postings = _decode_postings_blob(blob, df)
            yield SegmentEntry(term=term, df=df, postings=postings)


def _decode_postings_blob(blob: bytes, df: int) -> list[SegmentPosting]:
    """Decode VByte blob into a list of SegmentPosting."""
    import io
    stream = io.BytesIO(blob)
    result: list[SegmentPosting] = []
    prev_doc_id = 0

    for _ in range(df):
        doc_delta = decode_int(stream)
        if doc_delta is None:
            raise ValueError("Unexpected EOF in postings blob")
        doc_id = prev_doc_id + doc_delta
        prev_doc_id = doc_id

        tf_val = decode_int(stream)
        if tf_val is None:
            raise ValueError("Unexpected EOF reading tf")

        n_pos = decode_int(stream)
        if n_pos is None:
            raise ValueError("Unexpected EOF reading n_pos")

        positions: list[int] = []
        prev_pos = 0
        for _ in range(n_pos):
            pd = decode_int(stream)
            if pd is None:
                raise ValueError("Unexpected EOF reading position")
            prev_pos += pd
            positions.append(prev_pos)

        result.append(SegmentPosting(doc_id=doc_id, tf=tf_val, positions=positions))

    return result
