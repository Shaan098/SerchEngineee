"""
searchengine.index.vbyte
~~~~~~~~~~~~~~~~~~~~~~~~~
Variable-length byte (VByte) encoder and decoder for integer sequences.

Theory
------
Standard inverted indexes store *delta-coded* doc IDs and positions.
Instead of absolute values, we store the difference from the previous value:

    [4, 7, 19, 31]  →  deltas: [4, 3, 12, 12]

Small deltas dominate real posting lists because:
- Corpus-wide doc IDs are nearly contiguous for common terms.
- Within a document, positions are small offsets.

VByte encoding uses the high bit of each byte as a "continuation" flag:
- 0xxxxxxx  →  final byte  (values 0–127 need only 1 byte)
- 1xxxxxxx  →  more bytes follow

Examples
--------
| Value  | Bytes          |
|--------|----------------|
| 0      | 0x00           |  1 byte
| 127    | 0x7F           |  1 byte
| 128    | 0x80 0x01      |  2 bytes
| 16383  | 0xFF 0x7F      |  2 bytes
| 16384  | 0x80 0x80 0x01 |  3 bytes

Vs fixed 4-byte ints: for typical posting list deltas (median ~10), VByte
achieves ~75% compression.  For 100M postings that is ~225 MB saved.

Design decisions
----------------
* Pure Python bytearray implementation — no numpy dependency here.  The
  bottleneck is disk I/O, not encoding CPU time.
* Both encode/decode are exposed as standalone functions (not methods) so
  they can be hot-spotted individually by profilers and replaced with a
  C extension later without API changes.

Scalability note (100× corpus)
--------------------------------
VByte is already used in production indexes (Lucene, Tantivy).  At 100×
corpus, consider switching the *very* high-frequency term postings to
PForDelta or Simple9/Simple16 for better compression on large gaps.
"""
from __future__ import annotations

import io
from typing import Iterable


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def encode_int(value: int, buf: bytearray) -> None:
    """Append the VByte encoding of *value* to *buf* in-place.

    Parameters
    ----------
    value:
        Non-negative integer to encode.
    buf:
        Target bytearray (modified in-place).
    """
    if value < 0:
        raise ValueError(f"VByte encodes non-negative integers; got {value}")
    while value > 0x7F:
        buf.append((value & 0x7F) | 0x80)
        value >>= 7
    buf.append(value)


def encode_deltas(values: list[int]) -> bytes:
    """Delta-encode and VByte-compress a sorted list of non-negative integers.

    The first value is stored as-is; subsequent values store the difference
    from the previous value.

    Parameters
    ----------
    values:
        Sorted (ascending) list of non-negative integers.

    Returns
    -------
    bytes
        Compressed byte string.
    """
    buf = bytearray()
    prev = 0
    for v in values:
        delta = v - prev
        encode_int(delta, buf)
        prev = v
    return bytes(buf)


def encode_raw(values: Iterable[int]) -> bytes:
    """VByte-encode a sequence of non-negative integers *without* delta coding.

    Used for term-frequency lists where values are not sorted.
    """
    buf = bytearray()
    for v in values:
        encode_int(v, buf)
    return bytes(buf)


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------

def decode_int(stream: io.RawIOBase | io.BufferedIOBase) -> int | None:
    """Read one VByte integer from *stream*.

    Returns ``None`` at EOF.  Raises ``ValueError`` on malformed data.
    """
    result = 0
    shift = 0
    while True:
        raw = stream.read(1)
        if not raw:
            return None  # clean EOF
        byte = raw[0]
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result
        shift += 7
        if shift > 63:  # sanity guard — no value should need > 9 bytes
            raise ValueError("Malformed VByte sequence: too many continuation bytes")


def decode_deltas(data: bytes, count: int) -> list[int]:
    """Decode *count* delta-coded VByte integers from *data*.

    Parameters
    ----------
    data:
        Raw bytes produced by :func:`encode_deltas`.
    count:
        Number of integers to decode (stored in the segment header so the
        decoder knows when to stop).

    Returns
    -------
    list[int]
        Reconstructed absolute values.
    """
    stream = io.BytesIO(data)
    result: list[int] = []
    prev = 0
    for _ in range(count):
        delta = decode_int(stream)
        if delta is None:
            raise ValueError(f"Unexpected EOF: expected {count} values, got {len(result)}")
        prev += delta
        result.append(prev)
    return result


def decode_raw(data: bytes, count: int) -> list[int]:
    """Decode *count* non-delta-coded VByte integers from *data*."""
    stream = io.BytesIO(data)
    result: list[int] = []
    for _ in range(count):
        v = decode_int(stream)
        if v is None:
            raise ValueError(f"Unexpected EOF: expected {count} values, got {len(result)}")
        result.append(v)
    return result
