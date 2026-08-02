"""
tests.test_vbyte
~~~~~~~~~~~~~~~~~
Unit tests for the VByte codec (encode/decode roundtrip and edge cases).
"""
from __future__ import annotations

import io
import pytest

from searchengine.index.vbyte import (
    decode_deltas,
    decode_int,
    decode_raw,
    encode_deltas,
    encode_int,
    encode_raw,
)


class TestEncodeInt:
    def test_zero(self):
        buf = bytearray()
        encode_int(0, buf)
        assert buf == bytearray([0x00])

    def test_single_byte_boundary(self):
        buf = bytearray()
        encode_int(127, buf)
        assert buf == bytearray([0x7F])

    def test_two_byte_start(self):
        buf = bytearray()
        encode_int(128, buf)
        # 128 = 0b10000000 → encoded as [0x80, 0x01]
        assert len(buf) == 2
        assert buf[0] == 0x80
        assert buf[1] == 0x01

    def test_large_value(self):
        buf = bytearray()
        encode_int(268_435_455, buf)  # 2^28 - 1 — fits in 4 bytes
        assert len(buf) == 4

    def test_negative_raises(self):
        buf = bytearray()
        with pytest.raises(ValueError):
            encode_int(-1, buf)


class TestDecodeInt:
    def test_roundtrip_single_byte(self):
        buf = bytearray()
        encode_int(42, buf)
        stream = io.BytesIO(bytes(buf))
        assert decode_int(stream) == 42

    def test_roundtrip_multi_byte(self):
        for value in [0, 1, 127, 128, 255, 16383, 16384, 2**20]:
            buf = bytearray()
            encode_int(value, buf)
            stream = io.BytesIO(bytes(buf))
            assert decode_int(stream) == value, f"Failed for {value}"

    def test_eof_returns_none(self):
        stream = io.BytesIO(b"")
        assert decode_int(stream) is None


class TestDeltaEncoding:
    def test_roundtrip_sorted_list(self):
        values = [4, 7, 19, 31, 100, 200, 1000]
        encoded = encode_deltas(values)
        decoded = decode_deltas(encoded, len(values))
        assert decoded == values

    def test_compression_ratio(self):
        # Small deltas should compress better than 4 bytes per int
        values = list(range(100))  # deltas of 1 each
        encoded = encode_deltas(values)
        # 100 values × 1 byte each = 100 bytes; 100 × 4 = 400 bytes uncompressed
        assert len(encoded) < 150  # VByte: 1 byte per delta-1

    def test_single_value(self):
        encoded = encode_deltas([42])
        assert decode_deltas(encoded, 1) == [42]

    def test_large_first_value(self):
        values = [100_000, 100_001, 200_000]
        encoded = encode_deltas(values)
        assert decode_deltas(encoded, 3) == values


class TestRawEncoding:
    def test_roundtrip(self):
        values = [5, 3, 10, 1, 1, 8]
        encoded = encode_raw(values)
        decoded = decode_raw(encoded, len(values))
        assert decoded == values
