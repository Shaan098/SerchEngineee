"""
searchengine.index — on-disk inverted index building and reading.
"""
from searchengine.index.vbyte import encode_deltas, encode_int, encode_raw, decode_deltas, decode_int, decode_raw
from searchengine.index.postings import PostingEntry, PostingsAccumulator
from searchengine.index.segment import SegmentEntry, SegmentPosting, read_segment, write_segment
from searchengine.index.merger import merge_segments, load_dict
from searchengine.index.reader import IndexReader

__all__ = [
    "encode_deltas", "encode_int", "encode_raw",
    "decode_deltas", "decode_int", "decode_raw",
    "PostingEntry", "PostingsAccumulator",
    "SegmentEntry", "SegmentPosting", "read_segment", "write_segment",
    "merge_segments", "load_dict",
    "IndexReader",
]
