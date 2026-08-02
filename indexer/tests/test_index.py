"""
tests.test_index
~~~~~~~~~~~~~~~~~
Integration tests for the inverted index pipeline:
postings accumulator → segment write → segment read → k-way merge.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from searchengine.index.postings import PostingEntry, PostingsAccumulator
from searchengine.index.segment import read_segment, write_segment
from searchengine.index.merger import merge_segments, load_dict
from searchengine.ranking.bm25 import BM25Scorer, CorpusStats


# ─── PostingsAccumulator ───────────────────────────────────────────────────────

class TestPostingsAccumulator:
    def test_add_and_count(self):
        acc = PostingsAccumulator()
        acc.add("python", 1, 3, [0, 5, 10])
        acc.add("python", 2, 1, [3])
        acc.add("java", 1, 2, [1, 8])
        assert acc.total_postings == 3

    def test_sorted_terms(self):
        acc = PostingsAccumulator()
        acc.add("zebra", 1, 1, [0])
        acc.add("apple", 2, 1, [0])
        acc.add("mango", 3, 1, [0])
        terms = [term for term, _ in acc.sorted_terms()]
        assert terms == sorted(terms)

    def test_entries_sorted_by_doc_id(self):
        acc = PostingsAccumulator()
        acc.add("python", 5, 1, [0])
        acc.add("python", 2, 1, [0])
        acc.add("python", 8, 1, [0])
        for _, entries in acc.sorted_terms():
            doc_ids = [e.doc_id for e in entries]
            assert doc_ids == sorted(doc_ids)

    def test_clear_resets(self):
        acc = PostingsAccumulator()
        acc.add("test", 1, 1, [0])
        acc.clear()
        assert acc.total_postings == 0
        assert acc.is_empty

    def test_add_doc_batch(self):
        acc = PostingsAccumulator()
        acc.add_doc(
            doc_id=42,
            term_freq={"python": 3, "search": 2},
            positions={"python": [0, 5, 10], "search": [2, 7]},
        )
        assert acc.total_postings == 2  # 2 unique terms


# ─── Segment write/read roundtrip ─────────────────────────────────────────────

class TestSegmentRoundtrip:
    def test_write_and_read_back(self, tmp_path: Path):
        acc = PostingsAccumulator()
        acc.add("algorithm", 1, 5, [0, 3, 7, 10, 15])
        acc.add("algorithm", 2, 2, [1, 4])
        acc.add("binary", 1, 1, [2])
        acc.add("binary", 3, 3, [0, 5, 9])

        seg_path = tmp_path / "test_seg.bin"
        n_terms = write_segment(seg_path, acc.sorted_terms())
        assert n_terms == 2  # "algorithm", "binary"

        entries = list(read_segment(seg_path))
        assert len(entries) == 2
        assert entries[0].term == "algorithm"
        assert entries[1].term == "binary"

        # Verify postings for "algorithm"
        algo_entry = entries[0]
        assert algo_entry.df == 2
        doc_ids = [p.doc_id for p in algo_entry.postings]
        assert 1 in doc_ids and 2 in doc_ids

        # Verify positions roundtrip
        p1 = next(p for p in algo_entry.postings if p.doc_id == 1)
        assert p1.positions == [0, 3, 7, 10, 15]
        assert p1.tf == 5

    def test_position_delta_coding(self, tmp_path: Path):
        """Positions must decode to the correct absolute values."""
        acc = PostingsAccumulator()
        positions = [100, 200, 350, 500]
        acc.add("term", 1, len(positions), positions)

        seg_path = tmp_path / "delta_test.bin"
        write_segment(seg_path, acc.sorted_terms())

        entries = list(read_segment(seg_path))
        assert entries[0].postings[0].positions == positions


# ─── K-way merge ──────────────────────────────────────────────────────────────

class TestMerge:
    def _build_segment(self, path: Path, data: dict[str, list[tuple[int, int, list[int]]]]) -> Path:
        """Helper: build a segment from {term: [(doc_id, tf, positions), ...]}."""
        acc = PostingsAccumulator()
        for term, postings in data.items():
            for doc_id, tf, positions in postings:
                acc.add(term, doc_id, tf, positions)
        write_segment(path, acc.sorted_terms())
        return path

    def test_merge_two_segments(self, tmp_path: Path):
        seg1 = self._build_segment(
            tmp_path / "seg1.bin",
            {"apple": [(1, 2, [0, 5]), (3, 1, [2])], "banana": [(2, 1, [0])]},
        )
        seg2 = self._build_segment(
            tmp_path / "seg2.bin",
            {"apple": [(4, 1, [1])], "cherry": [(5, 3, [0, 2, 4])]},
        )

        term_dict = merge_segments([seg1, seg2], tmp_path / "merged")

        # All 3 unique terms should be in the dict
        assert "apple" in term_dict
        assert "banana" in term_dict
        assert "cherry" in term_dict

        # "apple" should have df=3 (docs 1, 3, 4)
        apple_df, _ = term_dict["apple"]
        assert apple_df == 3

    def test_dict_bin_loadable(self, tmp_path: Path):
        seg = self._build_segment(
            tmp_path / "seg.bin",
            {"python": [(1, 2, [0, 3])], "java": [(2, 1, [0])]},
        )
        merge_segments([seg], tmp_path / "merged")
        loaded = load_dict(tmp_path / "merged" / "dict.bin")
        assert "python" in loaded
        assert "java" in loaded


# ─── BM25 Scorer ─────────────────────────────────────────────────────────────

class TestBM25:
    def setup_method(self):
        self.stats = CorpusStats(n_docs=1000, avgdl=100.0, total_tokens=100_000)
        self.scorer = BM25Scorer(self.stats)

    def test_idf_common_term_lower(self):
        # A term in 900/1000 docs should have lower IDF than one in 10 docs
        idf_common = self.scorer.idf(900)
        idf_rare = self.scorer.idf(10)
        assert idf_rare > idf_common

    def test_idf_always_positive(self):
        for df in [1, 10, 100, 500, 999, 1000]:
            assert self.scorer.idf(df) > 0

    def test_tf_saturation(self):
        """BM25 score should increase sublinearly as TF increases."""
        df = 50
        doc_length = 100
        scores = [self.scorer.score_term(tf, df, doc_length) for tf in [1, 2, 5, 10, 20, 50, 100]]
        # Check that increments diminish (saturation)
        diffs = [scores[i+1] - scores[i] for i in range(len(scores)-1)]
        assert all(d > 0 for d in diffs), "Scores should increase with TF"
        assert diffs[0] > diffs[-1], "Score increments should diminish (TF saturation)"

    def test_length_normalisation(self):
        """Shorter document with same TF should score higher."""
        df = 50
        score_short = self.scorer.score_term(5, df, 50)   # short doc
        score_long = self.scorer.score_term(5, df, 500)   # long doc
        assert score_short > score_long

    def test_zero_tf_returns_zero(self):
        score = self.scorer.score_document(
            ["python"], {"java": 3}, doc_length=100, term_df_map={"python": 50}
        )
        assert score == 0.0
