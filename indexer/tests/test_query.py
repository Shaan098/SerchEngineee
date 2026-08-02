"""
tests.test_query
~~~~~~~~~~~~~~~~~
Unit tests for query parsing, phrase search, and fuzzy matching.
"""
from __future__ import annotations

import pytest

from searchengine.query.parser import (
    AndNode,
    FuzzyNode,
    NotNode,
    OrNode,
    PhraseNode,
    TermNode,
    parse,
)
from searchengine.query.fuzzy import (
    _trigrams,
    build_trigram_index,
    fuzzy_candidates,
    levenshtein,
)
from searchengine.query.phrase import _check_positions_adjacent, phrase_candidate_docs


# ─── Query Parser ────────────────────────────────────────────────────────────

class TestQueryParser:
    def test_single_term(self):
        node = parse("python")
        assert isinstance(node, TermNode)
        assert node.value == "python"

    def test_multi_term_and(self):
        node = parse("python tutorial")
        assert isinstance(node, AndNode)
        assert len(node.children) == 2

    def test_phrase(self):
        node = parse('"machine learning"')
        assert isinstance(node, PhraseNode)
        assert node.tokens == ["machine", "learning"]

    def test_or_query(self):
        node = parse("python OR java")
        assert isinstance(node, OrNode)

    def test_fuzzy_query(self):
        node = parse("machien~2")
        assert isinstance(node, FuzzyNode)
        assert node.value == "machien"
        assert node.max_edits == 2

    def test_not_query(self):
        node = parse("python -java tutorial")
        # Should have a NotNode for java
        assert isinstance(node, AndNode)
        not_nodes = [c for c in node.children if isinstance(c, NotNode)]
        assert len(not_nodes) == 1

    def test_empty_query_raises(self):
        with pytest.raises(ValueError):
            parse("")

    def test_phrase_multiple_words(self):
        node = parse('"state of the art"')
        assert isinstance(node, PhraseNode)
        assert len(node.tokens) == 4


# ─── Phrase Search ────────────────────────────────────────────────────────────

class TestPhraseSearch:
    def test_adjacent_positions(self):
        # positions [1, 5] and [2, 6] — gap 1 at positions (1,2) and (5,6)
        assert _check_positions_adjacent([1, 5], [2, 6], expected_gap=1)

    def test_non_adjacent(self):
        # No pair has gap 1
        assert not _check_positions_adjacent([1, 5], [10, 20], expected_gap=1)

    def test_tolerance(self):
        # Gap of 2 with tolerance 1: should still match
        assert _check_positions_adjacent([0], [2], expected_gap=1, tolerance=1)

    def test_phrase_candidate_docs(self):
        from searchengine.index.segment import SegmentPosting
        postings_map = {
            "machin": [
                SegmentPosting(doc_id=1, tf=2, positions=[0, 5]),
                SegmentPosting(doc_id=2, tf=1, positions=[3]),
            ],
            "learn": [
                SegmentPosting(doc_id=1, tf=1, positions=[6]),
                SegmentPosting(doc_id=3, tf=2, positions=[0, 4]),
            ],
        }
        candidates = phrase_candidate_docs(["machin", "learn"], postings_map)
        # Only doc 1 has both terms
        assert candidates == {1}


# ─── Fuzzy Matching ───────────────────────────────────────────────────────────

class TestLevenshtein:
    def test_identical(self):
        assert levenshtein("python", "python") == 0

    def test_one_insertion(self):
        assert levenshtein("python", "pytho") == 1

    def test_one_substitution(self):
        assert levenshtein("python", "pythom") == 1

    def test_two_edits(self):
        assert levenshtein("machine", "machien") == 2

    def test_empty_string(self):
        assert levenshtein("", "python") == 6
        assert levenshtein("python", "") == 6

    def test_symmetry(self):
        assert levenshtein("abc", "def") == levenshtein("def", "abc")


class TestTrigrams:
    def test_basic_trigrams(self):
        tris = _trigrams("cat")
        # Should include boundary trigrams
        assert any("c" in t for t in tris)

    def test_different_lengths(self):
        short = _trigrams("ab")
        long = _trigrams("algorithm")
        assert len(long) > len(short)


class TestFuzzyIndex:
    def test_find_close_match(self):
        terms = ["python", "java", "javascript", "machine", "learning"]
        tri_index = build_trigram_index(terms)

        # "pyhton" is 2 edits from "python"
        candidates = fuzzy_candidates("pyhton", tri_index, max_edits=2)
        matched_terms = [t for t, _ in candidates]
        assert "python" in matched_terms

    def test_no_match_very_different(self):
        terms = ["python", "java"]
        tri_index = build_trigram_index(terms)
        # "xyz" is very different from both
        candidates = fuzzy_candidates("xyz", tri_index, max_edits=1)
        assert len(candidates) == 0

    def test_sorted_by_edit_distance(self):
        terms = ["python", "pyth", "pytho", "pyt"]
        tri_index = build_trigram_index(terms)
        candidates = fuzzy_candidates("python", tri_index, max_edits=3)
        if len(candidates) >= 2:
            dists = [d for _, d in candidates]
            assert dists == sorted(dists)
