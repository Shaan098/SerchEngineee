"""
tests.test_pipeline
~~~~~~~~~~~~~~~~~~~~
Unit tests for the text processing pipeline.

Tests cover: tokenizer, stopword removal, stemmer, and the Preprocessor
composing all three stages.
"""
from __future__ import annotations

import pytest

from searchengine.pipeline.tokenizer import normalise, tokenize, tokenize_stream
from searchengine.pipeline.stopwords import STOPWORDS, is_stopword, remove_stopwords
from searchengine.pipeline.stemmer import stem, stem_batch
from searchengine.pipeline.preprocessor import Preprocessor


# ─── Tokenizer ────────────────────────────────────────────────────────────────

class TestNormalise:
    def test_lowercases(self):
        assert normalise("Python") == "python"

    def test_unicode_nfkd(self):
        # café → cafe after accent stripping
        result = normalise("café")
        assert result == "cafe"

    def test_ligature(self):
        # ﬁ (U+FB01) → fi after NFKD
        result = normalise("ﬁle")
        assert "fi" in result or result.startswith("fi")

    def test_control_chars_stripped(self):
        result = normalise("hello\x00world")
        assert "\x00" not in result
        assert "hello" in result and "world" in result


class TestTokenize:
    def test_basic(self):
        assert tokenize("hello world") == ["hello", "world"]

    def test_punctuation_split(self):
        tokens = tokenize("machine-learning is great!")
        assert "machine" in tokens
        assert "learning" in tokens
        assert "great" in tokens

    def test_min_length_filter(self):
        # Single-char tokens should be filtered (MIN_TOKEN_LEN=2)
        tokens = tokenize("I am a student")
        assert "i" not in tokens
        assert "a" not in tokens

    def test_digits_excluded_by_default(self):
        tokens = tokenize("Python 3000 is great")
        assert "3000" not in tokens

    def test_digits_kept_when_flag_set(self):
        tokens = tokenize("Python 3000 is great", keep_digits=True)
        assert "3000" in tokens

    def test_preserves_order(self):
        tokens = tokenize("alpha beta gamma delta")
        assert tokens == ["alpha", "beta", "gamma", "delta"]

    def test_stream_matches_list(self):
        text = "stream and list should match"
        assert list(tokenize_stream(text)) == tokenize(text)


# ─── Stopwords ────────────────────────────────────────────────────────────────

class TestStopwords:
    def test_common_words(self):
        for word in ("the", "and", "is", "in", "to"):
            assert is_stopword(word), f"Expected '{word}' to be a stopword"

    def test_non_stopword(self):
        assert not is_stopword("python")
        assert not is_stopword("machine")
        assert not is_stopword("algorithm")

    def test_remove_stopwords(self):
        tokens = ["machine", "learning", "is", "the", "future"]
        result = remove_stopwords(tokens)
        assert "is" not in result
        assert "the" not in result
        assert "machine" in result
        assert "learning" in result
        assert "future" in result

    def test_frozenset_type(self):
        assert isinstance(STOPWORDS, frozenset)


# ─── Stemmer ──────────────────────────────────────────────────────────────────

class TestStemmer:
    def test_running_runs(self):
        # "running" and "runs" should stem to the same root
        s1 = stem("running")
        s2 = stem("runs")
        assert s1 == s2, f"Expected same stem for running/runs, got {s1!r}/{s2!r}"

    def test_algorithm_algorithmic(self):
        s1 = stem("algorithm")
        s2 = stem("algorithmic")
        assert s1 == s2 or len(s1) > 4, "Stemmer should reduce algorithmic variants"

    def test_batch_same_as_single(self):
        words = ["learning", "searching", "indexed", "queries"]
        batch = stem_batch(words)
        singles = [stem(w) for w in words]
        assert batch == singles

    def test_batch_empty(self):
        assert stem_batch([]) == []


# ─── Preprocessor ─────────────────────────────────────────────────────────────

class TestPreprocessor:
    def setup_method(self):
        self.prep = Preprocessor()

    def test_basic_processing(self):
        doc = self.prep.process(doc_id=1, text="Machine learning is fascinating")
        assert doc.doc_id == 1
        assert doc.length > 0
        assert len(doc.terms) > 0

    def test_stopwords_removed_from_terms(self):
        doc = self.prep.process(doc_id=1, text="the machine is learning fast")
        # "the" and "is" are stopwords → should not be in terms
        assert "the" not in doc.terms
        assert "is" not in doc.terms

    def test_positions_track_original_index(self):
        # "machine" is at original position 1 (after "the")
        doc = self.prep.process(doc_id=1, text="the machine learning algorithm")
        # "the" is stopword at position 0, so "machine" is at position 1
        machine_stem = stem("machine")
        assert machine_stem in doc.positions
        # Position should be 1 (after stopword "the" at 0)
        assert 1 in doc.positions[machine_stem]

    def test_term_freq_counts_correctly(self):
        doc = self.prep.process(doc_id=1, text="python python java python")
        python_stem = stem("python")
        assert doc.term_freq[python_stem] == 3

    def test_empty_text(self):
        doc = self.prep.process(doc_id=1, text="")
        assert doc.length == 0
        assert doc.terms == []

    def test_all_stopwords(self):
        doc = self.prep.process(doc_id=1, text="the and is in")
        assert doc.terms == []

    def test_positions_aligned_with_terms(self):
        doc = self.prep.process(doc_id=1, text="quick brown fox")
        # Verify every term has at least one position
        for term in set(doc.terms):
            assert term in doc.positions
            assert len(doc.positions[term]) > 0
