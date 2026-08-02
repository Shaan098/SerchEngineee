"""
searchengine.pipeline.preprocessor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Composes tokenizer → stopword filter → stemmer into a single pipeline
and produces the data structures the indexer needs.

Key output per document
-----------------------
``ProcessedDoc``
    - ``terms``:      list of stemmed terms, one per kept token
    - ``term_freq``:  Counter mapping stem → raw frequency in the document
    - ``positions``:  dict mapping stem → list[int] of *original* token
                      positions (before stopword removal) — needed for
                      phrase search

Design decisions
----------------
Why track *original* positions rather than post-stopword positions?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Phrase search requires positional proximity.  If we store post-filter
positions, the gaps caused by dropped stopwords look like non-adjacency.

Example: "state of the art"
  tokens:    [state(0), of(1), the(2), art(3)]
  after stop: [state(0), art(3)]   ← original positions retained
  positions stored: state→[0], art→[3]
  → gap = 3, which matches the 3 stopwords between them exactly.

The query processor uses ``max_gap`` to allow for stopword gaps, so phrase
search still works correctly.

Scalability note (100× corpus)
--------------------------------
``ProcessedDoc`` is a lightweight dataclass — safe to produce in a worker
process and send back via a multiprocessing Queue (it is picklable).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from searchengine.pipeline.stemmer import stem_batch
from searchengine.pipeline.stopwords import STOPWORDS
from searchengine.pipeline.tokenizer import tokenize


@dataclass(slots=True)
class ProcessedDoc:
    """Holds all processed artefacts for a single document."""

    doc_id: int
    """Database primary key of the document."""

    length: int
    """Number of tokens *before* stopword removal (used for BM25 |D|)."""

    terms: list[str]
    """Stemmed terms in document order (stopwords excluded)."""

    term_freq: Counter[str]
    """Raw term-frequency mapping (stem → count within this document)."""

    positions: dict[str, list[int]]
    """stem → sorted list of *original* token positions (0-indexed).

    Positions are recorded *before* stopword removal so that phrase
    queries can correctly calculate inter-term gaps.
    """

    # convenience: back-reference to the original text for snippet generation
    raw_text: str = field(default="", repr=False)


class Preprocessor:
    """Stateless pipeline: raw text → :class:`ProcessedDoc`.

    Thread/process safe — all state is in local variables.
    """

    __slots__ = ()

    def process(self, doc_id: int, text: str, raw_text: str = "") -> ProcessedDoc:
        """Run the full preprocessing pipeline on *text*.

        Parameters
        ----------
        doc_id:
            The document's integer primary key (assigned before indexing).
        text:
            Combined title + body text to index.  Caller should concatenate
            title first so title terms receive position 0.
        raw_text:
            Stored verbatim for snippet extraction.  Pass the original text
            (may differ from *text* if caller injected title).

        Returns
        -------
        ProcessedDoc
        """
        # ── Stage 1: tokenise ────────────────────────────────────────────────
        all_tokens: list[str] = tokenize(text)
        doc_length = len(all_tokens)

        # ── Stage 2: identify non-stopword token indices + their tokens ──────
        kept_tokens: list[str] = []
        kept_positions: list[int] = []
        for pos, tok in enumerate(all_tokens):
            if tok not in STOPWORDS:
                kept_tokens.append(tok)
                kept_positions.append(pos)  # original position

        # ── Stage 3: stem the kept tokens in one batch call ──────────────────
        stems: list[str] = stem_batch(kept_tokens)

        # ── Stage 4: build term_freq and positions ────────────────────────────
        term_freq: Counter[str] = Counter(stems)
        positions: dict[str, list[int]] = {}
        for stem, original_pos in zip(stems, kept_positions):
            positions.setdefault(stem, []).append(original_pos)

        return ProcessedDoc(
            doc_id=doc_id,
            length=doc_length,
            terms=stems,
            term_freq=term_freq,
            positions=positions,
            raw_text=raw_text or text,
        )
