"""
searchengine.ranking.bm25
~~~~~~~~~~~~~~~~~~~~~~~~~~
BM25 (Best Match 25) scoring function — implemented from scratch.

Formula
-------
For a query Q and document D:

    score(D, Q) = Σ_{t ∈ Q} IDF(t) × (tf(t,D) × (k1+1)) / (tf(t,D) + k1 × (1 - b + b × |D|/avgdl))

Where:
    tf(t, D)  = term frequency of t in D
    |D|       = length of D in tokens (before stopword removal)
    avgdl     = average document length across all N documents
    N         = total number of documents in the corpus
    df(t)     = document frequency of t (number of docs containing t)
    k1        = term saturation parameter (typically 1.2–2.0; we default 1.5)
    b         = length normalisation weight (0=no normalisation, 1=full; default 0.75)

IDF formula (Robertson-Spärck Jones variant):
    IDF(t) = ln((N - df(t) + 0.5) / (df(t) + 0.5) + 1)

The +1 outside the ln ensures IDF is always positive even when df(t) ≥ N/2.

Why BM25 over TF-IDF?
----------------------
1. **TF saturation**: In plain TF-IDF, score grows linearly with TF.  BM25's
   numerator `tf × (k1+1)` divided by `tf + k1×...` plateaus as TF → ∞.
   A document mentioning "python" 100× is not 10× more relevant than one
   mentioning it 10×.

2. **Document-length normalisation**: Longer documents naturally accumulate
   higher TF.  The `b × |D|/avgdl` term penalises long documents, preventing
   them from dominating ranking simply due to verbosity.  TF-IDF has no such
   mechanism.

3. **IDF smoothing**: The `+0.5` prevents zero (or negative) IDF for very
   common terms, giving more numerically stable scores.

Hyperparameter sensitivity:
    k1=1.5, b=0.75 are the standard TREC defaults.  b→0 disables length
    normalisation (useful for short-text corpora like tweets).  k1→0 reduces
    BM25 to pure IDF (Boolean retrieval).

Design decisions
----------------
* Scores are computed in Python (not NumPy) to avoid materialising large
  arrays.  For a 200-term query the inner loop is ~200 iterations — fast
  enough.  At 100× corpus size, switch to a C extension or Numba JIT.
* We accept k1/b as constructor parameters so they can be tuned from config
  without code changes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CorpusStats:
    """Aggregate statistics required by BM25.

    Stored in ``data/index/metadata.json`` and loaded at query time.
    """

    n_docs: int       # total number of indexed documents
    avgdl: float      # average document length in tokens
    total_tokens: int # sum of all document lengths (for computing avgdl)


class BM25Scorer:
    """Stateless BM25 scorer.

    Parameters
    ----------
    stats:
        Corpus-wide statistics.
    k1:
        Term saturation parameter.  Higher → more weight to rare documents
        with very high TF.  Default 1.5.
    b:
        Length normalisation.  1.0 = full normalisation, 0.0 = none.
        Default 0.75.
    """

    def __init__(self, stats: CorpusStats, k1: float = 1.5, b: float = 0.75) -> None:
        self._stats = stats
        self._k1 = k1
        self._b = b

    def idf(self, df: int) -> float:
        """Compute IDF for a term with document frequency *df*.

        Uses the Robertson-Spärck Jones variant with +0.5 smoothing.
        """
        n = self._stats.n_docs
        return math.log((n - df + 0.5) / (df + 0.5) + 1)

    def score_term(
        self,
        tf: int,
        df: int,
        doc_length: int,
    ) -> float:
        """BM25 contribution of one query term to one document.

        Parameters
        ----------
        tf:
            Term frequency in the document.
        df:
            Document frequency (number of docs containing the term).
        doc_length:
            Length of the document in tokens.

        Returns
        -------
        float
            BM25 partial score for this (term, document) pair.
        """
        idf = self.idf(df)
        avgdl = self._stats.avgdl
        k1 = self._k1
        b = self._b

        # Length-normalised TF
        tf_norm = tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_length / avgdl))
        return idf * tf_norm

    def score_document(
        self,
        query_terms: list[str],
        term_tf_map: dict[str, int],    # term → tf in this document
        doc_length: int,
        term_df_map: dict[str, int],    # term → df in corpus
    ) -> float:
        """Compute the total BM25 score for one document against a query.

        Parameters
        ----------
        query_terms:
            List of (stemmed) query terms.
        term_tf_map:
            ``{term: tf}`` for the document being scored.
        doc_length:
            Token length of the document.
        term_df_map:
            ``{term: df}`` from the index for each query term.

        Returns
        -------
        float
            Aggregated BM25 score (sum across all query terms).
        """
        total = 0.0
        for term in query_terms:
            tf = term_tf_map.get(term, 0)
            if tf == 0:
                continue  # term not present — contributes 0
            df = term_df_map.get(term, 1)  # 1 as safe default
            total += self.score_term(tf, df, doc_length)
        return total
