"""
searchengine.pipeline.stemmer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Stage 3 of the text processing pipeline: token → stem.

Design decisions
----------------
* Uses **PyStemmer** (Python bindings to the C implementation of Snowball
  stemmers) rather than NLTK's pure-Python PorterStemmer.  PyStemmer is
  ~10× faster — critical when stemming hundreds of millions of tokens.
* The stemmer is wrapped in a module-level singleton so it is created once
  per process.  In a multiprocessing pool each worker creates its own
  instance (no sharing needed — Stemmer objects are not picklable).
* We expose both single-token and batch interfaces.  The batch interface
  calls PyStemmer's `stemWords` which processes a list in C without
  returning to Python for each word — faster than calling `stemWord` in a
  loop.

Scalability note (100× corpus)
--------------------------------
The Snowball algorithm is O(n) in token length (typically ≤ 10 iterations
regardless of corpus size).  For 100× corpus, move to a worker-pool pattern
and pass batches via a multiprocessing.Queue.
"""
from __future__ import annotations

try:
    import Stemmer as _PyStemmer  # PyStemmer package (C extension)

    _stemmer = _PyStemmer.Stemmer("english")

    def stem(token: str) -> str:
        """Return the Porter-Snowball stem of *token*."""
        return _stemmer.stemWord(token)  # type: ignore[no-any-return]

    def stem_batch(tokens: list[str]) -> list[str]:
        """Stem a list of tokens in a single C-level call (fast path)."""
        return _stemmer.stemWords(tokens)  # type: ignore[no-any-return]

except ImportError:  # pragma: no cover — fallback when PyStemmer C extension unavailable
    try:
        from nltk.stem.porter import PorterStemmer as _NLTKStemmer
        _nltk_stemmer = _NLTKStemmer()

        def stem(token: str) -> str:  # type: ignore[misc]
            """NLTK PorterStemmer fallback (pure Python, same algorithm)."""
            return _nltk_stemmer.stem(token)

        def stem_batch(tokens: list[str]) -> list[str]:  # type: ignore[misc]
            return [_nltk_stemmer.stem(t) for t in tokens]

    except ImportError:
        # Last-resort: minimal suffix-stripping (not production quality)
        _SUFFIXES = ("ing", "tion", "ness", "ment", "er", "ed", "ly", "es", "s")

        def stem(token: str) -> str:  # type: ignore[misc]
            for suffix in _SUFFIXES:
                if token.endswith(suffix) and len(token) - len(suffix) >= 3:
                    return token[: -len(suffix)]
            return token

        def stem_batch(tokens: list[str]) -> list[str]:  # type: ignore[misc]
            return [stem(t) for t in tokens]
