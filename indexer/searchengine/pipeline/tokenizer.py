"""
searchengine.pipeline.tokenizer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Stage 1 of the text processing pipeline: raw text → token stream.

Design decisions
----------------
* Unicode NFKD normalisation before tokenisation so "café" and "cafe" are
  treated the same after accent-stripping.  NFKD decomposes ligatures and
  compatibility characters (e.g. ﬁ → fi) which otherwise create spurious terms.
* Regex split on non-alphabetic characters (\\W+ boundary) keeps punctuation
  out of tokens without requiring a full NLP sentence tokeniser.
* Numbers are discarded by default; they add index bloat without ranking value
  for a general-purpose search engine.  This is configurable via `keep_digits`.

Scalability note (100× corpus)
--------------------------------
The tokeniser is deliberately stateless and pure (no I/O, no global mutable
state) so it is safe to run in a multiprocessing.Pool across CPU cores.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterator

# ---------------------------------------------------------------------------
# Pre-compiled patterns (compiled once at import time, never rebuilt)
# ---------------------------------------------------------------------------
_TOKEN_SPLIT_RE: re.Pattern[str] = re.compile(r"[^a-z0-9]+")
_DIGIT_ONLY_RE: re.Pattern[str] = re.compile(r"^\d+$")
_CONTROL_CHARS_RE: re.Pattern[str] = re.compile(r"[\x00-\x1f\x7f-\x9f]+")

# Minimum / maximum token lengths to keep.
MIN_TOKEN_LEN: int = 2
MAX_TOKEN_LEN: int = 64


def normalise(text: str) -> str:
    """Unicode-normalise and lowercase a raw text string.

    Steps
    -----
    1. Strip control characters (common in Wikipedia XML).
    2. NFKD decomposition — splits combined characters (e.g. é → e + combining
       acute accent).
    3. Drop non-ASCII bytes introduced by decomposition (accent marks, etc.).
    4. Lowercase.
    """
    text = _CONTROL_CHARS_RE.sub(" ", text)
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", errors="ignore").decode("ascii")
    return text.lower()


def tokenize(text: str, *, keep_digits: bool = False) -> list[str]:
    """Tokenise *text* into a list of clean alphabetic tokens.

    Parameters
    ----------
    text:
        Raw document text (title + body).
    keep_digits:
        If ``True``, pure-numeric tokens are retained.  Defaults to ``False``
        because digits balloon the index with low recall value.

    Returns
    -------
    list[str]
        Ordered token list, preserving position (important for phrase search).
    """
    normalised = normalise(text)
    raw_tokens = _TOKEN_SPLIT_RE.split(normalised)

    tokens: list[str] = []
    for tok in raw_tokens:
        if not tok:
            continue
        if len(tok) < MIN_TOKEN_LEN or len(tok) > MAX_TOKEN_LEN:
            continue
        if not keep_digits and _DIGIT_ONLY_RE.match(tok):
            continue
        tokens.append(tok)
    return tokens


def tokenize_stream(text: str, *, keep_digits: bool = False) -> Iterator[str]:
    """Generator variant of :func:`tokenize` — avoids building the full list.

    Useful when piping tokens directly into the next pipeline stage without
    materialising the entire token list (saves memory on very long documents).
    """
    normalised = normalise(text)
    for tok in _TOKEN_SPLIT_RE.split(normalised):
        if not tok:
            continue
        if len(tok) < MIN_TOKEN_LEN or len(tok) > MAX_TOKEN_LEN:
            continue
        if not keep_digits and _DIGIT_ONLY_RE.match(tok):
            continue
        yield tok
