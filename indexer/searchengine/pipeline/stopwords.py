"""
searchengine.pipeline.stopwords
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Standard English stopword list.

Design decisions
----------------
* Hard-coded list (no external file dependency) keeps the module fast to import
  in a multiprocessing context — each worker doesn't re-open a file.
* The set is frozen (frozenset) so membership tests are O(1) and the object is
  immutable / safely shared across threads.
* We intentionally keep a conservative list (~175 words).  Aggressive stopword
  removal hurts phrase search ("to be or not to be") and boolean queries.
  Single-letter tokens are already filtered by the tokeniser's MIN_TOKEN_LEN.

Scalability note (100× corpus)
--------------------------------
frozenset lookup is O(1) regardless of corpus size.  No change required.
"""
from __future__ import annotations

_RAW_STOPWORDS: tuple[str, ...] = (
    "a", "about", "above", "after", "again", "against", "all", "also", "am",
    "an", "and", "any", "are", "aren't", "as", "at", "be", "because", "been",
    "before", "being", "below", "between", "both", "but", "by", "can't",
    "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't",
    "doing", "don't", "down", "during", "each", "few", "for", "from",
    "further", "get", "got", "had", "hadn't", "has", "hasn't", "have",
    "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's",
    "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't",
    "it", "it's", "its", "itself", "let's", "ll", "me", "more", "most",
    "mustn't", "my", "myself", "no", "nor", "not", "of", "off", "on",
    "once", "only", "or", "other", "ought", "our", "ours", "ourselves",
    "out", "over", "own", "re", "s", "same", "shan't", "she", "she'd",
    "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "t", "than", "that", "that's", "the", "their", "theirs", "them",
    "themselves", "then", "there", "there's", "these", "they", "they'd",
    "they'll", "they're", "they've", "this", "those", "through", "to",
    "too", "under", "until", "up", "us", "ve", "very", "was", "wasn't",
    "we", "we'd", "we'll", "we're", "we've", "were", "weren't", "what",
    "what's", "when", "when's", "where", "where's", "which", "while",
    "who", "who's", "whom", "why", "why's", "will", "with", "won't",
    "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've",
    "your", "yours", "yourself", "yourselves",
)

STOPWORDS: frozenset[str] = frozenset(_RAW_STOPWORDS)


def is_stopword(token: str) -> bool:
    """Return ``True`` if *token* is in the stopword list."""
    return token in STOPWORDS


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Filter stopwords from a token list, preserving order and positions.

    .. warning::
        This drops tokens from the list which **shifts positions**.  The
        :class:`~searchengine.pipeline.preprocessor.Preprocessor` tracks
        *original* positions before stopword removal, so phrase search
        still works correctly.  Do not use this function if you need to
        preserve positions for phrase queries.
    """
    return [t for t in tokens if t not in STOPWORDS]
