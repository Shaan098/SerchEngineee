"""
searchengine.ingestion.wiki_parser
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Streaming parser for Wikipedia XML dump files using standard library xml.etree.ElementTree.
"""
from __future__ import annotations

import bz2
import gzip
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Generator
import xml.etree.ElementTree as etree

# MediaWiki XML namespaces
_MW_NS = "http://www.mediawiki.org/xml/export-0.11/"

# Tags we care about (with namespace prefix)
_PAGE_TAG = f"{{{_MW_NS}}}page"
_TITLE_TAG = f"{{{_MW_NS}}}title"
_NS_TAG = f"{{{_MW_NS}}}ns"
_TEXT_TAG = f"{{{_MW_NS}}}text"
_ID_TAG = f"{{{_MW_NS}}}id"

# Patterns for stripping MediaWiki markup
_REMOVE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\[\[File:[^\]]*\]\]", re.IGNORECASE),          # file embeds
    re.compile(r"\[\[Image:[^\]]*\]\]", re.IGNORECASE),         # image embeds
    re.compile(r"\{\{[^}]*\}\}"),                                # templates {{...}}
    re.compile(r"<ref[^>]*>.*?</ref>", re.DOTALL | re.IGNORECASE),  # references
    re.compile(r"<[^>]+>"),                                      # HTML tags
    re.compile(r"\[\[(?:[^|\]]+\|)?([^\]]+)\]\]"),              # [[link|text]] → text
    re.compile(r"={2,}[^=]+=+"),                                 # section headers
    re.compile(r"'{2,}"),                                        # bold/italic markup
    re.compile(r"https?://\S+"),                                 # bare URLs
    re.compile(r"\|[^|]*"),                                      # table cells
    re.compile(r"\{\|.*?\|\}", re.DOTALL),                       # tables
]

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class WikiArticle:
    """A parsed Wikipedia article ready for ingestion."""

    wiki_id: int         # Wikipedia's internal page ID
    title: str
    clean_text: str      # stripped of markup


def _strip_markup(text: str) -> str:
    """Remove MediaWiki markup from *text*, returning plain prose."""
    for pattern in _REMOVE_PATTERNS:
        text = pattern.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def _open_dump(path: Path):
    """Open a Wikipedia dump file, handling .bz2 / .gz / plain formats."""
    suffix = path.suffix.lower()
    if suffix == ".bz2":
        return bz2.open(path, "rb")
    if suffix == ".gz":
        return gzip.open(path, "rb")
    return path.open("rb")


def parse_wikipedia_dump(
    dump_path: Path,
    *,
    max_articles: int | None = None,
    min_text_length: int = 200,
) -> Generator[WikiArticle, None, None]:
    """Yield :class:`WikiArticle` objects from a Wikipedia XML dump.

    Parameters
    ----------
    dump_path:
        Path to the ``.xml.bz2`` (or .gz or plain .xml) dump file.
    max_articles:
        Stop after yielding this many articles (useful for testing).
    min_text_length:
        Skip articles with fewer than this many characters after markup
        stripping.  Removes stubs and redirect-only articles.

    Yields
    ------
    WikiArticle
    """
    count = 0

    with _open_dump(dump_path) as fh:
        # Use standard element tree iterparse with start and end events to manage root memory
        context = etree.iterparse(fh, events=("start", "end"))
        root = None

        for event, elem in context:
            if event == "start" and root is None:
                root = elem
                continue

            if event == "end" and elem.tag == _PAGE_TAG:
                try:
                    # Only process main namespace articles (ns=0)
                    ns_elem = elem.find(_NS_TAG)
                    if ns_elem is None or ns_elem.text != "0":
                        continue

                    title_elem = elem.find(_TITLE_TAG)
                    if title_elem is None or not title_elem.text:
                        continue
                    title = title_elem.text.strip()

                    # Skip redirects (they start with #REDIRECT in the text)
                    text_elem = elem.find(f".//{_TEXT_TAG}")
                    if text_elem is None or not text_elem.text:
                        continue
                    if text_elem.text.strip().upper().startswith("#REDIRECT"):
                        continue

                    id_elem = elem.find(_ID_TAG)
                    wiki_id = int(id_elem.text) if id_elem is not None and id_elem.text else 0

                    clean = _strip_markup(text_elem.text)
                    if len(clean) < min_text_length:
                        continue  # skip stubs

                    yield WikiArticle(wiki_id=wiki_id, title=title, clean_text=clean)
                    count += 1
                    if max_articles is not None and count >= max_articles:
                        break

                finally:
                    # CRITICAL: clear elements and clean the root to prevent leak
                    elem.clear()
                    if root is not None:
                        root.clear()

