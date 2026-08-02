"""
searchengine.query.parser
~~~~~~~~~~~~~~~~~~~~~~~~~~
Query parser: converts raw query string → structured QueryNode tree.

Supported syntax
----------------
  python tutorial          →  AND(python, tutorial)         [default]
  python OR tutorial       →  OR(python, tutorial)
  "machine learning"       →  PHRASE(machine, learning)
  machine~2                →  FUZZY(machine, max_edits=2)
  python tutorial -java    →  AND(python, tutorial) NOT(java)

Grammar (simplified):
  query     := clause (WS clause)*
  clause    := OR_clause | and_clause
  OR_clause := and_clause WS 'OR' WS and_clause
  and_clause:= atom (WS atom)*
  atom      := phrase | fuzzy | term | '-' term

Implementation strategy
-----------------------
Handwritten recursive descent parser — no dependencies.  The grammar is
simple enough that a PEG parser library would be overkill.

Design decisions
----------------
* Raw terms are *not* stemmed in the parser.  Stemming is applied by the
  query executor after parsing so the parser is reusable for autocomplete
  (which needs the unstemmed prefix for trigram lookup).
* Operators are case-sensitive: "OR" triggers OR semantics; "or" is a
  stopword and will be filtered.
* The NOT operator removes documents from the candidate set after retrieval
  (post-filter), not during index traversal, to keep the parser simple.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Union


class QueryType(Enum):
    TERM = auto()
    PHRASE = auto()
    FUZZY = auto()
    AND = auto()
    OR = auto()
    NOT = auto()


@dataclass
class TermNode:
    type: QueryType = field(default=QueryType.TERM, init=False)
    value: str                    # raw (unstemmed) token


@dataclass
class PhraseNode:
    type: QueryType = field(default=QueryType.PHRASE, init=False)
    tokens: list[str]             # raw tokens (unstemmed)


@dataclass
class FuzzyNode:
    type: QueryType = field(default=QueryType.FUZZY, init=False)
    value: str                    # raw token
    max_edits: int = 2            # 1 or 2


@dataclass
class AndNode:
    type: QueryType = field(default=QueryType.AND, init=False)
    children: list["QueryNode"]


@dataclass
class OrNode:
    type: QueryType = field(default=QueryType.OR, init=False)
    children: list["QueryNode"]


@dataclass
class NotNode:
    type: QueryType = field(default=QueryType.NOT, init=False)
    child: "QueryNode"


QueryNode = Union[TermNode, PhraseNode, FuzzyNode, AndNode, OrNode, NotNode]

_FUZZY_RE = re.compile(r"^(.+)~(\d)$")
_PHRASE_RE = re.compile(r'"([^"]+)"')


def parse(raw_query: str) -> QueryNode:
    """Parse *raw_query* into a QueryNode tree.

    Parameters
    ----------
    raw_query:
        User-supplied query string.

    Returns
    -------
    QueryNode
        Root node of the parsed query tree.
    """
    raw_query = raw_query.strip()
    if not raw_query:
        raise ValueError("Empty query")

    tokens = _lex(raw_query)
    children, negated = _parse_tokens(tokens)

    if len(children) == 1 and not negated:
        return children[0]

    # Wrap top-level terms in AND by default
    and_node = AndNode(children=children) if len(children) > 1 else children[0]
    if negated:
        # Represent as AND(positive_children) where negated terms are NOT nodes
        pass
    return and_node


def _lex(query: str) -> list[str]:
    """Tokenise query string into lexer tokens (preserve quotes and operators)."""
    tokens: list[str] = []
    # Match: quoted phrases | words with optional ~ | OR keyword
    pattern = re.compile(r'"[^"]*"|\S+')
    for m in pattern.finditer(query):
        tokens.append(m.group())
    return tokens


def _parse_tokens(tokens: list[str]) -> tuple[list[QueryNode], list[QueryNode]]:
    """Return (positive_nodes, negated_nodes) for a flat token list."""
    positive: list[QueryNode] = []
    negated: list[QueryNode] = []

    i = 0
    while i < len(tokens):
        tok = tokens[i]

        # ── Phrase ────────────────────────────────────────────────────────────
        if tok.startswith('"') and tok.endswith('"'):
            phrase_tokens = tok[1:-1].split()
            if phrase_tokens:
                positive.append(PhraseNode(tokens=phrase_tokens))
            i += 1
            continue

        # ── OR operator ───────────────────────────────────────────────────────
        if tok == "OR" and i > 0 and i + 1 < len(tokens):
            # Pop the last positive node and the next token, wrap in OR
            left = positive.pop() if positive else TermNode(value="")
            right_tok = tokens[i + 1]
            right = _single_token_node(right_tok)
            positive.append(OrNode(children=[left, right]))
            i += 2
            continue

        # ── NOT / negation ────────────────────────────────────────────────────
        if tok.startswith("-") and len(tok) > 1:
            inner = _single_token_node(tok[1:])
            negated.append(NotNode(child=inner))
            i += 1
            continue

        # ── Regular term / fuzzy ──────────────────────────────────────────────
        positive.append(_single_token_node(tok))
        i += 1

    # Merge negated nodes into positive list as NotNodes
    all_nodes = positive + negated
    return all_nodes, negated


def _single_token_node(tok: str) -> QueryNode:
    """Convert a single lexer token to a leaf QueryNode."""
    m = _FUZZY_RE.match(tok)
    if m:
        return FuzzyNode(value=m.group(1), max_edits=int(m.group(2)))
    return TermNode(value=tok)
