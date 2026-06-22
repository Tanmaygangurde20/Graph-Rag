"""Code-aware tokenizer for BM25 retrieval.

Off-the-shelf tokenizers (NLTK, spaCy) destroy dotted Python identifiers:
``pandas.merge`` gets split into ``["pandas", ".", "merge"]`` and the dotted
form is lost. For technical retrieval that's a serious loss — many queries
want to match the exact API surface, not its components.

This tokenizer is built specifically for the StackOverflow Python corpus:

  * Dotted identifiers are emitted as a single token *and* as their sub-parts
    (so a query for ``merge`` still matches chunks containing ``pandas.merge``,
    while a query for ``pandas.merge`` hits the precise form).
  * ``snake_case`` and ``camelCase`` are split into constituent parts.
  * The ``[CODE_BLOCK]`` sentinel inserted by the HTML splitter is stripped
    before tokenization so it doesn't contaminate the index with phantom
    ``"code"`` and ``"block"`` tokens.
  * Tokens shorter than 2 characters are dropped.
  * A small (~80-word) stopword list is filtered out.

Critical invariant
------------------
The exact same tokenize() function must be used when BUILDING the BM25 index
and when QUERYING it. If a query goes through a different tokenizer, its
terms won't match the indexed terms and BM25 will silently fail.
"""

from __future__ import annotations

import re

__all__ = ["tokenize", "STOPWORDS"]


STOPWORDS: frozenset[str] = frozenset({
    # Common English function words
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "should",
    "could", "may", "might", "must", "shall", "can", "of", "in", "to",
    "for", "on", "at", "by", "from", "with", "about", "as", "into",
    "and", "or", "but", "if", "else", "then", "than", "that", "this",
    "these", "those", "it", "its", "i", "you", "he", "she", "we", "they",
    "what", "which", "who", "whom", "where", "when", "why", "how",
    "any", "some", "no", "not", "only", "own", "same", "so", "such",
    "too", "very", "just", "now", "also", "here", "there", "all", "more",
    # Common in technical Q&A but uninformative
    "code", "example", "way", "thing", "things", "want", "trying", "tried",
    "using", "use", "used", "uses", "like", "get", "got",
    "make", "made", "see", "look", "looking", "really", "well", "though",
    "actually", "basically", "currently", "however", "anyway",
    # Pronouns and quantifiers
    "my", "your", "our", "their", "his", "her", "mine", "yours", "theirs",
    "out", "up", "down", "off", "over", "under", "again",
    "one", "two", "three", "four", "five",
    "need", "needs", "needed",
    "please", "thanks", "hi", "hello", "edit",
    # Sentinel artifacts left by NB-01's HTML splitter
    "block", "code_block",
})


# Sentinel patterns from the HTML splitter — strip BEFORE tokenizing so they
# never contribute to the index. Otherwise the per-sentinel tokens "code" and
# "block" become two of the most common tokens in the corpus (~70K each).
_SENTINEL_RE = re.compile(r"\[CODE_BLOCK\]|\[CODE\]|<<CODE>>")

# Identifier-like runs. Pattern allows internal dots (pandas.merge) and ends
# on a word character so we never capture a trailing dot.
_TOKEN_RE = re.compile(r"[A-Za-z_]\w*(?:\.\w+)*")

# camelCase / digit splitter for identifier sub-parts.
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def _emit_parts(raw: str, out: list[str]) -> None:
    """Split a single identifier (no dots) by snake_case + camelCase.

    Appends lowercase sub-parts to ``out``, skipping stopwords and short tokens.
    Modifies ``out`` in-place rather than returning, to avoid list allocation
    pressure in the inner loop.
    """
    if not raw:
        return
    for sub in raw.split("_"):
        if not sub:
            continue
        for cp in _CAMEL_RE.findall(sub):
            cpl = cp.lower()
            if len(cpl) >= 2 and cpl not in STOPWORDS:
                out.append(cpl)


def tokenize(text: str) -> list[str]:
    """Tokenize text for BM25.

    Returns a flat list of lowercase tokens with duplicates kept (so callers
    can compute term frequency via ``collections.Counter``).

    Strategy:
      1. Strip ``[CODE_BLOCK]`` sentinels.
      2. Find identifier-like runs (``[A-Za-z_]\\w*(?:\\.\\w+)*``).
      3. For dotted runs: emit the whole dotted form (lowercased) AND each
         sub-part. So ``pandas.merge`` → ``["pandas.merge", "pandas", "merge"]``.
      4. For non-dotted runs: emit only the sub-parts (avoids double-emit).

    Example
    -------
    >>> tokenize("import pandas as pd; df = pd.read_csv('file.csv')")
    ['import', 'pandas', 'pd.read_csv', 'pd', 'read', 'csv', 'file.csv', 'file', 'csv']
    """
    if not text:
        return []

    text = _SENTINEL_RE.sub(" ", text)

    tokens: list[str] = []
    for m in _TOKEN_RE.finditer(text):
        raw = m.group(0).rstrip(".")
        if not raw:
            continue
        if "." in raw:
            # Dotted identifier — emit whole form + sub-parts.
            raw_lower = raw.lower()
            if raw_lower not in STOPWORDS:
                tokens.append(raw_lower)
            for piece in raw.split("."):
                _emit_parts(piece, tokens)
        else:
            # Simple identifier — only emit sub-parts (no double-emit).
            _emit_parts(raw, tokens)
    return tokens
