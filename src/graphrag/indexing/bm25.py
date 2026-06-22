"""BM25 inverted-index construction and scoring (Python-dict form).

This is the slow-but-clear reference implementation. It builds an inverted
index as a Python dict-of-lists and scores via Python loops over postings.

The intended workflow:
  1. Call :func:`build_bm25_index` to produce a :class:`BM25Index`.
  2. Optionally validate retrieval quality with a few diagnostic queries.
  3. Convert to the compact NumPy format via
     :func:`graphrag.indexing.bm25_compact.save_compact_bm25`.
  4. At query time, load the compact format (8× faster, 5× smaller).

The BM25 scoring formula (Okapi BM25 with the BM25+ IDF variant):

    IDF(q) = ln( (N − df(q) + 0.5) / (df(q) + 0.5) + 1 )

                       tf(q, D) * (k1 + 1)
    score(q, D) = IDF(q) · ─────────────────────────────────────────
                       tf(q, D) + k1 * (1 − b + b * |D| / avgdl)

Hyperparameters (canonical values):

    k1 = 1.5   # term-frequency saturation
    b  = 0.75  # length normalization
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):  # type: ignore[no-redef]
        """Fallback when tqdm isn't installed — return the iterable unchanged."""
        return iterable

__all__ = ["BM25Index", "build_bm25_index", "K1", "B"]


K1: float = 1.5
B: float = 0.75


@dataclass
class BM25Index:
    """A built BM25 inverted index, scored via Python-dict operations.

    Fields
    ------
    inverted_index : dict
        Maps term → list of ``(chunk_id, term_frequency)`` tuples.
    doc_lengths : dict[int, int]
        Maps ``chunk_id`` → total token count.
    idf : dict[str, float]
        Maps term → precomputed IDF.
    n_docs : int
        Total number of indexed documents.
    avgdl : float
        Average document length, used for length normalization at query time.
    k1 : float
        Term-frequency saturation hyperparameter.
    b : float
        Length normalization hyperparameter.
    """

    inverted_index: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    doc_lengths: dict[int, int] = field(default_factory=dict)
    idf: dict[str, float] = field(default_factory=dict)
    n_docs: int = 0
    avgdl: float = 0.0
    k1: float = K1
    b: float = B

    @property
    def n_terms(self) -> int:
        return len(self.inverted_index)

    @property
    def n_postings(self) -> int:
        return sum(len(p) for p in self.inverted_index.values())

    def search(self, query_tokens: list[str], top_k: int = 10) -> list[tuple[int, float]]:
        """Score a tokenized query against the index.

        Parameters
        ----------
        query_tokens : list[str]
            Output of the same tokenizer that built the index.
        top_k : int
            Number of top results to return.

        Returns
        -------
        list of (chunk_id, score), sorted descending by score.
        """
        if not query_tokens:
            return []

        scores: dict[int, float] = {}
        for term in set(query_tokens):
            postings = self.inverted_index.get(term)
            if postings is None:
                continue
            term_idf = self.idf[term]
            for (cid, tf) in postings:
                dl = self.doc_lengths[cid]
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                contribution = term_idf * numerator / denominator
                scores[cid] = scores.get(cid, 0.0) + contribution

        return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]


def build_bm25_index(
    chunks_df: pd.DataFrame,
    tokenize_fn: Callable[[str], list[str]],
    *,
    k1: float = K1,
    b: float = B,
    show_progress: bool = True,
) -> BM25Index:
    """Build a BM25 inverted index from a chunks DataFrame.

    Parameters
    ----------
    chunks_df : pd.DataFrame
        Must contain ``chunk_id`` (int) and ``text`` (str) columns.
    tokenize_fn : Callable
        The tokenizer to use. Must be the SAME tokenizer used at query time,
        or BM25 will silently fail to match terms.
    k1, b : float
        BM25 hyperparameters.

    Returns
    -------
    BM25Index
        Ready to score queries via :meth:`BM25Index.search`.
    """
    chunk_token_counts: dict[int, Counter[str]] = {}
    doc_lengths: dict[int, int] = {}

    # Pass 1: tokenize every chunk, accumulate per-chunk term counts
    rows = chunks_df.iterrows()
    if show_progress:
        rows = tqdm(rows, total=len(chunks_df), desc="bm25 tokenize")
    for _, row in rows:
        cid = int(row["chunk_id"])
        tokens = tokenize_fn(row["text"])
        chunk_token_counts[cid] = Counter(tokens)
        doc_lengths[cid] = len(tokens)

    n_docs = len(doc_lengths)
    avgdl = sum(doc_lengths.values()) / max(1, n_docs)

    # Pass 2: invert
    inverted_index: dict[str, list[tuple[int, int]]] = {}
    items = chunk_token_counts.items()
    if show_progress:
        items = tqdm(items, desc="bm25 invert")
    for cid, counts in items:
        for term, tf in counts.items():
            if term not in inverted_index:
                inverted_index[term] = []
            inverted_index[term].append((cid, tf))

    # Pass 3: precompute IDF (BM25+ variant, always non-negative)
    idf: dict[str, float] = {}
    for term, postings in inverted_index.items():
        df_count = len(postings)
        idf[term] = math.log((n_docs - df_count + 0.5) / (df_count + 0.5) + 1.0)

    return BM25Index(
        inverted_index=inverted_index,
        doc_lengths=doc_lengths,
        idf=idf,
        n_docs=n_docs,
        avgdl=avgdl,
        k1=k1,
        b=b,
    )
