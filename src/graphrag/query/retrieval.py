"""Sparse and dense retrieval wrappers.

These functions adapt the lower-level index objects
(:class:`graphrag.indexing.bm25_compact.CompactBM25`, BGE embedding matrices)
into the uniform ``[(chunk_id, score), ...]`` shape that the rest of the
query pipeline expects.

Dense search performs the cosine similarity as a single matrix multiplication
against the L2-normalized embedding matrix — exact search, no FAISS. At 200K
chunks × 384 dim, the matmul is ~30 ms on CPU.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from graphrag.indexing.bm25_compact import CompactBM25

__all__ = ["bm25_search", "dense_search"]


def bm25_search(
    query: str,
    index: CompactBM25,
    tokenize_fn: Callable[[str], list[str]],
    top_k: int = 30,
) -> list[tuple[int, float]]:
    """Tokenize and score a query against a compact BM25 index.

    Critical: ``tokenize_fn`` must be the SAME tokenizer used to build the
    index. If they differ, query terms won't match indexed terms and BM25
    will silently return empty results.

    Returns
    -------
    list of (chunk_id, score), sorted descending. Empty if the query has no
    tokens that appear in the index.
    """
    q_tokens = tokenize_fn(query)
    return index.search(q_tokens, top_k=top_k)


def dense_search(
    query: str,
    bge_model,
    embeddings: np.ndarray,        # shape (n_chunks, dim), L2-normalized
    chunk_ids: np.ndarray,         # shape (n_chunks,), maps row → chunk_id
    top_k: int = 30,
) -> list[tuple[int, float]]:
    """Cosine-similarity search via a single matmul.

    Algorithm:
      1. Encode the query with the same model used for chunk embeddings.
        ``normalize_embeddings=True`` so dot product equals cosine.
      2. Score all chunks: ``scores = embeddings @ q_vec``  (shape: n_chunks)
      3. ``np.argpartition`` to find top-K row indices in O(n).
      4. Map rows → chunk_ids via the parallel ``chunk_ids`` array.

    The chunk_ids array is required because the embedding matrix rows are
    in length-sorted order (see :func:`graphrag.indexing.dense.embed_chunks`),
    not chunk_id order.

    Returns
    -------
    list of (chunk_id, cosine_score), sorted descending.
    """
    q_vec = bge_model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)[0]

    scores = embeddings @ q_vec  # shape: (n_chunks,)

    if top_k >= len(scores):
        top_rows = np.argsort(-scores)
    else:
        partial = np.argpartition(-scores, top_k)[:top_k]
        top_rows = partial[np.argsort(-scores[partial])]

    return [(int(chunk_ids[row]), float(scores[row])) for row in top_rows]
