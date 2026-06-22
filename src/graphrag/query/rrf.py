"""Reciprocal Rank Fusion (RRF).

Cormack, Clarke & Buettcher (2009), "Reciprocal Rank Fusion outperforms
Condorcet and individual rank learning methods."

Problem
-------
BM25 scores and cosine similarity scores live on incompatible scales:
  * BM25:   roughly 0–30, unbounded above, varies wildly across queries.
  * Cosine: bounded to [−1, 1], distribution relatively stable.

Averaging the two lets BM25 dominate by magnitude. Normalizing them is
fragile (the optimal normalization is query-dependent).

Solution
--------
RRF discards the score magnitudes and uses only the RANKS::

    RRF(c) = Σ_r  1 / (k + rank_r(c))

where ``k = 60`` by convention. A chunk that's #3 in BM25 and #7 in dense
gets ``1/(60+3) + 1/(60+7) ≈ 0.030``. A chunk in only one list gets only
one contribution. A chunk in neither contributes nothing and is dropped.

Properties:
  * Scale-free — works on any pair of rankers.
  * Diversifying — chunks ranked well in both rankers can beat chunks
    ranked #1 in one and #100+ in the other.
  * Single hyperparameter — ``k``. The original paper found 60 robust.
  * 5 lines of code, no training.

This is the standard hybrid-fusion method in Elasticsearch, Vespa, Weaviate,
OpenSearch, and most production hybrid search.
"""

from __future__ import annotations

__all__ = ["reciprocal_rank_fusion", "hybrid_search_rrf", "RRF_K"]


RRF_K: int = 60  # canonical value from the original 2009 paper


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[int, float]]],
    k: int = RRF_K,
    top_k: int = 20,
) -> list[dict]:
    """Fuse multiple ranked lists via Reciprocal Rank Fusion.

    Parameters
    ----------
    ranked_lists : list of list of (chunk_id, score)
        Each inner list is one ranker's output, sorted by score descending.
        Scores are used only for the per-list ranking (not in the RRF formula).
    k : int
        RRF constant. 60 is the canonical value.
    top_k : int
        Number of fused candidates to return.

    Returns
    -------
    list of dicts with keys:
        ``chunk_id``, ``rrf_score``,
        ``ranks`` (list of None or int, one per input list),
        ``scores`` (list of None or float, one per input list)
    sorted by ``rrf_score`` descending.
    """
    # Build per-list rank lookups (rank is 1-indexed for the RRF formula)
    rank_maps: list[dict[int, tuple[int, float]]] = []
    for rl in ranked_lists:
        rank_maps.append({cid: (rank + 1, score) for rank, (cid, score) in enumerate(rl)})

    # Union of candidates across all lists
    all_candidates: set[int] = set()
    for rm in rank_maps:
        all_candidates.update(rm.keys())

    fused: list[dict] = []
    for cid in all_candidates:
        rrf_score = 0.0
        ranks: list[int | None] = []
        scores: list[float | None] = []
        for rm in rank_maps:
            entry = rm.get(cid)
            if entry is not None:
                rank, score = entry
                rrf_score += 1.0 / (k + rank)
                ranks.append(rank)
                scores.append(score)
            else:
                ranks.append(None)
                scores.append(None)
        fused.append({
            "chunk_id": cid,
            "rrf_score": rrf_score,
            "ranks": ranks,
            "scores": scores,
        })

    fused.sort(key=lambda d: d["rrf_score"], reverse=True)
    return fused[:top_k]


def hybrid_search_rrf(
    bm25_results: list[tuple[int, float]],
    dense_results: list[tuple[int, float]],
    *,
    k: int = RRF_K,
    top_k: int = 20,
) -> list[dict]:
    """Convenience wrapper for the common BM25 + dense case.

    Returns dicts with the keys used by the rest of the pipeline:
        ``chunk_id``, ``rrf_score``, ``bm25_rank``, ``dense_rank``,
        ``bm25_score``, ``dense_score`` (None if not in that ranker's top-K).
    """
    fused = reciprocal_rank_fusion([bm25_results, dense_results], k=k, top_k=top_k)
    # Rename fields for clarity downstream
    out = []
    for f in fused:
        out.append({
            "chunk_id": f["chunk_id"],
            "rrf_score": f["rrf_score"],
            "bm25_rank": f["ranks"][0],
            "dense_rank": f["ranks"][1],
            "bm25_score": f["scores"][0],
            "dense_score": f["scores"][1],
        })
    return out
