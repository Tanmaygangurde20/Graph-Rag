"""Cross-encoder reranking of seed + expansion candidates.

The cross-encoder is the most expressive ranker in the pipeline. Where the
bi-encoder (BGE) encodes the query and chunk independently and compares them
via cosine, the cross-encoder feeds the ``(query, chunk)`` pair through one
transformer with full cross-attention. This lets it model interactions like:

    "This chunk uses ``pd.merge`` in an example about merging two dataframes
    → matches the query 'how to merge two pandas dataframes'."

    "This chunk uses ``pd.merge`` in an XML parsing example → DOES NOT match."

The bi-encoder cannot tell these apart because by the time it scores the
chunk, the chunk has already been collapsed to a 384-dim vector.

Trade-off: ~50× slower per call. We can't cross-encode 200K chunks; we run
it on the ~40 candidates from RRF + graph expansion.

Accepted-answer boost
---------------------
``+0.3`` logit boost for chunks tagged ``is_accepted=True``. This is a small
nudge based on StackOverflow human curation — it tips ties toward
known-canonical answers without overriding a clear cross-encoder verdict.
"""

from __future__ import annotations

from typing import Mapping

__all__ = [
    "rerank_with_cross_encoder",
    "FINAL_K",
    "ACCEPTED_BOOST",
    "RERANK_BATCH_SIZE",
]


FINAL_K = 8                    # number of chunks to send to the LLM
ACCEPTED_BOOST = 0.3           # logit bump for accepted-answer chunks
RERANK_BATCH_SIZE = 32         # cross-encoder forward-pass batch size


def rerank_with_cross_encoder(
    query: str,
    seeds: list[dict],
    expansions: list[dict],
    cross_encoder,                                  # sentence_transformers.CrossEncoder
    chunk_text: Mapping[int, str],                  # chunk_id → text
    chunk_accepted: Mapping[int, bool],             # chunk_id → is_accepted
    chunk_type: Mapping[int, str],                  # chunk_id → doc_type
    *,
    final_k: int = FINAL_K,
    accepted_boost: float = ACCEPTED_BOOST,
    batch_size: int = RERANK_BATCH_SIZE,
) -> list[dict]:
    """Combine seeds + expansions, rerank by cross-encoder, return top-K.

    Parameters
    ----------
    query : str
        The user's question.
    seeds : list of dicts
        Output of :func:`graphrag.query.rrf.hybrid_search_rrf`.
    expansions : list of dicts
        Output of :func:`graphrag.query.graph_expansion.graph_expand`.
    cross_encoder : sentence_transformers.CrossEncoder
        Pre-loaded model (e.g., ``cross-encoder/ms-marco-MiniLM-L-6-v2``).
    chunk_text, chunk_accepted, chunk_type : Mapping
        Lookups from chunk_id to chunk metadata. In NB-04 these are dicts
        built from the chunks DataFrame.

    Returns
    -------
    list of dicts with keys:
        ``chunk_id``     — int
        ``ce_score``     — cross-encoder logit (uncalibrated)
        ``final_score``  — ``ce_score + boost``
        ``source``       — ``"seed"`` or ``"expansion"``
        ``accepted``     — bool
        ``doc_type``     — str
    Sorted by ``final_score`` descending, length ≤ ``final_k``.
    """
    # Build the candidate pool, deduping by chunk_id and tracking provenance.
    pool: dict[int, str] = {}
    for s in seeds:
        pool[s["chunk_id"]] = "seed"
    for e in expansions:
        if e["chunk_id"] not in pool:
            pool[e["chunk_id"]] = "expansion"

    candidates: list[int] = list(pool.keys())
    if not candidates:
        return []

    pairs = [(query, chunk_text[cid]) for cid in candidates]

    ce_scores = cross_encoder.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
    )

    ranked = []
    for cid, ce in zip(candidates, ce_scores):
        boost = accepted_boost if chunk_accepted.get(cid, False) else 0.0
        ranked.append({
            "chunk_id": cid,
            "ce_score": float(ce),
            "final_score": float(ce) + boost,
            "source": pool[cid],
            "accepted": chunk_accepted.get(cid, False),
            "doc_type": chunk_type.get(cid, "?"),
        })

    ranked.sort(key=lambda d: d["final_score"], reverse=True)
    return ranked[:final_k]
