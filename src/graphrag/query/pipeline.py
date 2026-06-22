"""End-to-end query pipeline with refusal gate and citation tracking.

The full GraphRAG query path, from a string query to a generated answer
with cited sources:

  1. **Tokenize** the query (same tokenizer as the BM25 index).
  2. **BM25 retrieve** top-30 by sparse score.
  3. **Dense retrieve** top-30 by cosine similarity.
  4. **RRF fusion** of the two ranked lists → top-20 seeds.
  5. **Graph expansion** from seeds via structural + entity-hub strategies.
  6. **Cross-encoder rerank** of seeds + expansions → top-8.
  7. **Refusal gate**: if top-1 CE < threshold, skip generation entirely.
  8. **Prompt construction** with the 8 top chunks as numbered sources.
  9. **Generation** via the LLM (typically Qwen2.5-1.5B-Instruct).
  10. **Citation extraction** via tolerant regex on the answer.

Why the refusal gate
--------------------
Without it, the LLM happily hallucinates with citations for out-of-corpus
questions ("what is the capital of France?" → "According to Source 4,
Paris..." citing a chunk that does not mention Paris). The cross-encoder
is trained specifically for query-document relevance, making it a far more
reliable refusal signal than asking the LLM to refuse.

On our 10-query evaluation, refusal correctness rose from 80% (no gate) to
90% (with gate at CE = 2.0).
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Mapping, Optional

from graphrag.query.graph_expansion import graph_expand
from graphrag.query.prompt import build_prompt
from graphrag.query.rerank import rerank_with_cross_encoder
from graphrag.query.retrieval import bm25_search, dense_search
from graphrag.query.rrf import hybrid_search_rrf

__all__ = ["run_query", "CE_REFUSAL_THRESHOLD", "REFUSAL_MESSAGE"]


CE_REFUSAL_THRESHOLD: float = 2.0
REFUSAL_MESSAGE = (
    "The provided sources do not appear to contain information about this query."
)

# Tolerant citation pattern. Matches [Source 4], (Source 4), Source 4, source 4.
_CITATION_RE = re.compile(r"[\[\(]?\s*[Ss]ource\s+(\d+)\s*[\]\)]?")


def run_query(
    query: str,
    *,
    # Indices and data
    bm25_index,
    embeddings,
    embedding_chunk_ids,
    adj: dict[str, dict[str, dict]],
    entity_to_chunks: dict[str, list[tuple[int, float]]],
    # Lookups (chunk_id → metadata/text)
    chunk_text: Mapping[int, str],
    chunk_accepted: Mapping[int, bool],
    chunk_type: Mapping[int, str],
    # Models
    bge_model,
    cross_encoder,
    tokenize_fn: Callable[[str], list[str]],
    generate_fn: Optional[Callable[[str, list[dict]], str]] = None,
    # Tunables
    ce_refusal_threshold: float = CE_REFUSAL_THRESHOLD,
    verbose: bool = False,
) -> dict[str, Any]:
    """End-to-end pipeline with refusal gate.

    Parameters
    ----------
    query : str
        The user's question.
    bm25_index : graphrag.indexing.bm25_compact.CompactBM25
        Loaded compact BM25 index.
    embeddings : np.ndarray
        Length-sorted L2-normalized chunk embeddings, shape (n, dim).
    embedding_chunk_ids : np.ndarray
        Parallel array mapping embedding row → chunk_id.
    adj : dict
        Graph adjacency, output of :func:`graphrag.graph.builder.build_graph`.
    entity_to_chunks : dict
        Reverse-MENTIONS index, output of
        :func:`graphrag.query.graph_expansion.build_reverse_mentions_index`.
    chunk_text, chunk_accepted, chunk_type : Mapping
        Per-chunk lookups built once at load time from the chunks DataFrame.
    bge_model : sentence_transformers.SentenceTransformer
        BGE-small for query embedding.
    cross_encoder : sentence_transformers.CrossEncoder
        Cross-encoder for reranking + refusal gate.
    tokenize_fn : Callable
        Same tokenizer used to build the BM25 index.
    generate_fn : Optional[Callable[(system_prompt, user_message), str]]
        Called only if the refusal gate passes. If None, the pipeline
        returns the top-k chunks without invoking an LLM (useful for
        retrieval-only evaluation).
    ce_refusal_threshold : float
        Top-1 CE score below this triggers refusal. 2.0 chosen empirically:
        legitimate queries score 4.83–8.74, off-topic queries < 0.9.
    verbose : bool
        Print stage-by-stage diagnostics.

    Returns
    -------
    dict with keys:
        ``query``      — the original query
        ``answer``     — generated string (or refusal message)
        ``refused``    — bool; True if the gate fired
        ``top_ce``     — cross-encoder score of the top chunk
        ``top_k``      — list of rerank dicts for the final chunks
        ``citations``  — list of citation records extracted from the answer
        ``timings``    — per-stage timings in seconds
    """
    t0 = time.time()

    # --- Stage 1-3: sparse + dense + RRF ---
    bm25_results = bm25_search(query, bm25_index, tokenize_fn, top_k=30)
    dense_results = dense_search(
        query, bge_model, embeddings, embedding_chunk_ids, top_k=30
    )
    seeds = hybrid_search_rrf(bm25_results, dense_results, top_k=20)
    t_retrieve = time.time() - t0

    # --- Stage 4: graph expansion ---
    expansions = graph_expand(seeds, adj, entity_to_chunks)
    t_expand = time.time() - t0 - t_retrieve

    # --- Stage 5: cross-encoder rerank ---
    top_k = rerank_with_cross_encoder(
        query, seeds, expansions, cross_encoder,
        chunk_text, chunk_accepted, chunk_type,
    )
    t_rerank = time.time() - t0 - t_retrieve - t_expand

    # --- Stage 6: refusal gate ---
    top_ce = top_k[0]["ce_score"] if top_k else -999.0
    refused = top_ce < ce_refusal_threshold
    t_generate = 0.0

    if refused:
        answer = (
            f"{REFUSAL_MESSAGE} (Top relevance score: {top_ce:.2f}, "
            f"below threshold {ce_refusal_threshold}.)"
        )
    elif generate_fn is None:
        # Retrieval-only mode: no LLM call
        answer = "[generation skipped — retrieval-only mode]"
    else:
        # --- Stage 7-8: prompt + generate ---
        system_prompt, user_message = build_prompt(query, top_k, chunk_text)
        answer = generate_fn(system_prompt, user_message)
        t_generate = time.time() - t0 - t_retrieve - t_expand - t_rerank

    # --- Stage 9: citation extraction ---
    cited_nums = sorted({int(m) for m in _CITATION_RE.findall(answer)})
    citations: list[dict[str, Any]] = []
    for src_num in cited_nums:
        if 1 <= src_num <= len(top_k):
            r = top_k[src_num - 1]
            citations.append({
                "source_num": src_num,
                "chunk_id": r["chunk_id"],
                "doc_type": r["doc_type"],
                "accepted": r["accepted"],
                "ce_score": r["ce_score"],
            })

    if verbose:
        print(f"\n{'=' * 70}\nQUERY: {query}\n{'=' * 70}")
        print(
            f"Timings: retrieve={t_retrieve:.2f}s  expand={t_expand:.2f}s  "
            f"rerank={t_rerank:.2f}s  generate={t_generate:.2f}s  "
            f"total={time.time() - t0:.2f}s"
        )
        gate_status = "REFUSED — below threshold" if refused else "passed gate"
        print(f"Top CE score: {top_ce:.2f}  ({gate_status})")
        print(f"\n--- ANSWER ---\n{answer}")
        print(f"\n--- CITATIONS ({len(citations)} found) ---")
        for c in citations:
            print(
                f"  Source {c['source_num']} → chunk_id={c['chunk_id']} "
                f"(accepted={c['accepted']}, ce={c['ce_score']:.2f})"
            )

    return {
        "query": query,
        "answer": answer,
        "refused": refused,
        "top_ce": top_ce,
        "top_k": top_k,
        "citations": citations,
        "timings": {
            "retrieve": t_retrieve,
            "expand": t_expand,
            "rerank": t_rerank,
            "generate": t_generate,
            "total": time.time() - t0,
        },
    }
