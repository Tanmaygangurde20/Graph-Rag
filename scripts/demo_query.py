"""Minimal CLI demo of the GraphRAG query pipeline.

This script demonstrates how the library modules in ``src/graphrag/`` fit
together end-to-end. It is INTENDED as a code example, not a production CLI.

To actually run a query you need the four published Kaggle datasets attached
to the filesystem (or downloaded locally). See the README for the dataset
slugs and the full Kaggle-based workflow.

Example
-------
    $ python scripts/demo_query.py \
        --bm25-dir   ./data/bm25_v2_sentence \
        --emb-dir    ./data/emb_v2_sentence \
        --graph      ./data/graph_v2_sentence.pkl \
        --chunks     ./data/chunks_v2_sentence.parquet \
        --models-dir ./data/graphrag-models \
        --query      "how to merge two pandas dataframes"

Without the dataset paths, this script still runs in --dry-run mode and
prints the pipeline structure.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run a GraphRAG query end-to-end.")
    p.add_argument("--query", default="how to merge two pandas dataframes",
                   help="The query to run.")
    p.add_argument("--bm25-dir", type=Path, default=None,
                   help="Directory with the compact BM25 index files.")
    p.add_argument("--emb-dir", type=Path, default=None,
                   help="Directory containing embeddings.npy + chunk_ids.npy.")
    p.add_argument("--graph", type=Path, default=None,
                   help="Path to the pickled graph (nodes/adj/stats dict).")
    p.add_argument("--chunks", type=Path, default=None,
                   help="Parquet of chunks for text lookup.")
    p.add_argument("--models-dir", type=Path, default=None,
                   help="Directory with BGE-small/ and cross-encoder/ subfolders.")
    p.add_argument("--top-k", type=int, default=8,
                   help="Final number of chunks to retrieve.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print pipeline structure and exit without loading anything.")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if args.dry_run or any(p is None for p in (
        args.bm25_dir, args.emb_dir, args.graph, args.chunks, args.models_dir,
    )):
        _print_dry_run(args)
        return 0

    # Lazy imports — only loaded if we actually run the pipeline
    import numpy as np
    import pandas as pd
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from graphrag.indexing.bm25_compact import load_compact_bm25
    from graphrag.query.graph_expansion import build_reverse_mentions_index
    from graphrag.query.pipeline import run_query
    from graphrag.tokenizer import tokenize

    print(f"Loading models from {args.models_dir}...")
    t0 = time.time()
    bge = SentenceTransformer(str(args.models_dir / "bge-small"))
    bge.max_seq_length = 256
    ce = CrossEncoder(str(args.models_dir / "cross-encoder"))
    print(f"  models loaded in {time.time() - t0:.1f}s")

    print(f"Loading BM25 index from {args.bm25_dir}...")
    bm25 = load_compact_bm25(args.bm25_dir)

    print(f"Loading embeddings from {args.emb_dir}...")
    embeds = np.load(args.emb_dir / "embeddings.npy", mmap_mode="r")
    emb_cids = np.load(args.emb_dir / "chunk_ids.npy")

    print(f"Loading graph from {args.graph}...")
    with open(args.graph, "rb") as f:
        graph_pkl = pickle.load(f)
    adj = graph_pkl["adj"]
    print(f"  building reverse-MENTIONS index...")
    entity_to_chunks = build_reverse_mentions_index(adj)

    print(f"Loading chunks from {args.chunks}...")
    chunks_df = pd.read_parquet(args.chunks)
    chunk_text = dict(zip(chunks_df["chunk_id"], chunks_df["text"]))
    chunk_accepted = dict(zip(chunks_df["chunk_id"], chunks_df["is_accepted"]))
    chunk_type = dict(zip(chunks_df["chunk_id"], chunks_df["doc_type"]))

    print(f"\nQuery: {args.query!r}\n")

    # No LLM in this demo — retrieval-only mode (generate_fn=None)
    result = run_query(
        args.query,
        bm25_index=bm25,
        embeddings=embeds,
        embedding_chunk_ids=emb_cids,
        adj=adj,
        entity_to_chunks=entity_to_chunks,
        chunk_text=chunk_text,
        chunk_accepted=chunk_accepted,
        chunk_type=chunk_type,
        bge_model=bge,
        cross_encoder=ce,
        tokenize_fn=tokenize,
        generate_fn=None,
        verbose=True,
    )

    print(f"\n=== Final top-{args.top_k} chunks ===")
    for i, r in enumerate(result["top_k"][: args.top_k]):
        snippet = chunk_text[r["chunk_id"]][:200].replace("\n", " ")
        accepted = "✓" if r["accepted"] else " "
        source = "★" if r["source"] == "expansion" else " "
        print(
            f"\n[{i + 1}] {accepted}{source} ce={r['ce_score']:.2f} "
            f"chunk_id={r['chunk_id']} type={r['doc_type']}"
        )
        print(f"    {snippet}{'...' if len(chunk_text[r['chunk_id']]) > 200 else ''}")
    print("\n★ = from graph expansion, ✓ = accepted answer")
    return 0


def _print_dry_run(args: argparse.Namespace) -> None:
    """Print the pipeline structure when called without dataset paths."""
    print(__doc__)
    print()
    print("Pipeline (without datasets, dry-run):")
    print("  1. tokenize query")
    print("  2. BM25 retrieve top-30")
    print("  3. dense retrieve top-30 via matmul against L2-normalized embeddings")
    print("  4. RRF fusion → top-20 seeds")
    print("  5. graph expansion (structural + entity-hub) → +20 candidates")
    print("  6. cross-encoder rerank → top-8")
    print("  7. refusal gate (CE ≥ 2.0)")
    print("  8. prompt construction with numbered sources")
    print("  9. LLM generation (Qwen2.5-1.5B-Instruct)")
    print(" 10. citation extraction via tolerant regex")
    print()
    print(f"Query: {args.query!r}")
    print("Run with --bm25-dir, --emb-dir, --graph, --chunks, --models-dir to "
          "actually retrieve.")


if __name__ == "__main__":
    sys.exit(main())
