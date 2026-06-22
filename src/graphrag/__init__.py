"""GraphRAG From Scratch — a hand-built hybrid RAG + knowledge-graph pipeline.

This package exposes the algorithmic components as importable modules. The
notebooks under `notebooks/` are the canonical end-to-end pipeline; this
package is a reusable distillation of the same algorithms.

Public API:
    - graphrag.tokenizer.tokenize             (used by BM25 + query path)
    - graphrag.chunking.html_splitter.split_html
    - graphrag.chunking.{v1_fixed,v2_sentence,v3_semantic}
    - graphrag.graph.builder.build_graph
    - graphrag.indexing.bm25.{build_bm25_index, BM25Index}
    - graphrag.indexing.dense.embed_chunks
    - graphrag.query.pipeline.run_query

See the README for the architectural overview and the notebooks for a
working end-to-end demonstration on Kaggle free tier.
"""

__version__ = "0.1.0"
__author__ = "Tanmay"
