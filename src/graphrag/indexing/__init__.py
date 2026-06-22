"""Retrieval index construction and storage.

  * :mod:`bm25`          — inverted-index construction and Python-dict scoring
  * :mod:`bm25_compact`  — NumPy compact storage format + fast loader
  * :mod:`dense`         — BGE-small embedding pipeline
"""

from graphrag.indexing.bm25 import BM25Index, build_bm25_index
from graphrag.indexing.bm25_compact import (
    CompactBM25,
    load_compact_bm25,
    save_compact_bm25,
)

__all__ = [
    "BM25Index",
    "build_bm25_index",
    "CompactBM25",
    "save_compact_bm25",
    "load_compact_bm25",
]
