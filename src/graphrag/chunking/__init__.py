"""Chunking strategies.

Three chunking strategies run in parallel so downstream evaluation can compare
them on equal footing. All three consume the same (prose, code_blocks) output
from :mod:`graphrag.chunking.html_splitter`; they differ only in how they
slice the prose into chunks.

  * :mod:`v1_fixed`    — sliding window baseline
  * :mod:`v2_sentence` — sentence-aware + Q&A structure preserved (workhorse)
  * :mod:`v3_semantic` — embedding-similarity boundaries
"""

from graphrag.chunking.html_splitter import split_html

__all__ = ["split_html"]
