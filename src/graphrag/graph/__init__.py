"""Knowledge graph construction.

Modules
-------
  * :mod:`vocabularies`       — KNOWN_LIBS, AMBIGUOUS_LIBS, exception lists
  * :mod:`entity_extraction`  — AST-based and regex-based entity extractors
  * :mod:`builder`            — assembles nodes + edges into the final graph
"""

from graphrag.graph.builder import build_graph
from graphrag.graph.entity_extraction import (
    extract_entities,
    extract_entities_from_code,
    extract_entities_from_prose,
)

__all__ = [
    "build_graph",
    "extract_entities",
    "extract_entities_from_code",
    "extract_entities_from_prose",
]
