"""Entity extraction from chunks.

Two paths:
  * Code chunks → :func:`extract_entities_from_code` via ``ast.parse``, with
    a safer regex fallback for chunks containing Python 2 syntax or other
    parse failures.
  * Prose chunks → :func:`extract_entities_from_prose` via regex on dotted
    identifiers, backtick-wrapped tokens, and bare word matches (with the
    AMBIGUOUS_LIBS guard).

The dispatcher :func:`extract_entities` routes by ``doc_type`` and filters
out generic ``def:foo`` and ``class:Bar`` entities (see
:mod:`graphrag.graph.vocabularies`).
"""

from __future__ import annotations

import ast
import re
import warnings
from collections import Counter

from graphrag.graph.vocabularies import (
    AMBIGUOUS_LIBS,
    CONTEXT_HINTS_BEFORE,
    KNOWN_EXCEPTIONS,
    KNOWN_LIBS,
    PYTHON_KEYWORDS,
    canonicalize,
    is_useful_def_or_class,
)

__all__ = [
    "extract_entities",
    "extract_entities_from_code",
    "extract_entities_from_prose",
]


# Compiled regexes — shared across calls
_CODE_DOTTED_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)(\.[A-Za-z_][A-Za-z0-9_]*)+\b")
_BARE_NAME_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
_PROSE_DOTTED_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\b")
_PROSE_WORD_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{1,})\b")
_BACKTICK_RE = re.compile(r"`([^`]+)`")


class _CodeEntityVisitor(ast.NodeVisitor):
    """AST walker that collects entity mentions into a Counter.

    Recognized node types:
      * ``Import``, ``ImportFrom``           → library imports
      * ``FunctionDef``, ``AsyncFunctionDef`` → ``def:foo`` entities
      * ``ClassDef``                          → ``class:Foo`` entities
      * ``Attribute``                         → dotted accesses on known libs
    """

    def __init__(self) -> None:
        self.entities: Counter[str] = Counter()
        self.imports: set[str] = set()

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            full = alias.name
            asname = alias.asname or full.split(".")[0]
            canonical = canonicalize(full.split(".")[0])
            self.imports.add(asname)
            self.entities[canonical] += 1
            if "." in full:
                self.entities[canonical + full[full.index("."):]] += 1
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        canonical = canonicalize(mod.split(".")[0]) if mod else ""
        if canonical:
            self.imports.add(canonical)
            self.entities[canonical] += 1
        for alias in node.names:
            asname = alias.asname or alias.name
            self.imports.add(asname)
            if canonical:
                self.entities[f"{canonical}.{alias.name}"] += 1
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.entities[f"def:{node.name}"] += 1
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.entities[f"def:{node.name}"] += 1
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.entities[f"class:{node.name}"] += 1
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        chain = self._chain_attribute(node)
        if chain:
            root = chain.split(".")[0]
            canon_root = canonicalize(root)
            if canon_root in KNOWN_LIBS or root in self.imports:
                rebuilt = canon_root + chain[chain.index("."):] if "." in chain else canon_root
                self.entities[rebuilt] += 1
        self.generic_visit(node)

    @staticmethod
    def _chain_attribute(node: ast.AST) -> str | None:
        """Reconstruct a dotted chain like ``pandas.DataFrame.merge`` from
        nested ``ast.Attribute`` nodes. Returns None if the root isn't a Name."""
        parts: list[str] = []
        cur: ast.AST = node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            return ".".join(reversed(parts))
        return None


def extract_entities_from_code(code: str) -> Counter[str]:
    """Extract entities from a code chunk.

    Tries ``ast.parse`` first. On parse failure (Python 2 syntax, REPL output,
    or other malformed snippets) falls back to a regex extractor that is
    intentionally stricter: bare ``AMBIGUOUS_LIBS`` names are ignored, since
    a single ``def from_string(cls, string):`` would otherwise inject many
    fake ``string`` mentions.

    Returns
    -------
    Counter mapping entity name → mention frequency in this chunk.
    """
    code = (code or "").strip()
    if not code:
        return Counter()

    # AST path
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # suppress invalid-escape spam
            tree = ast.parse(code)
        visitor = _CodeEntityVisitor()
        visitor.visit(tree)
        return visitor.entities
    except (SyntaxError, ValueError):
        pass

    # Regex fallback for unparseable code
    entities: Counter[str] = Counter()

    # Dotted identifiers are always safe — string.Template, time.sleep
    for m in _CODE_DOTTED_RE.finditer(code):
        chain = m.group(0)
        root = chain.split(".")[0]
        canon = canonicalize(root)
        if canon in KNOWN_LIBS:
            entities[canon + chain[chain.index("."):]] += 1
            entities[canon] += 1

    # Bare names — only unambiguous lib names
    for m in _BARE_NAME_RE.finditer(code):
        name = m.group(0)
        if name in PYTHON_KEYWORDS:
            continue
        canon = canonicalize(name)
        if canon not in KNOWN_LIBS:
            continue
        if len(canon) <= 2:
            continue
        if canon in AMBIGUOUS_LIBS:
            # Bare token in failing code — too risky, skip
            continue
        entities[canon] += 1

    return entities


def extract_entities_from_prose(text: str) -> Counter[str]:
    """Extract entities from a prose chunk.

    Three signal layers, in decreasing strength:
      1. Dotted identifiers (``pandas.merge``) — strong.
      2. Backtick-wrapped tokens (``\\`numpy\\```) — strong.
      3. Bare word matches against KNOWN_LIBS — weak, gated by
         AMBIGUOUS_LIBS / CONTEXT_HINTS_BEFORE.

    Also detects exception class mentions of the form ``XxxxError`` or
    ``XxxxException`` that appear in KNOWN_EXCEPTIONS, emitting them as
    ``exc:Xxxx`` entities.
    """
    if not text:
        return Counter()
    entities: Counter[str] = Counter()

    # Layer 1: dotted identifiers
    for m in _PROSE_DOTTED_RE.finditer(text):
        chain = m.group(1)
        root = chain.split(".")[0]
        canon = canonicalize(root)
        if canon in KNOWN_LIBS:
            entities[canon + chain[chain.index("."):]] += 1
            entities[canon] += 1

    # Layer 2: backtick-wrapped tokens
    for m in _BACKTICK_RE.finditer(text):
        inside = m.group(1).strip()
        for dm in _PROSE_DOTTED_RE.finditer(inside):
            chain = dm.group(1)
            root = chain.split(".")[0]
            canon = canonicalize(root)
            if canon in KNOWN_LIBS:
                entities[canon + chain[chain.index("."):]] += 1
                entities[canon] += 1
        # Plain backtick-wrapped name without dots
        if "." not in inside and " " not in inside:
            canon = canonicalize(inside)
            if canon in KNOWN_LIBS and canon not in PYTHON_KEYWORDS:
                entities[canon] += 1

    # Layer 3: bare word matches (with ambiguity guard)
    tokens = list(_PROSE_WORD_RE.finditer(text))
    token_words = [t.group(1) for t in tokens]
    token_words_lower = [w.lower() for w in token_words]

    for i, word in enumerate(token_words):
        if word in PYTHON_KEYWORDS:
            continue
        canon = canonicalize(word)
        if canon not in KNOWN_LIBS:
            # Not a known library — but might be a known exception
            if word in KNOWN_EXCEPTIONS:
                entities[f"exc:{word}"] += 1
            continue
        if len(canon) <= 2:
            continue
        if canon in AMBIGUOUS_LIBS:
            # Bare token of an ambiguous lib — only count if preceded by an
            # import/install context hint.
            prev_word = token_words_lower[i - 1] if i > 0 else ""
            if prev_word in CONTEXT_HINTS_BEFORE:
                entities[canon] += 1
            continue
        entities[canon] += 1

    return entities


def extract_entities(text: str, doc_type: str) -> Counter[str]:
    """Dispatch to the appropriate extractor based on doc_type.

    Parameters
    ----------
    text : str
        Chunk text.
    doc_type : str
        One of ``"code"``, ``"question"``, ``"answer_prose"``, ``"mixed"``.

    Returns
    -------
    Counter mapping entity → TF in the chunk, with generic def/class entities
    filtered out.
    """
    if doc_type == "code":
        raw = extract_entities_from_code(text)
    elif doc_type in ("question", "answer_prose"):
        raw = extract_entities_from_prose(text)
    elif doc_type == "mixed":
        # V1 chunks contain both — run both extractors and merge.
        raw = extract_entities_from_code(text)
        raw.update(extract_entities_from_prose(text))
    else:
        return Counter()

    # Filter generic def:/class: entities that pollute hub rankings
    return Counter({e: c for e, c in raw.items() if is_useful_def_or_class(e)})
