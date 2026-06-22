"""V2 chunking — sentence and Q&A structure aware (the workhorse).

Improvements over V1:

  * Prose split on sentence boundaries (regex on ``.!?`` followed by space).
  * Chunks size-capped at 1200 chars, prefer to cut at sentence end.
  * Code blocks remain ATOMIC (a code block of 1500 chars is its own chunk;
    not split mid-statement).
  * Preserves doc_type distinction: ``question``, ``answer_prose``, ``code``.
  * SHA1-based deduplication happens at the chunk-list level (see
    :mod:`graphrag.chunking.dedup`).

V2 is the variant used for all reported evaluation results. It produces
~199K chunks for the StackOverflow Python top-30K dataset.
"""

from __future__ import annotations

from typing import Iterable

__all__ = ["split_prose_v2", "chunk_document_v2",
           "PROSE_MIN", "PROSE_MAX", "CODE_MIN", "CODE_MAX"]


PROSE_MIN = 80
PROSE_MAX = 1200
CODE_MIN = 30
CODE_MAX = 2400


def split_prose_v2(text: str, max_chars: int = PROSE_MAX) -> list[str]:
    """Sentence-boundary aware splitter.

    Walks forward; at each step, looks for a sentence boundary (``.!?`` followed
    by space) within the last 25% of the window. Falls back to the last space
    if no sentence boundary found, then to a hard cut at ``max_chars``.

    Parameters
    ----------
    text : str
        Prose to split.
    max_chars : int
        Maximum characters per chunk.

    Returns
    -------
    list[str]
        Ordered chunks. Empty if ``text`` is empty.
    """
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + max_chars
        if end >= len(text):
            chunks.append(text[start:].strip())
            break
        # Search backward from end for a sentence boundary in the last 25%
        window_start = max(start + int(max_chars * 0.75), start + 1)
        cut = -1
        for i in range(end, window_start, -1):
            if i >= 2 and text[i - 2] in ".!?" and text[i - 1] == " ":
                cut = i
                break
        if cut == -1:
            cut = text.rfind(" ", window_start, end)
            if cut == -1:
                cut = end
        chunks.append(text[start:cut].strip())
        start = cut
    return [c for c in chunks if c]


def chunk_document_v2(
    prose: str,
    codes: Iterable[str],
    doc_kind: str,
) -> list[tuple[str, str]]:
    """Apply V2 chunking to a single document.

    Parameters
    ----------
    prose : str
        Prose text from :func:`graphrag.chunking.html_splitter.split_html`.
    codes : Iterable[str]
        Code blocks from the same source.
    doc_kind : str
        Either ``"question"`` or ``"answer"``. Question prose becomes
        ``doc_type="question"`` chunks; answer prose becomes ``"answer_prose"``.

    Returns
    -------
    list of (text, doc_type) tuples.
    """
    out: list[tuple[str, str]] = []
    doc_type_prose = "question" if doc_kind == "question" else "answer_prose"

    # Prose → sentence-aware split, filter short fragments
    if prose:
        for piece in split_prose_v2(prose):
            if len(piece) >= PROSE_MIN:
                out.append((piece, doc_type_prose))

    # Code → atomic, length-capped
    for code in codes:
        if len(code) >= CODE_MIN:
            out.append((code[:CODE_MAX], "code"))

    return out
