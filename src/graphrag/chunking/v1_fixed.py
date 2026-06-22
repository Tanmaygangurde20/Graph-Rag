"""V1 chunking — fixed-size sliding window (the baseline).

This is the simplest chunker. We concatenate prose + all code blocks into
one stream and sweep a 600-character window with a 100-character overlap.

Characteristics
---------------
  * Splits mid-word, mid-sentence, mid-code. Bad for code-heavy content.
  * Loses the prose/code distinction we worked to build in the HTML splitter
    (every chunk gets ``doc_type="mixed"``).
  * Overlap wastes ~20% of storage on duplication.
  * But: simple, deterministic, well-understood baseline.

Why we still build it
---------------------
If a more sophisticated chunker doesn't beat V1 on retrieval metrics, that
sophistication isn't earning its keep. V1 gives us a floor.
"""

from __future__ import annotations

from typing import Iterable

__all__ = ["chunk_v1_fixed", "WINDOW", "OVERLAP", "MIN_LEN"]


WINDOW = 600     # chars per chunk
OVERLAP = 100    # chars of overlap between consecutive chunks
MIN_LEN = 60     # drop trailing chunk if smaller than this


def chunk_v1_fixed(
    text: str,
    window: int = WINDOW,
    overlap: int = OVERLAP,
    min_len: int = MIN_LEN,
) -> list[str]:
    """Pure sliding-window chunker. No regard for content boundaries.

    Parameters
    ----------
    text : str
        Concatenated prose + code content of one StackOverflow document.
    window : int
        Window size in characters.
    overlap : int
        Characters of overlap between consecutive chunks (window - overlap = step).
    min_len : int
        Minimum chunk length; shorter chunks are dropped.

    Returns
    -------
    list[str]
        Ordered list of chunk strings. Empty if input is shorter than ``min_len``.
    """
    if len(text) <= window:
        return [text] if len(text) >= min_len else []

    step = window - overlap
    out: list[str] = []
    i = 0
    while i < len(text):
        piece = text[i:i + window]
        if len(piece) >= min_len:
            out.append(piece)
        i += step
    return out


def chunk_document_v1(prose: str, codes: Iterable[str]) -> list[tuple[str, str]]:
    """Apply V1 chunking to a single document.

    Concatenates prose + all code blocks into one stream, then slides the
    window. All chunks are tagged with doc_type='mixed'.

    Returns
    -------
    list of (text, doc_type) tuples.
    """
    parts: list[str] = []
    if prose:
        parts.append(prose)
    parts.extend(codes)
    combined = "\n\n".join(parts).strip()
    if not combined:
        return []
    return [(piece, "mixed") for piece in chunk_v1_fixed(combined)]
