"""V3 chunking — semantic-similarity boundaries.

Splits prose into sentences, embeds each with BGE-small, then groups
consecutive sentences into chunks until the cosine similarity between the
next sentence and the running chunk centroid drops below a threshold.

Rationale
---------
Each chunk should ideally be about ONE topic. Sentence-aware chunking (V2)
respects sentence boundaries but may bundle unrelated sentences together if
they happen to fall within the size cap. V3 respects semantic boundaries:
when the topic shifts, a new chunk starts, regardless of where the size cap
would have placed the boundary.

The boundary signal is computed by the same model that does dense retrieval
(BGE-small), so chunks naturally align with what the retriever can
distinguish. This is the "alignment" rationale for semantic chunking.

Cost
----
V3 embeds every sentence (~1M sentences for the SO corpus). On a Tesla T4
that's ~95 minutes, vs ~12 minutes for V2's pure regex-based splitting.

The dependence on a neural model is the reason V3 lives in its own module
and is not the default — it's expensive to rebuild.
"""

from __future__ import annotations

import re
from typing import Callable, Iterable

import numpy as np

__all__ = ["split_sentences", "chunk_prose_semantic",
           "SIM_THRESHOLD", "MAX_CHARS", "MIN_CHARS"]


SIM_THRESHOLD = 0.55     # cosine sim below this = topic boundary
MAX_CHARS = 1200         # hard cap so chunks don't grow unbounded
MIN_CHARS = 80


# Sentence splitter: regex on .!? followed by whitespace + capital/open-quote.
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\(\[\"])")


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences using a regex on ``.!?`` boundaries.

    Conservative — does not attempt to handle abbreviations or other edge
    cases. For SO Python content the simple regex is sufficient.

    Returns
    -------
    list[str]
        Stripped, non-empty sentences in order.
    """
    if not text:
        return []
    parts = _SENT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def chunk_prose_semantic(
    sentences: list[str],
    embeddings: np.ndarray,
    *,
    sim_threshold: float = SIM_THRESHOLD,
    max_chars: int = MAX_CHARS,
    min_chars: int = MIN_CHARS,
) -> list[str]:
    """Group sentences into semantically coherent chunks.

    The algorithm maintains a running mean embedding of the current chunk.
    For each new sentence, it computes the cosine similarity between the
    sentence's embedding and the running mean. If similarity is above
    threshold AND adding the sentence wouldn't overflow ``max_chars``, the
    sentence joins the current chunk; otherwise the current chunk is closed
    and a new one starts with this sentence.

    The running-mean (rather than pairwise-similarity) approach is more
    stable: it captures the "topic" of the chunk so far, not just the
    similarity to the immediately previous sentence.

    Parameters
    ----------
    sentences : list[str]
        Output of :func:`split_sentences` for one document's prose.
    embeddings : np.ndarray
        L2-normalized BGE-small embeddings, shape ``(len(sentences), dim)``.
        Must be normalized so dot product equals cosine similarity.
    sim_threshold : float
        Cosine threshold below which we start a new chunk.
    max_chars : int
        Hard cap on chunk character length.
    min_chars : int
        Minimum chunk length; shorter chunks are dropped.

    Returns
    -------
    list[str]
        Semantically grouped chunks in document order.
    """
    if not sentences:
        return []
    assert embeddings.shape[0] == len(sentences), \
        "embeddings rows must match sentence count"

    chunks: list[str] = []
    cur_text: list[str] = []
    cur_chars = 0
    cur_mean: np.ndarray | None = None
    cur_count = 0

    for sent, emb in zip(sentences, embeddings):
        if cur_count == 0:
            # Start new chunk
            cur_text = [sent]
            cur_chars = len(sent)
            cur_mean = emb.copy()
            cur_count = 1
            continue

        sim = float(np.dot(cur_mean, emb))  # cos = dot for L2-normalized vectors
        would_overflow = (cur_chars + len(sent) + 1) > max_chars

        if sim >= sim_threshold and not would_overflow:
            # Stay in current chunk; update running mean
            cur_text.append(sent)
            cur_chars += len(sent) + 1
            cur_mean = (cur_mean * cur_count + emb) / (cur_count + 1)
            cur_count += 1
        else:
            # Close current chunk
            joined = " ".join(cur_text)
            if len(joined) >= min_chars:
                chunks.append(joined)
            # Start new chunk with this sentence
            cur_text = [sent]
            cur_chars = len(sent)
            cur_mean = emb.copy()
            cur_count = 1

    # Flush trailing chunk
    if cur_count > 0:
        joined = " ".join(cur_text)
        if len(joined) >= min_chars:
            chunks.append(joined)

    return chunks
