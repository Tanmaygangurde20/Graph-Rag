"""Dense embedding pipeline for chunks.

Uses BGE-small (or any sentence-transformers compatible model) to produce
L2-normalized 384-dim embeddings for all chunks. Saves embeddings + a parallel
``chunk_ids.npy`` array (because we length-sort before encoding, so the row
order does not match chunk_id).

At query time, dense retrieval is a single matrix multiplication::

    q_vec = bge.encode([query], normalize_embeddings=True)[0]
    scores = embeddings @ q_vec          # shape: (n_chunks,)
    top_rows = np.argpartition(-scores, top_k)[:top_k]
    top_chunk_ids = chunk_ids[top_rows]

At our scale (~200K chunks × 384 dim) this is ~30 ms on CPU. Below 10M chunks,
exact matmul beats approximate-NN libraries like FAISS for simplicity and
correctness.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["embed_chunks"]


def embed_chunks(
    chunks_df: pd.DataFrame,
    bge_model,  # SentenceTransformer instance (avoiding the import to keep this module light)
    out_dir: str | Path,
    *,
    variant_name: str = "v2_sentence",
    batch_size: int = 128,
    max_seq_length: int = 256,
    show_progress: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Embed all chunks for one variant and persist to disk.

    Parameters
    ----------
    chunks_df : pd.DataFrame
        Must contain ``chunk_id`` (int) and ``text`` (str) columns.
    bge_model : sentence_transformers.SentenceTransformer
        Pre-loaded model. We don't load it here so the caller can reuse one
        loaded model across multiple variants.
    out_dir : str | Path
        Directory to write ``embeddings.npy``, ``chunk_ids.npy``, ``meta.json``.
    variant_name : str
        Recorded in meta.json — informational only.
    batch_size : int
        Forward-pass batch size. 128 is comfortable on Tesla T4 with BGE-small.
    max_seq_length : int
        Truncation length for the tokenizer. BGE was trained at 512 but our
        chunks rarely exceed 1100 chars (~300 tokens). 256 captures most
        content and ~doubles encoding throughput.

    Returns
    -------
    embeddings : np.ndarray, shape (n_chunks, dim), dtype float32
        L2-normalized. Row order = length-descending order of chunks.
    chunk_ids : np.ndarray, shape (n_chunks,), dtype int32
        Maps row index → chunk_id. Required because of length-sorting.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bge_model.max_seq_length = max_seq_length
    n_chunks_initial = len(chunks_df)

    # Filter empty chunks (defensive; the chunker shouldn't produce these)
    df = chunks_df[chunks_df["text"].str.len() > 0].reset_index(drop=True)
    n_skipped = n_chunks_initial - len(df)

    # Sort by length DESCENDING — homogeneous-length batches minimize padding
    # waste, giving 2-3× throughput. The cost: row order != chunk_id order,
    # so we save chunk_ids as a parallel array.
    df = df.assign(_len=df["text"].str.len()).sort_values("_len", ascending=False).reset_index(drop=True)

    texts = df["text"].tolist()
    chunk_ids = df["chunk_id"].to_numpy(dtype=np.int32)

    embeds = bge_model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=True,  # L2-normalize → cosine = dot product
    ).astype(np.float32)

    # Sanity: L2 norm of first row should be ~1.0
    first_norm = float(np.linalg.norm(embeds[0]))
    assert 0.99 < first_norm < 1.01, f"BGE output not L2-normalized: ||first|| = {first_norm}"

    # Save
    np.save(out_dir / "embeddings.npy", embeds)
    np.save(out_dir / "chunk_ids.npy", chunk_ids)

    meta = {
        "variant": variant_name,
        "n_rows": int(embeds.shape[0]),
        "dim": int(embeds.shape[1]),
        "dtype": str(embeds.dtype),
        "n_skipped": int(n_skipped),
        "normalized": True,
        "max_seq_length": int(max_seq_length),
    }
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    return embeds, chunk_ids
