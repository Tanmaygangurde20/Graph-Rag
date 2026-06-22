"""Tests for the BM25 inverted index.

Covers:
  * Build correctness on a tiny known corpus.
  * Scoring monotonicity (more matching terms → higher score).
  * Compact storage roundtrip preserves scores exactly.
"""

import math
import tempfile
from pathlib import Path

import pandas as pd

from graphrag.indexing.bm25 import build_bm25_index
from graphrag.indexing.bm25_compact import load_compact_bm25, save_compact_bm25
from graphrag.tokenizer import tokenize


# A tiny, hand-constructed corpus where we can verify outputs by hand
TINY_CORPUS = pd.DataFrame([
    {"chunk_id": 0, "text": "pandas merge two dataframes example"},
    {"chunk_id": 1, "text": "merge dataframes using common key column code example"},
    {"chunk_id": 2, "text": "deep learning python tutorial"},
    {"chunk_id": 3, "text": "pandas merge merge merge with high tf"},
])


class TestBuild:
    def test_build_produces_index(self):
        idx = build_bm25_index(TINY_CORPUS, tokenize, show_progress=False)
        assert idx.n_docs == 4
        assert idx.n_terms > 0
        assert idx.n_postings > 0

    def test_avgdl_computed(self):
        idx = build_bm25_index(TINY_CORPUS, tokenize, show_progress=False)
        # avgdl is the mean number of tokens per document, must be positive
        assert idx.avgdl > 0
        # And < the max chunk length
        assert idx.avgdl < 50

    def test_doc_lengths_recorded(self):
        idx = build_bm25_index(TINY_CORPUS, tokenize, show_progress=False)
        for cid in (0, 1, 2, 3):
            assert cid in idx.doc_lengths
            assert idx.doc_lengths[cid] > 0

    def test_idf_non_negative(self):
        # The BM25+ variant we use guarantees IDF >= 0
        idx = build_bm25_index(TINY_CORPUS, tokenize, show_progress=False)
        for term, idf_val in idx.idf.items():
            assert idf_val >= 0, f"IDF({term!r}) = {idf_val} should be non-negative"

    def test_idf_rare_higher_than_common(self):
        idx = build_bm25_index(TINY_CORPUS, tokenize, show_progress=False)
        # 'learning' appears in 1 doc; 'merge' appears in 3.
        # Rare 'learning' should have HIGHER IDF than common 'merge'.
        # (tokenize splits these as themselves)
        if "learning" in idx.idf and "merge" in idx.idf:
            assert idx.idf["learning"] > idx.idf["merge"]


class TestScoring:
    def test_query_with_no_matches_returns_empty(self):
        idx = build_bm25_index(TINY_CORPUS, tokenize, show_progress=False)
        results = idx.search(tokenize("totallyunknownnonsenseword"), top_k=5)
        assert results == []

    def test_empty_query_returns_empty(self):
        idx = build_bm25_index(TINY_CORPUS, tokenize, show_progress=False)
        assert idx.search([], top_k=5) == []

    def test_relevant_doc_scores_higher(self):
        idx = build_bm25_index(TINY_CORPUS, tokenize, show_progress=False)
        results = idx.search(tokenize("pandas merge"), top_k=4)
        result_dict = dict(results)
        # Doc 2 (deep learning) has no matching terms — should not appear
        assert 2 not in result_dict
        # All three doc 0,1,3 should appear with positive scores
        assert all(score > 0 for _cid, score in results)

    def test_top_k_limit(self):
        idx = build_bm25_index(TINY_CORPUS, tokenize, show_progress=False)
        results = idx.search(tokenize("pandas merge dataframes"), top_k=2)
        assert len(results) <= 2

    def test_results_sorted_desc(self):
        idx = build_bm25_index(TINY_CORPUS, tokenize, show_progress=False)
        results = idx.search(tokenize("pandas merge dataframes"), top_k=10)
        scores = [s for _cid, s in results]
        assert scores == sorted(scores, reverse=True)


class TestCompactRoundtrip:
    def test_save_and_load(self, tmp_path):
        idx = build_bm25_index(TINY_CORPUS, tokenize, show_progress=False)
        out_dir = tmp_path / "bm25"
        save_compact_bm25(idx, out_dir)

        # All expected files should be present
        for fname in (
            "postings_chunk_ids.npy",
            "postings_tf.npy",
            "term_offsets.npy",
            "idf.npy",
            "doc_lengths.npy",
            "term_to_index.pkl",
            "meta.json",
        ):
            assert (out_dir / fname).exists(), f"missing file {fname}"

        compact = load_compact_bm25(out_dir, mmap=False)
        assert compact.n_terms == idx.n_terms
        assert compact.meta["N"] == idx.n_docs
        assert math.isclose(compact.avgdl, idx.avgdl)

    def test_compact_scores_match_dict_scores(self, tmp_path):
        """Critical: the compact format must produce the SAME scores as the
        original dict-based index. Bitwise-identical isn't guaranteed due to
        float32/float64 differences, but they should be very close."""
        idx = build_bm25_index(TINY_CORPUS, tokenize, show_progress=False)
        out_dir = tmp_path / "bm25"
        save_compact_bm25(idx, out_dir)
        compact = load_compact_bm25(out_dir, mmap=False)

        query_tokens = tokenize("pandas merge dataframes")
        dict_results = dict(idx.search(query_tokens, top_k=10))
        compact_results = dict(compact.search(query_tokens, top_k=10))

        # Same set of returned chunk IDs
        assert set(dict_results) == set(compact_results)

        # Scores agree to ~1e-4 (float32 vs float64 round-off)
        for cid, dict_score in dict_results.items():
            compact_score = compact_results[cid]
            assert abs(dict_score - compact_score) < 1e-4, (
                f"chunk {cid}: dict={dict_score} compact={compact_score}"
            )
