"""Tests for Reciprocal Rank Fusion.

The key invariants we test:
  * RRF is scale-free (different score magnitudes don't matter).
  * A chunk in both rankers' lists gets two contributions.
  * A chunk in neither list is dropped.
  * Output is sorted by rrf_score descending.
"""

import math

from graphrag.query.rrf import hybrid_search_rrf, reciprocal_rank_fusion


class TestBasicFusion:
    def test_chunk_in_both_lists_gets_two_contributions(self):
        # Chunk 10 is rank 1 in both lists; should get 2 * 1/(60+1) = 0.0328
        bm25 = [(10, 25.0), (20, 10.0), (30, 5.0)]
        dense = [(10, 0.9), (40, 0.8), (50, 0.7)]
        fused = reciprocal_rank_fusion([bm25, dense], top_k=10)
        top = fused[0]
        assert top["chunk_id"] == 10
        # 2 * 1/61
        expected = 2.0 / 61.0
        assert math.isclose(top["rrf_score"], expected, rel_tol=1e-6)

    def test_chunk_in_only_one_list_gets_one_contribution(self):
        bm25 = [(10, 25.0), (20, 10.0)]
        dense = [(30, 0.9), (40, 0.8)]
        fused = reciprocal_rank_fusion([bm25, dense], top_k=10)
        # All four chunks present
        ids = {f["chunk_id"] for f in fused}
        assert ids == {10, 20, 30, 40}
        # Each has exactly one contribution
        chunk_10 = next(f for f in fused if f["chunk_id"] == 10)
        assert math.isclose(chunk_10["rrf_score"], 1.0 / 61.0, rel_tol=1e-6)

    def test_sorted_descending(self):
        bm25 = [(10, 25.0), (20, 10.0), (30, 5.0)]
        dense = [(20, 0.9), (10, 0.8)]
        fused = reciprocal_rank_fusion([bm25, dense], top_k=10)
        scores = [f["rrf_score"] for f in fused]
        assert scores == sorted(scores, reverse=True)


class TestScaleFree:
    def test_score_magnitudes_dont_affect_outcome(self):
        # Two rankings with the SAME ranks but VERY different score scales.
        # RRF should produce identical fused output.
        bm25_small = [(10, 0.01), (20, 0.005), (30, 0.001)]
        bm25_huge = [(10, 1_000_000), (20, 500_000), (30, 100_000)]
        dense = [(10, 0.9), (40, 0.8)]

        fused_small = reciprocal_rank_fusion([bm25_small, dense], top_k=10)
        fused_huge = reciprocal_rank_fusion([bm25_huge, dense], top_k=10)

        small_ids = [f["chunk_id"] for f in fused_small]
        huge_ids = [f["chunk_id"] for f in fused_huge]
        assert small_ids == huge_ids


class TestEdgeCases:
    def test_empty_rankings(self):
        assert reciprocal_rank_fusion([[], []], top_k=10) == []

    def test_one_empty_one_full(self):
        fused = reciprocal_rank_fusion([[(1, 10.0)], []], top_k=10)
        assert len(fused) == 1
        assert fused[0]["chunk_id"] == 1

    def test_top_k_truncation(self):
        bm25 = [(i, 100.0 - i) for i in range(20)]
        dense = [(i, 0.99 - 0.01 * i) for i in range(20, 40)]
        fused = reciprocal_rank_fusion([bm25, dense], top_k=5)
        assert len(fused) == 5

    def test_custom_k_constant(self):
        # k=1 weights top ranks much more heavily than k=60
        bm25 = [(10, 25.0), (20, 10.0)]
        dense = [(10, 0.9), (20, 0.8)]
        fused_k1 = reciprocal_rank_fusion([bm25, dense], k=1, top_k=10)
        fused_k60 = reciprocal_rank_fusion([bm25, dense], k=60, top_k=10)

        # Top chunk in both, but its rank-1 contribution is bigger with k=1
        # (1/2 vs 1/61), so the gap to rank-2 is bigger with k=1.
        k1_gap = fused_k1[0]["rrf_score"] - fused_k1[1]["rrf_score"]
        k60_gap = fused_k60[0]["rrf_score"] - fused_k60[1]["rrf_score"]
        assert k1_gap > k60_gap


class TestHybridSearchRrf:
    def test_returns_expected_fields(self):
        bm25 = [(10, 25.0), (20, 10.0)]
        dense = [(10, 0.9), (30, 0.8)]
        fused = hybrid_search_rrf(bm25, dense, top_k=10)
        top = fused[0]
        # The convenience wrapper renames fields
        assert "chunk_id" in top
        assert "rrf_score" in top
        assert "bm25_rank" in top
        assert "dense_rank" in top
        assert "bm25_score" in top
        assert "dense_score" in top

    def test_rank_assignments(self):
        bm25 = [(10, 25.0), (20, 10.0), (30, 5.0)]
        dense = [(30, 0.9), (10, 0.8)]
        fused = hybrid_search_rrf(bm25, dense, top_k=10)
        by_id = {f["chunk_id"]: f for f in fused}

        # Chunk 10: BM25 rank 1, dense rank 2
        assert by_id[10]["bm25_rank"] == 1
        assert by_id[10]["dense_rank"] == 2

        # Chunk 30: BM25 rank 3, dense rank 1
        assert by_id[30]["bm25_rank"] == 3
        assert by_id[30]["dense_rank"] == 1

        # Chunk 20: BM25 only
        assert by_id[20]["bm25_rank"] == 2
        assert by_id[20]["dense_rank"] is None
        assert by_id[20]["dense_score"] is None
