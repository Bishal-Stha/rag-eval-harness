"""Unit tests for hand-implemented retrieval metrics on toy rankings."""

import pytest

from harness.retrieval_metrics import (
    all_hits_at_k,
    compute_retrieval_summary,
    deduplicate_ranked_ids,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_hit_at_k_toy_rankings() -> None:
    ranked = ["d1", "d2", "d3", "d4", "d5"]
    assert hit_at_k(ranked, ["d1"], 1) == 1.0
    assert hit_at_k(ranked, ["d3"], 1) == 0.0
    assert hit_at_k(ranked, ["d3"], 3) == 1.0
    assert hit_at_k(ranked, ["d5"], 3) == 0.0
    assert hit_at_k(ranked, ["d5"], 5) == 1.0
    assert hit_at_k(ranked, ["d9"], 5) == 0.0


def test_hit_at_k_edge_cases() -> None:
    assert hit_at_k([], ["d1"], 3) == 0.0
    assert hit_at_k(["d1", "d2"], [], 3) == 0.0
    with pytest.raises(ValueError):
        hit_at_k(["d1"], ["d1"], 0)


def test_reciprocal_rank_hand_computed() -> None:
    assert reciprocal_rank(["a", "b", "c"], ["a"]) == pytest.approx(1.0)
    assert reciprocal_rank(["a", "b", "c"], ["b"]) == pytest.approx(0.5)
    assert reciprocal_rank(["a", "b", "c"], ["c"]) == pytest.approx(1.0 / 3.0)
    assert reciprocal_rank(["a", "b", "c"], ["b", "c"]) == pytest.approx(0.5)
    assert reciprocal_rank(["a", "b", "c"], ["z"]) == pytest.approx(0.0)
    assert reciprocal_rank(["a", "b"], []) == pytest.approx(0.0)


def test_recall_and_all_hits_for_multi_hop() -> None:
    ranked = ["d1", "d2", "d3", "d4", "d5"]
    assert recall_at_k(ranked, ["d2", "d4"], 3) == pytest.approx(0.5)
    assert recall_at_k(ranked, ["d2", "d4"], 5) == pytest.approx(1.0)
    assert all_hits_at_k(ranked, ["d2", "d4"], 3) == 0.0
    assert all_hits_at_k(ranked, ["d2", "d4"], 5) == 1.0


def test_deduplicate_ranked_ids_preserves_order() -> None:
    assert deduplicate_ranked_ids(["d2", "d1", "d2", "d3", "d1"]) == ["d2", "d1", "d3"]


def test_compute_retrieval_summary_matches_hand_math() -> None:
    # q1: relevant d1 at rank 1 -> Hit@1=1, Hit@3=1, Hit@5=1, RR=1.0
    # q2: relevant d3 at rank 3 -> Hit@1=0, Hit@3=1, Hit@5=1, RR=1/3
    # q3: relevant d5, d6; d5 at rank 5, d6 absent -> Hit@1=0, Hit@3=0, Hit@5=1, RR=1/5, Recall@5=0.5, AllHits@5=0
    # q4: relevant d9 absent -> all 0
    # q5: unanswerable ([]) -> excluded
    pairs = [
        (["d1", "d2", "d3", "d4", "d5"], ["d1"]),
        (["d1", "d2", "d3", "d4", "d5"], ["d3"]),
        (["d1", "d2", "d3", "d4", "d5"], ["d5", "d6"]),
        (["d1", "d2", "d3", "d4", "d5"], ["d9"]),
        (["d1", "d2"], []),
    ]
    summary = compute_retrieval_summary(pairs, ks=(1, 3, 5))
    assert summary["n_queries"] == 4.0
    assert summary["hit_rate@1"] == pytest.approx(1.0 / 4.0)
    assert summary["hit_rate@3"] == pytest.approx(2.0 / 4.0)
    assert summary["hit_rate@5"] == pytest.approx(3.0 / 4.0)
    assert summary["mrr"] == pytest.approx((1.0 + 1 / 3 + 1 / 5 + 0.0) / 4.0)
    assert summary["recall@5"] == pytest.approx((1.0 + 1.0 + 0.5 + 0.0) / 4.0)
    assert summary["all_hits@5"] == pytest.approx(2.0 / 4.0)


def test_compute_retrieval_summary_handles_empty_or_all_unanswerable() -> None:
    summary = compute_retrieval_summary([(["d1"], []), (["d2"], [])])
    assert summary["n_queries"] == 0.0
    assert summary["mrr"] == 0.0
    assert summary["hit_rate@5"] == 0.0
