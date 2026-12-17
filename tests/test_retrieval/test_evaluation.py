"""召回评测指标单元测试：recall@k、RR、nDCG@k、平均值与边界。"""

from __future__ import annotations

import math

import pytest

from medmemory.retrieval.evaluation import (
    RankingMetrics,
    evaluate_ranking,
    mean_metrics,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k_counts_relevant_documents_in_prefix() -> None:
    """前 k 个里命中的相关文档占全部相关文档的比例。"""
    ranked = ["d1", "d2", "d3", "d4"]
    relevant = {"d2", "d4"}

    assert recall_at_k(ranked, relevant, k=2) == 0.5
    assert recall_at_k(ranked, relevant, k=4) == 1.0


def test_recall_at_k_without_relevant_documents_is_zero() -> None:
    """边界：没有相关文档时不抬高平均值。"""
    assert recall_at_k(["d1"], set(), k=3) == 0.0


def test_recall_at_k_rejects_non_positive_k() -> None:
    """边界：k 必须为正整数。"""
    with pytest.raises(ValueError, match="k"):
        recall_at_k(["d1"], {"d1"}, k=0)


def test_reciprocal_rank_uses_first_relevant_position() -> None:
    """RR 只看第一个相关文档的排名。"""
    assert reciprocal_rank(["d1", "d2", "d3"], {"d2", "d3"}) == pytest.approx(0.5)
    assert reciprocal_rank(["d1", "d2"], {"d3"}) == 0.0


def test_ndcg_at_k_rewards_early_hits() -> None:
    """理想排序为 1；命中越靠后折损越大；k 之外不计分。"""
    relevant = {"d2", "d4"}

    assert ndcg_at_k(["d2", "d4"], relevant, k=2) == pytest.approx(1.0)
    assert ndcg_at_k(["d1", "d2", "d4"], relevant, k=3) == pytest.approx(
        (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    )
    assert ndcg_at_k(["d1", "d3", "d2"], relevant, k=2) == 0.0


def test_ndcg_at_k_without_relevant_documents_is_zero() -> None:
    """边界：没有相关文档时不抬高平均值。"""
    assert ndcg_at_k(["d1"], set(), k=3) == 0.0


def test_ndcg_at_k_rejects_non_positive_k() -> None:
    """边界：k 必须为正整数。"""
    with pytest.raises(ValueError, match="k"):
        ndcg_at_k(["d1"], {"d1"}, k=0)


def test_evaluate_ranking_combines_metrics() -> None:
    """一次算齐三项指标。"""
    metrics = evaluate_ranking(["d1", "d2"], {"d2"}, k=1)

    assert metrics == RankingMetrics(recall_at_k=0.0, reciprocal_rank=0.5, ndcg_at_k=0.0)


def test_mean_metrics_averages_rows_and_handles_empty() -> None:
    """平均值按行数归一；空列表返回全 0。"""
    rows = [
        RankingMetrics(recall_at_k=1.0, reciprocal_rank=1.0),
        RankingMetrics(recall_at_k=0.0, reciprocal_rank=0.5),
    ]

    mean = mean_metrics(rows)

    assert mean.recall_at_k == pytest.approx(0.5)
    assert mean.reciprocal_rank == pytest.approx(0.75)
    assert mean_metrics([]) == RankingMetrics(recall_at_k=0.0, reciprocal_rank=0.0)
