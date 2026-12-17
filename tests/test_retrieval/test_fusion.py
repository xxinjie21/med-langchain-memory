"""RRF 融合单元测试：排序、k 的作用、重复项、平局与非法参数。"""

from __future__ import annotations

import pytest

from medmemory.retrieval.fusion import FusedHit, reciprocal_rank_fusion


def _ids(hits: list[FusedHit]) -> list[str]:
    return [hit.doc_id for hit in hits]


def test_single_channel_keeps_order_and_scores_by_rank() -> None:
    """单通道：顺序不变，得分为 1/(k+rank)。"""
    hits = reciprocal_rank_fusion({"keyword": ["d1", "d2", "d3"]})

    assert _ids(hits) == ["d1", "d2", "d3"]
    assert hits[0].score == pytest.approx(1 / 61)
    assert hits[1].score == pytest.approx(1 / 62)
    assert hits[0].ranks == {"keyword": 1}


def test_documents_ranked_by_multiple_channels_are_boosted() -> None:
    """多通道：被两个通道同时排在前面的文档总分更高。"""
    hits = reciprocal_rank_fusion({"a": ["d1", "d2", "d3"], "b": ["d2", "d3"]})

    assert _ids(hits) == ["d2", "d3", "d1"]
    assert hits[0].ranks == {"a": 2, "b": 1}


def test_k_controls_head_emphasis() -> None:
    """k 越小，头部排名的得分优势越大。"""
    small = reciprocal_rank_fusion({"a": ["d1", "d2"]}, k=0)
    large = reciprocal_rank_fusion({"a": ["d1", "d2"]}, k=60)

    assert small[0].score == pytest.approx(1.0)
    assert small[0].score - small[1].score > large[0].score - large[1].score


def test_duplicate_document_in_one_channel_counts_once() -> None:
    """同一通道的重复文档只按首次（最好）排名计分。"""
    hits = reciprocal_rank_fusion({"a": ["d1", "d1", "d2"]})

    assert hits[0].doc_id == "d1"
    assert hits[0].ranks == {"a": 1}
    assert hits[1].ranks == {"a": 3}


def test_ties_break_by_document_id() -> None:
    """得分与最好排名都相同时按文档 ID 字典序，保证输出确定。"""
    hits = reciprocal_rank_fusion({"a": ["d2"], "b": ["d1"]})

    assert hits[0].score == hits[1].score
    assert _ids(hits) == ["d1", "d2"]


def test_empty_rankings_yield_no_hits() -> None:
    """空输入与空通道都返回空结果。"""
    assert reciprocal_rank_fusion({}) == []
    assert reciprocal_rank_fusion({"a": []}) == []


def test_negative_k_is_rejected() -> None:
    """边界：k 为负数时分母可能非正，必须拒绝。"""
    with pytest.raises(ValueError, match="k"):
        reciprocal_rank_fusion({"a": ["d1"]}, k=-1)
