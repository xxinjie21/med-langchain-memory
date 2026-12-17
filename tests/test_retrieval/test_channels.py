"""召回通道单元测试：向量、关键词、实体、新近度及候选校验。"""

from __future__ import annotations

import pytest

from medmemory.retrieval.channels import (
    EntityChannel,
    KeywordChannel,
    RecallItem,
    RecallQuery,
    RecencyChannel,
    VectorChannel,
)


# ---------------------------------------------------------------------- #
# 向量通道
# ---------------------------------------------------------------------- #
def test_vector_channel_orders_by_cosine_similarity() -> None:
    """按余弦相似度降序；相似度非正的候选被过滤。"""
    items = [
        RecallItem(doc_id="d1", text="a", embedding=(1.0, 0.0)),
        RecallItem(doc_id="d2", text="b", embedding=(0.9, 0.1)),
        RecallItem(doc_id="d3", text="c", embedding=(0.0, 1.0)),
    ]
    channel = VectorChannel(embed_query=lambda _: [1.0, 0.0])

    assert channel.rank(RecallQuery(text="血压"), items) == ["d1", "d2"]


def test_vector_channel_embeds_text_when_vector_missing() -> None:
    """候选没有预计算向量时回退到 embed_text。"""
    items = [RecallItem(doc_id="d1", text="高血压"), RecallItem(doc_id="d2", text="糖尿病")]
    vocabulary = {"高血压": [1.0, 0.0], "糖尿病": [0.0, 1.0]}
    channel = VectorChannel(
        embed_query=lambda _: [1.0, 0.0],
        embed_text=vocabulary.__getitem__,
    )

    assert channel.rank(RecallQuery(text="血压"), items) == ["d1"]


def test_vector_channel_requires_query_text() -> None:
    """没有查询文本时该通道不可用。"""
    channel = VectorChannel(embed_query=lambda _: [1.0])

    assert channel.rank(RecallQuery(), [RecallItem(doc_id="d1", embedding=(1.0,))]) == []


def test_vector_channel_skips_zero_vectors() -> None:
    """零向量无法归一化，不参与排序。"""
    items = [
        RecallItem(doc_id="d1", embedding=(0.0, 0.0)),
        RecallItem(doc_id="d2", embedding=(1.0, 0.0)),
    ]
    channel = VectorChannel(embed_query=lambda _: [1.0, 0.0])

    assert channel.rank(RecallQuery(text="q"), items) == ["d2"]


def test_vector_channel_rejects_dimension_mismatch() -> None:
    """边界：查询与候选向量维度不一致时显式报错，而不是静默截断。"""
    channel = VectorChannel(embed_query=lambda _: [1.0, 0.0])

    with pytest.raises(ValueError, match="dimension"):
        channel.rank(RecallQuery(text="q"), [RecallItem(doc_id="d1", embedding=(1.0,))])


# ---------------------------------------------------------------------- #
# 关键词通道
# ---------------------------------------------------------------------- #
def test_keyword_channel_ranks_by_bm25() -> None:
    """文本命中的候选排在前面。"""
    items = [RecallItem(doc_id="d1", text="头晕三天"), RecallItem(doc_id="d2", text="高血压")]

    assert KeywordChannel().rank(RecallQuery(text="头晕"), items) == ["d1"]


def test_keyword_channel_without_query_text_is_unavailable() -> None:
    """没有查询文本时该通道不可用。"""
    assert KeywordChannel().rank(RecallQuery(), [RecallItem(doc_id="d1", text="头晕")]) == []


# ---------------------------------------------------------------------- #
# 实体通道
# ---------------------------------------------------------------------- #
def test_entity_channel_orders_by_overlap_count() -> None:
    """重合实体越多排名越靠前。"""
    items = [
        RecallItem(doc_id="d1", entities=("高血压",)),
        RecallItem(doc_id="d2", entities=("高血压", "糖尿病")),
        RecallItem(doc_id="d3", entities=("胃炎",)),
    ]
    query = RecallQuery(entities=("高血压", "糖尿病"))

    assert EntityChannel().rank(query, items) == ["d2", "d1"]


def test_entity_channel_without_query_entities_is_unavailable() -> None:
    """没有查询实体时该通道不可用（本库不做实体抽取）。"""
    items = [RecallItem(doc_id="d1", entities=("高血压",))]

    assert EntityChannel().rank(RecallQuery(), items) == []


# ---------------------------------------------------------------------- #
# 新近度通道
# ---------------------------------------------------------------------- #
def test_recency_channel_orders_by_updated_at_desc() -> None:
    """按更新时间从新到旧。"""
    items = [
        RecallItem(doc_id="d1", updated_at=100),
        RecallItem(doc_id="d2", updated_at=300),
        RecallItem(doc_id="d3", updated_at=200),
    ]

    assert RecencyChannel().rank(RecallQuery(), items) == ["d2", "d3", "d1"]


def test_recency_channel_without_timestamps_is_unavailable() -> None:
    """全部候选都没有时间戳时该通道不可用。"""
    assert RecencyChannel().rank(RecallQuery(), [RecallItem(doc_id="d1")]) == []


# ---------------------------------------------------------------------- #
# 候选校验
# ---------------------------------------------------------------------- #
def test_recall_item_rejects_blank_doc_id() -> None:
    """边界：文档 ID 不能为空。"""
    with pytest.raises(ValueError, match="doc_id"):
        RecallItem(doc_id=" ")


def test_recall_item_rejects_negative_timestamp() -> None:
    """边界：时间戳不能为负。"""
    with pytest.raises(ValueError, match="updated_at"):
        RecallItem(doc_id="d1", updated_at=-1)
