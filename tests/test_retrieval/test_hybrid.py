"""混合召回引擎单元测试：融合、通道隔离、开关与截断。"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from medmemory.retrieval.channels import (
    KeywordChannel,
    RecallItem,
    RecallQuery,
    RecencyChannel,
)
from medmemory.retrieval.hybrid import (
    HybridRecall,
    HybridRecallConfig,
    default_channels,
)


def _items() -> list[RecallItem]:
    return [
        RecallItem(doc_id="d1", text="患者头晕三天", entities=("头晕",), updated_at=100),
        RecallItem(doc_id="d2", text="患者高血压十年", entities=("高血压",), updated_at=300),
        RecallItem(
            doc_id="d3", text="患者头晕伴高血压", entities=("头晕", "高血压"), updated_at=200
        ),
    ]


class _BrokenChannel:
    """总是抛异常，用于验证通道隔离。"""

    def rank(self, query: RecallQuery, items: Sequence[RecallItem]) -> list[str]:
        raise RuntimeError("通道故障")


class _GhostChannel:
    """返回不存在的文档 ID，用于验证过滤。"""

    def rank(self, query: RecallQuery, items: Sequence[RecallItem]) -> list[str]:
        return ["missing", "d1"]


class _SpyChannel:
    """记录是否被调用。"""

    def __init__(self) -> None:
        self.calls = 0

    def rank(self, query: RecallQuery, items: Sequence[RecallItem]) -> list[str]:
        self.calls += 1
        return [item.doc_id for item in reversed(items)]


def test_multiple_channels_are_fused() -> None:
    """关键词、实体、新近度三通道融合：三通道都命中的 d3 排第一。"""
    hybrid = HybridRecall(
        {
            "keyword": KeywordChannel(),
            "entity": default_channels()["entity"],
            "recency": RecencyChannel(),
        },
        HybridRecallConfig(enabled=True),
    )

    result = hybrid.recall(RecallQuery(text="头晕", entities=("高血压",)), _items())

    assert result.enabled is True
    assert result.doc_ids() == ["d3", "d2", "d1"]
    assert [outcome.name for outcome in result.channels] == ["keyword", "entity", "recency"]


def test_failing_channel_is_skipped() -> None:
    """单通道抛异常时其余通道照常融合，并记录错误。"""
    hybrid = HybridRecall(
        {"broken": _BrokenChannel(), "keyword": KeywordChannel()},
        HybridRecallConfig(enabled=True),
    )

    result = hybrid.recall(RecallQuery(text="头晕"), _items())

    assert result.doc_ids() == ["d1", "d3"]
    broken = next(outcome for outcome in result.channels if outcome.name == "broken")
    assert broken.error is not None
    assert "RuntimeError" in broken.error


def test_unknown_document_ids_are_ignored() -> None:
    """通道返回的未知文档 ID 被过滤，不会出现在结果里。"""
    hybrid = HybridRecall({"ghost": _GhostChannel()}, HybridRecallConfig(enabled=True))

    assert hybrid.recall(RecallQuery(), _items()).doc_ids() == ["d1"]


def test_disabled_returns_input_order_without_running_channels() -> None:
    """关闭时：不执行通道、不重排，按输入顺序返回。"""
    spy = _SpyChannel()
    hybrid = HybridRecall({"spy": spy}, HybridRecallConfig(enabled=False))

    result = hybrid.recall(RecallQuery(text="头晕"), _items())

    assert result.enabled is False
    assert result.doc_ids() == ["d1", "d2", "d3"]
    assert result.channels == ()
    assert spy.calls == 0


def test_limit_truncates_fused_hits() -> None:
    """limit 按融合后的顺序截断。"""
    hybrid = HybridRecall({"recency": RecencyChannel()}, HybridRecallConfig(enabled=True))

    assert hybrid.recall(RecallQuery(), _items(), limit=2).doc_ids() == ["d2", "d3"]


def test_non_positive_limit_is_rejected() -> None:
    """边界：limit 必须为正整数。"""
    hybrid = HybridRecall({"recency": RecencyChannel()})

    with pytest.raises(ValueError, match="limit"):
        hybrid.recall(RecallQuery(), _items(), limit=0)


def test_duplicate_items_are_deduplicated() -> None:
    """同一文档 ID 只保留首次出现的候选。"""
    hybrid = HybridRecall({"recency": RecencyChannel()}, HybridRecallConfig(enabled=True))
    items = [
        RecallItem(doc_id="d1", updated_at=1),
        RecallItem(doc_id="d1", updated_at=9),
    ]

    assert hybrid.recall(RecallQuery(), items).doc_ids() == ["d1"]


def test_default_channels_include_vector_only_with_embedder() -> None:
    """默认通道始终有 keyword/entity/recency；向量通道需注入嵌入函数。"""
    assert set(default_channels()) == {"keyword", "entity", "recency"}

    with_vector = default_channels(embed_query=lambda _: [1.0])

    assert set(with_vector) == {"vector", "keyword", "entity", "recency"}


def test_config_validation_and_properties() -> None:
    """边界：rrf_k 非负；引擎透出开关与 k。"""
    assert HybridRecallConfig().rrf_k == 60
    with pytest.raises(ValueError, match="rrf_k"):
        HybridRecallConfig(rrf_k=-1)

    hybrid = HybridRecall({}, HybridRecallConfig(enabled=True, rrf_k=10))
    assert hybrid.enabled is True
    assert hybrid.rrf_k == 10
    assert hybrid.channel_names == []
