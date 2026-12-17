"""混合召回引擎：多通道排序 + RRF 融合。

通道以 ``名称 -> RecallChannel`` 映射注入。单次召回中：

* 通道抛异常或返回空列表时只跳过该通道，其余通道照常参与融合；
* 通道返回的未知文档 ID 被过滤；
* 融合结果可用 ``limit`` 截断。

关闭总开关时不执行任何通道，按输入顺序原样返回，保证默认行为与原有召回一致。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from .channels import (
    EntityChannel,
    KeywordChannel,
    RecallChannel,
    RecallItem,
    RecallQuery,
    RecencyChannel,
    VectorChannel,
)
from .fusion import DEFAULT_RRF_K, FusedHit, reciprocal_rank_fusion


@dataclass(frozen=True)
class HybridRecallConfig:
    """混合召回配置。

    Attributes:
        enabled: 总开关；关闭时不重排、不执行通道。
        rrf_k: RRF 融合常数 k，非负。
    """

    enabled: bool = False
    rrf_k: int = DEFAULT_RRF_K

    def __post_init__(self) -> None:
        if self.rrf_k < 0:
            raise ValueError("rrf_k must be non-negative")


@dataclass(frozen=True)
class ChannelOutcome:
    """单个通道在一次召回中的执行结果。

    Attributes:
        name: 通道名。
        ranking: 过滤掉未知文档 ID 后的有序列表。
        error: 通道抛异常时的 ``异常类型: 信息``；正常执行时为 ``None``。
    """

    name: str
    ranking: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class HybridRecallResult:
    """混合召回结果。

    Attributes:
        enabled: 本次召回是否启用了融合。
        hits: 融合后的结果（关闭时为输入顺序、得分恒为 0）。
        channels: 各通道的执行结果；关闭时为空。
    """

    enabled: bool
    hits: tuple[FusedHit, ...] = ()
    channels: tuple[ChannelOutcome, ...] = ()

    def doc_ids(self) -> list[str]:
        """按结果顺序返回文档 ID。"""
        return [hit.doc_id for hit in self.hits]


def default_channels(
    *,
    embed_query: Callable[[str], Sequence[float]] | None = None,
    embed_text: Callable[[str], Sequence[float]] | None = None,
) -> dict[str, RecallChannel]:
    """装配默认通道集合。

    关键词、实体、新近度三个通道始终存在；向量通道只在注入查询嵌入函数时加入，
    否则该通道不可用（不会出现在融合里）。

    Args:
        embed_query: 查询嵌入函数。
        embed_text: 候选嵌入函数，仅在候选未预计算向量时使用。

    Returns:
        通道名 -> 通道实例。
    """
    channels: dict[str, RecallChannel] = {}
    if embed_query is not None:
        channels["vector"] = VectorChannel(embed_query=embed_query, embed_text=embed_text)
    channels["keyword"] = KeywordChannel()
    channels["entity"] = EntityChannel()
    channels["recency"] = RecencyChannel()
    return channels


def _dedupe(items: Sequence[RecallItem]) -> list[RecallItem]:
    """按文档 ID 去重，保留首次出现的候选。"""
    seen: set[str] = set()
    unique: list[RecallItem] = []
    for item in items:
        if item.doc_id in seen:
            continue
        seen.add(item.doc_id)
        unique.append(item)
    return unique


class HybridRecall:
    """混合召回引擎。

    Args:
        channels: 通道名 -> 通道实例。
        config: 融合配置；缺省关闭。
    """

    def __init__(
        self,
        channels: Mapping[str, RecallChannel],
        config: HybridRecallConfig | None = None,
    ) -> None:
        self._channels = dict(channels)
        self._config = config or HybridRecallConfig()

    @property
    def enabled(self) -> bool:
        """总开关当前是否打开。"""
        return self._config.enabled

    @property
    def rrf_k(self) -> int:
        """当前 RRF 常数。"""
        return self._config.rrf_k

    @property
    def channel_names(self) -> list[str]:
        """已注入的通道名（按注入顺序）。"""
        return list(self._channels)

    def recall(
        self,
        query: RecallQuery,
        items: Sequence[RecallItem],
        *,
        limit: int | None = None,
    ) -> HybridRecallResult:
        """执行混合召回。

        Args:
            query: 查询文本与查询实体。
            items: 候选记忆（重复文档 ID 只保留首次出现）。
            limit: 最多返回条数；``None`` 表示不截断。

        Returns:
            融合结果与各通道执行情况。

        Raises:
            ValueError: ``limit`` 不是正整数时。
        """
        if limit is not None and limit <= 0:
            raise ValueError("limit must be a positive integer or None")
        unique = _dedupe(items)
        if not self._config.enabled:
            selected = unique if limit is None else unique[:limit]
            return HybridRecallResult(
                enabled=False,
                hits=tuple(FusedHit(doc_id=item.doc_id, score=0.0, ranks={}) for item in selected),
            )

        known = {item.doc_id for item in unique}
        outcomes: list[ChannelOutcome] = []
        rankings: dict[str, list[str]] = {}
        for name, channel in self._channels.items():
            try:
                raw = channel.rank(query, unique)
            except Exception as exc:  # 单通道故障不得影响其它通道
                outcomes.append(ChannelOutcome(name=name, error=f"{type(exc).__name__}: {exc}"))
                continue
            ranking = [doc_id for doc_id in raw if doc_id in known]
            outcomes.append(ChannelOutcome(name=name, ranking=tuple(ranking)))
            if ranking:
                rankings[name] = ranking

        hits = reciprocal_rank_fusion(rankings, k=self._config.rrf_k)
        if limit is not None:
            hits = hits[:limit]
        return HybridRecallResult(
            enabled=True,
            hits=tuple(hits),
            channels=tuple(outcomes),
        )
