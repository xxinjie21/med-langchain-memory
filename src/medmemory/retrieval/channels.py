"""召回通道：向量、BM25 关键词、实体、新近度。

每个通道实现 :class:`RecallChannel` 契约：输入一次查询与候选记忆，
返回按相关性降序排列的文档 ID 列表。通道不负责融合，也不访问存储；
任一通道不可用（没有查询文本、没有实体、没有时间戳等）时返回空列表，
由 :class:`~medmemory.retrieval.hybrid.HybridRecall` 跳过。

本模块不做实体抽取：实体标签由写入方放进 ``metadata``，查询实体由调用方给出。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from .bm25 import BM25Config, bm25_scores


@dataclass(frozen=True)
class RecallItem:
    """参与召回的一条候选记忆。

    Attributes:
        doc_id: 文档 ID（非空）。
        text: 文本字段，供关键词 / 向量通道使用。
        entities: 实体标签，供实体通道使用（调用方或写入方提供）。
        updated_at: 最后更新时间（epoch 毫秒），供新近度通道排序。
        embedding: 预计算的向量；为空时向量通道可回退到 ``embed_text``。
    """

    doc_id: str
    text: str = ""
    entities: tuple[str, ...] = ()
    updated_at: int = 0
    embedding: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not self.doc_id.strip():
            raise ValueError("doc_id must not be blank")
        if self.updated_at < 0:
            raise ValueError("updated_at must be non-negative")


@dataclass(frozen=True)
class RecallQuery:
    """一次召回请求。

    Attributes:
        text: 查询文本。
        entities: 查询实体（由调用方给出，本库不做抽取）。
    """

    text: str = ""
    entities: tuple[str, ...] = ()


class RecallChannel(Protocol):
    """召回通道契约。"""

    def rank(self, query: RecallQuery, items: Sequence[RecallItem]) -> list[str]:
        """返回按相关性降序排列的文档 ID 列表。"""
        ...


def _normalize_vector(vector: Sequence[float]) -> tuple[float, ...] | None:
    """把向量转成单位向量；空向量或零向量返回 ``None``。"""
    values = tuple(float(value) for value in vector)
    if not values:
        return None
    norm = math.sqrt(math.fsum(value * value for value in values))
    if norm == 0:
        return None
    return tuple(value / norm for value in values)


def _sorted_by_score(scored: list[tuple[float, str]]) -> list[str]:
    """按「得分降序、文档 ID 升序」输出文档 ID。"""
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [doc_id for _, doc_id in scored]


@dataclass(frozen=True)
class VectorChannel:
    """向量相似度通道：查询与候选的余弦相似度排序。

    Attributes:
        embed_query: 查询嵌入函数（必填）。
        embed_text: 候选嵌入函数；候选自带 ``embedding`` 时不会调用。
    """

    embed_query: Callable[[str], Sequence[float]]
    embed_text: Callable[[str], Sequence[float]] | None = None

    def rank(self, query: RecallQuery, items: Sequence[RecallItem]) -> list[str]:
        """按余弦相似度降序返回文档 ID；相似度非正的候选不参与排序。"""
        if not query.text.strip():
            return []
        query_vector = _normalize_vector(self.embed_query(query.text))
        if query_vector is None:
            return []
        scored: list[tuple[float, str]] = []
        embedded: dict[str, tuple[float, ...] | None] = {}
        for item in items:
            vector = item.embedding
            if vector is None and self.embed_text is not None:
                if item.text not in embedded:
                    embedded[item.text] = _normalize_vector(self.embed_text(item.text))
                vector = embedded[item.text]
            if vector is None:
                continue
            item_vector = _normalize_vector(vector)
            if item_vector is None:
                continue
            if len(item_vector) != len(query_vector):
                raise ValueError(
                    f"embedding dimension mismatch for {item.doc_id!r}: "
                    f"query {len(query_vector)}, item {len(item_vector)}"
                )
            similarity = math.fsum(
                left * right for left, right in zip(query_vector, item_vector, strict=True)
            )
            if similarity > 0:
                scored.append((similarity, item.doc_id))
        return _sorted_by_score(scored)


@dataclass(frozen=True)
class KeywordChannel:
    """BM25 关键词通道：只使用候选的文本字段。

    Attributes:
        bm25: BM25 参数。
    """

    bm25: BM25Config = field(default_factory=BM25Config)

    def rank(self, query: RecallQuery, items: Sequence[RecallItem]) -> list[str]:
        """按 BM25 得分降序返回文档 ID；得分为 0 的候选不参与排序。"""
        if not query.text.strip() or not items:
            return []
        scores = bm25_scores(query.text, [item.text for item in items], config=self.bm25)
        scored = [
            (score, item.doc_id) for score, item in zip(scores, items, strict=True) if score > 0
        ]
        return _sorted_by_score(scored)


def _entity_set(entities: Sequence[str]) -> set[str]:
    """归一化实体标签：去空白、转小写、去重。"""
    return {entity.strip().casefold() for entity in entities if entity.strip()}


@dataclass(frozen=True)
class EntityChannel:
    """实体通道：查询实体与候选实体标签的重合数量排序。

    没有查询实体时该通道不可用（返回空列表）；候选没有实体标签时自然不参与。
    """

    def rank(self, query: RecallQuery, items: Sequence[RecallItem]) -> list[str]:
        """按重合实体数降序返回文档 ID。"""
        wanted = _entity_set(query.entities)
        if not wanted:
            return []
        scored: list[tuple[float, str]] = []
        for item in items:
            matched = len(wanted & _entity_set(item.entities))
            if matched:
                scored.append((float(matched), item.doc_id))
        return _sorted_by_score(scored)


@dataclass(frozen=True)
class RecencyChannel:
    """新近度通道：按 ``updated_at`` 从新到旧排序。

    全部候选都缺少时间戳（``updated_at == 0``）时视为不可用。
    """

    def rank(self, query: RecallQuery, items: Sequence[RecallItem]) -> list[str]:
        """按更新时间降序返回文档 ID，同一时间戳按文档 ID 字典序。"""
        del query  # 新近度与查询内容无关
        fresh = [item for item in items if item.updated_at > 0]
        fresh.sort(key=lambda item: (-item.updated_at, item.doc_id))
        return [item.doc_id for item in fresh]
