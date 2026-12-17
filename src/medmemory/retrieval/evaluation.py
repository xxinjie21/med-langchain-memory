"""召回评测指标：recall@k、MRR 与 nDCG@k（纯标准库）。

供离线对比脚本与单元测试复用：给定一个排序列表与相关文档集合，
计算 ``recall@k``（前 k 个里命中的相关文档占全部相关文档的比例）、
``MRR``（第一个相关文档排名的倒数）与 ``nDCG@k``（二元相关性下的归一化折损累计增益）。

没有相关文档时三项指标均记为 0，避免用「无答案」的查询抬高平均值。
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class RankingMetrics:
    """一次排序的评测结果。

    Attributes:
        recall_at_k: 前 k 个结果命中相关文档的比例。
        reciprocal_rank: 第一个相关文档排名的倒数（未命中为 0）。
        ndcg_at_k: 二元相关性下前 k 个结果的归一化折损累计增益（未命中为 0）。
    """

    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float = 0.0


def recall_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    """计算 ``recall@k``。

    Args:
        ranked: 按相关性降序排列的文档 ID。
        relevant: 相关文档 ID 集合。
        k: 截断位置，必须为正整数。

    Returns:
        前 ``k`` 个结果中命中的相关文档数 / 相关文档总数；无相关文档时为 0。

    Raises:
        ValueError: ``k`` 不是正整数时。
    """
    if k <= 0:
        raise ValueError("k must be a positive integer")
    wanted = set(relevant)
    if not wanted:
        return 0.0
    hits = len(wanted.intersection(ranked[:k]))
    return hits / len(wanted)


def reciprocal_rank(ranked: Sequence[str], relevant: Collection[str]) -> float:
    """计算单个查询的 RR（第一个相关文档排名的倒数）。

    Args:
        ranked: 按相关性降序排列的文档 ID。
        relevant: 相关文档 ID 集合。

    Returns:
        第一个相关文档的 ``1 / rank``；未命中时为 0。
    """
    wanted = set(relevant)
    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in wanted:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    """计算二元相关性下的 ``nDCG@k``。

    命中记增益 1，折损因子为 ``log2(rank + 1)``；理想排序取相关文档全部
    排在最前时的 DCG，因此结果落在 ``[0, 1]``。

    Args:
        ranked: 按相关性降序排列的文档 ID。
        relevant: 相关文档 ID 集合。
        k: 截断位置，必须为正整数。

    Returns:
        归一化折损累计增益；无相关文档时为 0。

    Raises:
        ValueError: ``k`` 不是正整数时。
    """
    if k <= 0:
        raise ValueError("k must be a positive integer")
    wanted = set(relevant)
    if not wanted:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranked[:k], start=1)
        if doc_id in wanted
    )
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(wanted), k) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate_ranking(
    ranked: Sequence[str],
    relevant: Collection[str],
    *,
    k: int,
) -> RankingMetrics:
    """一次算齐 ``recall@k``、MRR 分量与 ``nDCG@k``。"""
    return RankingMetrics(
        recall_at_k=recall_at_k(ranked, relevant, k),
        reciprocal_rank=reciprocal_rank(ranked, relevant),
        ndcg_at_k=ndcg_at_k(ranked, relevant, k),
    )


def mean_metrics(rows: Sequence[RankingMetrics]) -> RankingMetrics:
    """对多组评测结果逐项取算术平均；空列表返回全 0。"""
    if not rows:
        return RankingMetrics(recall_at_k=0.0, reciprocal_rank=0.0, ndcg_at_k=0.0)
    total = len(rows)
    return RankingMetrics(
        recall_at_k=sum(row.recall_at_k for row in rows) / total,
        reciprocal_rank=sum(row.reciprocal_rank for row in rows) / total,
        ndcg_at_k=sum(row.ndcg_at_k for row in rows) / total,
    )
