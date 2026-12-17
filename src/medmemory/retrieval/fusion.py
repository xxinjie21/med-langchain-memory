"""RRF（Reciprocal Rank Fusion）融合：把多个通道的有序列表合成一个总排序。

融合公式（``rank`` 从 1 起）::

    score(doc) = Σ 1 / (k + rank_i)

``k`` 越大，各通道头部排名的差距越平缓；``k`` 越小，头部排名优势越明显。
同一通道内重复出现的文档只按首次出现计分，不重复累加。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

#: RRF 默认常数 k（与 ``MED_MEMORY_RRF_K`` 的默认值一致）。
DEFAULT_RRF_K = 60


@dataclass(frozen=True)
class FusedHit:
    """融合后的一条召回结果。

    Attributes:
        doc_id: 文档 ID。
        score: RRF 融合得分。
        ranks: 通道名 -> 该文档在该通道中的排名（1 起）。
    """

    doc_id: str
    score: float
    ranks: dict[str, int]


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[str]],
    *,
    k: int = DEFAULT_RRF_K,
) -> list[FusedHit]:
    """按 RRF 融合多个通道的有序列表。

    Args:
        rankings: 通道名 -> 按相关性降序排列的文档 ID 列表。
        k: RRF 常数，必须非负。

    Returns:
        融合结果，按得分降序；得分相同时依次按「最好排名更靠前」「文档 ID 字典序」
        稳定排序，保证同一输入的输出完全确定。

    Raises:
        ValueError: ``k`` 为负数时。
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    for channel, ordered in rankings.items():
        seen: set[str] = set()
        for rank, doc_id in enumerate(ordered, start=1):
            if doc_id in seen:
                # 同一通道的重复项只保留首次（最好）排名。
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(doc_id, {})[channel] = rank
    ordered_ids = sorted(
        scores,
        key=lambda doc_id: (-scores[doc_id], min(ranks[doc_id].values()), doc_id),
    )
    return [
        FusedHit(doc_id=doc_id, score=scores[doc_id], ranks=dict(ranks[doc_id]))
        for doc_id in ordered_ids
    ]
