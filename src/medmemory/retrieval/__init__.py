"""混合召回层：多通道排序 + RRF 融合。

内置通道：

* ``vector``：向量余弦相似度（需调用方注入嵌入函数）；
* ``keyword``：BM25 文本相关性；
* ``entity``：查询实体与候选实体标签的重合度；
* ``recency``：按 ``updated_at`` 从新到旧。

配置走 :class:`medmemory.config.MedMemorySettings`：
``MED_MEMORY_HYBRID_RECALL``（默认关闭）与 ``MED_MEMORY_RRF_K``（默认 60）。
"""

from __future__ import annotations

from .bm25 import BM25Config, bm25_scores, tokenize
from .channels import (
    EntityChannel,
    KeywordChannel,
    RecallChannel,
    RecallItem,
    RecallQuery,
    RecencyChannel,
    VectorChannel,
)
from .evaluation import (
    RankingMetrics,
    evaluate_ranking,
    mean_metrics,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from .fusion import DEFAULT_RRF_K, FusedHit, reciprocal_rank_fusion
from .hybrid import (
    ChannelOutcome,
    HybridRecall,
    HybridRecallConfig,
    HybridRecallResult,
    default_channels,
)

__all__ = [
    "BM25Config",
    "ChannelOutcome",
    "DEFAULT_RRF_K",
    "EntityChannel",
    "FusedHit",
    "HybridRecall",
    "HybridRecallConfig",
    "HybridRecallResult",
    "KeywordChannel",
    "RankingMetrics",
    "RecallChannel",
    "RecallItem",
    "RecallQuery",
    "RecencyChannel",
    "VectorChannel",
    "bm25_scores",
    "default_channels",
    "evaluate_ranking",
    "mean_metrics",
    "ndcg_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "reciprocal_rank_fusion",
    "tokenize",
]
