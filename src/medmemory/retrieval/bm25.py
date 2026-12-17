"""BM25 文本相关性打分（纯标准库，零 NLP 依赖）。

分词是确定性的轻量规则，不引入中文分词或任何第三方文本处理库：

* 拉丁字母 / 数字按连续片段切分并转小写；
* 连续 CJK 片段切成字符二元组（单字片段保留单字），
  无需分词即可兼顾中文短语匹配。

打分采用标准 BM25（``k1`` 控制词频饱和，``b`` 控制文档长度归一化）。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

#: CJK 统一表意文字范围（扩展 A + 基本区）。
_CJK_RANGES = r"\u3400-\u4dbf\u4e00-\u9fff"

#: 一段连续文本的切分规则：拉丁字母/数字片段或 CJK 片段。
_TOKEN_PATTERN = re.compile(rf"[0-9a-z]+|[{_CJK_RANGES}]+")

_CJK_PATTERN = re.compile(rf"^[{_CJK_RANGES}]")


@dataclass(frozen=True)
class BM25Config:
    """BM25 参数。

    Attributes:
        k1: 词频饱和参数，非负；越大越强调词频。
        b: 文档长度归一化系数，取值 ``[0, 1]``。
    """

    k1: float = 1.5
    b: float = 0.75

    def __post_init__(self) -> None:
        if self.k1 < 0:
            raise ValueError("k1 must be non-negative")
        if not 0 <= self.b <= 1:
            raise ValueError("b must be within [0, 1]")


def tokenize(text: str) -> list[str]:
    """按确定性规则切词。

    Args:
        text: 原始文本。

    Returns:
        词元列表：拉丁词转小写，CJK 连续片段切成二元组。
    """
    tokens: list[str] = []
    for chunk in _TOKEN_PATTERN.findall(text.casefold()):
        if _CJK_PATTERN.match(chunk) is None or len(chunk) == 1:
            tokens.append(chunk)
        else:
            tokens.extend(chunk[i : i + 2] for i in range(len(chunk) - 1))
    return tokens


def bm25_scores(
    query: str,
    documents: Sequence[str],
    *,
    config: BM25Config | None = None,
) -> list[float]:
    """对单个查询与一组文档逐一计算 BM25 得分。

    Args:
        query: 查询文本。
        documents: 候选文档文本列表。
        config: BM25 参数，缺省用 :class:`BM25Config` 默认值。

    Returns:
        与 ``documents`` 等长的得分列表；查询无有效词元或文档为空文本时为 0。
    """
    cfg = config or BM25Config()
    tokens_per_doc = [tokenize(document) for document in documents]
    if not tokens_per_doc:
        return []
    query_terms = list(dict.fromkeys(tokenize(query)))
    if not query_terms:
        return [0.0] * len(tokens_per_doc)

    total = len(tokens_per_doc)
    avgdl = sum(len(tokens) for tokens in tokens_per_doc) / total
    if avgdl == 0:
        return [0.0] * total

    doc_freq: Counter[str] = Counter()
    for tokens in tokens_per_doc:
        doc_freq.update(set(tokens))
    idf = {
        term: math.log(1 + (total - freq + 0.5) / (freq + 0.5)) for term, freq in doc_freq.items()
    }

    scores: list[float] = []
    for tokens in tokens_per_doc:
        freqs = Counter(tokens)
        doc_len = len(tokens)
        score = 0.0
        for term in query_terms:
            tf = freqs.get(term, 0)
            if tf == 0:
                continue
            denominator = tf + cfg.k1 * (1 - cfg.b + cfg.b * doc_len / avgdl)
            score += idf[term] * tf * (cfg.k1 + 1) / denominator
        scores.append(score)
    return scores
