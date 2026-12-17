"""BM25 单元测试：确定性分词与打分行为。"""

from __future__ import annotations

import pytest

from medmemory.retrieval.bm25 import BM25Config, bm25_scores, tokenize


def test_tokenize_splits_latin_words_and_casefolds() -> None:
    """拉丁文本按连续片段切分并转小写。"""
    assert tokenize("Hypertension Control!") == ["hypertension", "control"]


def test_tokenize_uses_cjk_bigrams() -> None:
    """中文片段切成字符二元组，无需分词。"""
    assert tokenize("头晕三天") == ["头晕", "晕三", "三天"]


def test_tokenize_keeps_single_cjk_char() -> None:
    """单字中文片段保留单字。"""
    assert tokenize("痛") == ["痛"]


def test_tokenize_mixed_text() -> None:
    """中英数混排各自按规则切分。"""
    assert tokenize("血压 180 mmHg") == ["血压", "180", "mmhg"]


def test_bm25_ranks_matching_document_first() -> None:
    """命中查询词元的文档得分最高，未命中的为 0。"""
    docs = ["患者头晕头痛三天", "患者高血压十年", "患者糖尿病饮食控制"]

    scores = bm25_scores("头晕", docs)

    assert scores[0] > scores[1]
    assert scores[0] > scores[2]
    assert scores[1] == 0
    assert scores[2] == 0


def test_bm25_rewards_term_frequency() -> None:
    """同一文档里词元出现越多，得分越高。"""
    scores = bm25_scores("咳嗽", ["咳嗽", "咳嗽 咳嗽 咳嗽", "发热"])

    assert scores[1] > scores[0] > scores[2]


def test_bm25_empty_query_scores_zero() -> None:
    """查询没有有效词元时全部为 0。"""
    assert bm25_scores("", ["头晕", "头痛"]) == [0.0, 0.0]
    assert bm25_scores("!!!", ["头晕"]) == [0.0]


def test_bm25_empty_corpus() -> None:
    """空语料返回空列表。"""
    assert bm25_scores("头晕", []) == []


def test_bm25_handles_empty_documents() -> None:
    """全为空文本时平均长度无意义，直接返回 0，不做除零。"""
    assert bm25_scores("头晕", ["", ""]) == [0.0, 0.0]


def test_bm25_config_validation() -> None:
    """边界：k1 非负、b 在 [0, 1] 内。"""
    assert BM25Config(k1=0, b=0).k1 == 0
    with pytest.raises(ValueError, match="k1"):
        BM25Config(k1=-1)
    with pytest.raises(ValueError, match="b"):
        BM25Config(b=1.5)
