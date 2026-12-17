"""混合召回离线对比：仅新近度排序 vs 多通道 RRF 融合。

固定的小型医疗记忆集，无随机、无网络、无中间件，任何环境都能复现：

* 基线：只按 ``updated_at`` 从新到旧（当前时序召回的查询无关排序）；
* 混合：关键词（BM25）+ 实体 + 新近度三通道 RRF 融合；
  向量通道需要真实嵌入函数，不在离线脚本内伪造。

用法::

    python scripts/hybrid_recall_benchmark.py [--k 3] [--check]

``--check`` 在混合召回的 MRR 不高于基线时返回退出码 1，可作为回归门禁。
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from medmemory.retrieval import (  # noqa: E402  (需先注入 src 路径)
    EntityChannel,
    HybridRecall,
    HybridRecallConfig,
    KeywordChannel,
    RecallItem,
    RecallQuery,
    RecencyChannel,
    evaluate_ranking,
    mean_metrics,
)


@dataclass(frozen=True)
class Memory:
    """评测集里的一条记忆。"""

    doc_id: str
    text: str
    entities: tuple[str, ...]
    updated_at: int


@dataclass(frozen=True)
class Case:
    """一个带标注的查询。"""

    query: str
    entities: tuple[str, ...]
    relevant: tuple[str, ...]


#: 固定记忆集：updated_at 越大越新。
MEMORIES: tuple[Memory, ...] = (
    Memory("m01", "患者主诉头晕伴恶心三天", ("头晕",), 1),
    Memory("m02", "查体血压 180/110 mmHg", ("高血压",), 2),
    Memory("m03", "既往高血压病史十年", ("高血压",), 3),
    Memory("m04", "建议低盐饮食并监测血压", ("高血压",), 4),
    Memory("m05", "患者主诉咳嗽咳痰一周", ("咳嗽",), 5),
    Memory("m06", "胸部听诊闻及湿啰音", ("咳嗽",), 6),
    Memory("m07", "患者糖尿病史，空腹血糖偏高", ("糖尿病",), 7),
    Memory("m08", "调整二甲双胍用量", ("糖尿病",), 8),
    Memory("m09", "患者主诉头晕加重", ("头晕",), 9),
    Memory("m10", "复查血压 150/95 mmHg", ("高血压",), 10),
    Memory("m11", "患者主诉胃脘胀痛", ("胃炎",), 11),
    Memory("m12", "建议胃镜进一步检查", ("胃炎",), 12),
)

#: 带标注的查询集：relevant 为人工判定的相关记忆。
CASES: tuple[Case, ...] = (
    Case("头晕", ("头晕",), ("m01", "m09")),
    Case("高血压", ("高血压",), ("m02", "m03", "m04", "m10")),
    Case("咳嗽", ("咳嗽",), ("m05", "m06")),
    Case("糖尿病", ("糖尿病",), ("m07", "m08")),
    Case("胃脘胀痛", ("胃炎",), ("m11",)),
    Case("二甲双胍", ("糖尿病",), ("m08",)),
)


def _items() -> list[RecallItem]:
    """把固定记忆集转成召回候选。"""
    return [
        RecallItem(
            doc_id=memory.doc_id,
            text=memory.text,
            entities=memory.entities,
            updated_at=memory.updated_at,
        )
        for memory in MEMORIES
    ]


def _ranking_table() -> list[tuple[Case, list[str], list[str]]]:
    """逐查询计算基线与混合召回的排序。"""
    items = _items()
    baseline = RecencyChannel()
    hybrid = HybridRecall(
        {
            "keyword": KeywordChannel(),
            "entity": EntityChannel(),
            "recency": RecencyChannel(),
        },
        HybridRecallConfig(enabled=True),
    )
    rows: list[tuple[Case, list[str], list[str]]] = []
    for case in CASES:
        query = RecallQuery(text=case.query, entities=case.entities)
        rows.append(
            (
                case,
                baseline.rank(query, items),
                hybrid.recall(query, items).doc_ids(),
            )
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    """渲染对比表；``--check`` 时按平均 MRR 给出回归结论。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=3, help="recall@k 的截断位置")
    parser.add_argument("--check", action="store_true", help="混合 MRR 不高于基线时返回 1")
    args = parser.parse_args(argv)
    if args.k <= 0:
        print("error: --k must be a positive integer", file=sys.stderr)
        return 2

    rows = _ranking_table()
    baseline_metrics = [
        evaluate_ranking(ranking, case.relevant, k=args.k) for case, ranking, _ in rows
    ]
    hybrid_metrics = [
        evaluate_ranking(ranking, case.relevant, k=args.k) for case, _, ranking in rows
    ]
    baseline_mean = mean_metrics(baseline_metrics)
    hybrid_mean = mean_metrics(hybrid_metrics)

    print(f"固定医疗记忆集：{len(MEMORIES)} 条记忆，{len(CASES)} 个查询，k={args.k}")
    print("基线 = 仅新近度排序；混合 = 关键词(BM25) + 实体 + 新近度，RRF(k=60)")
    print()
    print(
        f"| 查询 | 相关文档 | 基线 recall@{args.k} | 基线 MRR | 混合 recall@{args.k} | 混合 MRR |"
    )
    print("| --- | --- | --- | --- | --- | --- |")
    for (case, _, _), base, merged in zip(rows, baseline_metrics, hybrid_metrics, strict=True):
        relevant = ", ".join(case.relevant)
        print(
            f"| {case.query} | {relevant} "
            f"| {base.recall_at_k:.3f} | {base.reciprocal_rank:.3f} "
            f"| {merged.recall_at_k:.3f} | {merged.reciprocal_rank:.3f} |"
        )
    print(
        f"| **平均** | — "
        f"| {baseline_mean.recall_at_k:.3f} | {baseline_mean.reciprocal_rank:.3f} "
        f"| {hybrid_mean.recall_at_k:.3f} | {hybrid_mean.reciprocal_rank:.3f} |"
    )
    if args.check and hybrid_mean.reciprocal_rank <= baseline_mean.reciprocal_rank:
        print("\ncheck failed: hybrid MRR is not better than the recency baseline")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
