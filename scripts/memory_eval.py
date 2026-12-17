"""记忆评测：LongMemEval 式多场景基准 + 自建医疗记忆集。

数据集是 ``scripts/data/medical_memory_eval.jsonl``，每行一个场景：若干条合成
医疗记忆消息 + 若干带标注的问题（应召回的记忆 ID）。全部为合成数据，不含真实
患者信息。

同一场景在四种模式下各跑一遍：

* ``temporal``：仅新近度（时序召回的查询无关排序，基线）；
* ``hybrid``：关键词（BM25）+ 实体 + 新近度三通道 RRF 融合；
* ``hybrid+type``：混合召回前先按问题标注的记忆类型过滤；
* ``hybrid+conflict``：混合召回前先按时间有效期 / 取代关系过滤掉失效记忆。

指标为 ``recall@k``、``MRR``、``nDCG@k`` 与 ``evidence coverage@k``。最后一项是
「答案忠实度」的可评估替代口径：它只衡量召回结果是否覆盖标注证据，**不是** LLM
生成答案的语义忠实度。

用法::

    python scripts/memory_eval.py
    python scripts/memory_eval.py --check
    python scripts/memory_eval.py --k 3 --evidence-k 5 --json reports/memory_eval.json

``--check`` 按 :data:`GATES` 判定回归门禁，任一阈值不达标时退出码为 1。
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from medmemory.config import MedMemorySettings  # noqa: E402  (需先注入 src 路径)
from medmemory.domain.memory_type import (  # noqa: E402
    MEMORY_TYPE,
    MemoryType,
    coerce_memory_type,
)
from medmemory.domain.message import MedMessage, MessageRole  # noqa: E402
from medmemory.domain.validity import (  # noqa: E402
    ENTITIES,
    TOPIC,
    VALID_FROM,
    messages_conflict,
    supersede,
)
from medmemory.mcp.tools import MemoryTools  # noqa: E402
from medmemory.retrieval import (  # noqa: E402
    HybridRecall,
    HybridRecallConfig,
    RankingMetrics,
    default_channels,
    evaluate_ranking,
    mean_metrics,
    recall_at_k,
)
from medmemory.stores.memory_store import InMemoryMedHistory  # noqa: E402

#: 默认数据集路径。
DEFAULT_DATASET = ROOT / "scripts" / "data" / "medical_memory_eval.jsonl"

#: 数据集里的 created_at 是 1 起的序号，落库时映射成固定的 epoch 毫秒。
CREATED_AT_BASE_MS = 1_700_000_000_000
#: 相邻记忆的时间间隔（一分钟），保证新近度排序与序号一致。
CREATED_AT_STEP_MS = 60_000

#: 评测会话的固定命名空间；场景 ID 作为会话 ID。
EVAL_TENANT = "memory-eval"
EVAL_DEPT = "eval"
EVAL_PATIENT = "p-eval"


# --------------------------------------------------------------------------- #
# 数据集模型与解析
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EvalMemory:
    """数据集里的一条记忆。

    Attributes:
        memory_id: 场景内唯一的记忆 ID（标注引用它）。
        content: 合成医疗文本。
        entities: 实体标签，供实体通道与冲突判定使用。
        memory_type: 记忆类型。
        topic: 冲突判定主题；为空时不参与主题冲突。
        created_at: 场景内 1 起的时序序号。
        role: 消息角色。
    """

    memory_id: str
    content: str
    entities: tuple[str, ...]
    memory_type: MemoryType
    topic: str | None
    created_at: int
    role: MessageRole


@dataclass(frozen=True)
class EvalQuestion:
    """数据集里的一个带标注问题。

    Attributes:
        question_id: 场景内唯一的问题 ID。
        query: 查询文本。
        entities: 查询实体。
        memory_types: 记忆类型标注；类型过滤模式使用，其它模式忽略。
        relevant: 应召回的记忆 ID（人工标注的证据集合）。
    """

    question_id: str
    query: str
    entities: tuple[str, ...]
    memory_types: tuple[MemoryType, ...]
    relevant: tuple[str, ...]


@dataclass(frozen=True)
class EvalScenario:
    """一个完整评测场景：一组记忆 + 一组问题。"""

    scenario_id: str
    description: str
    memories: tuple[EvalMemory, ...]
    questions: tuple[EvalQuestion, ...]


def _require_text(value: object, field: str, context: str) -> str:
    """校验必填字符串字段。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: {field} must be a non-empty string")
    return value


def _optional_text(value: object, field: str, context: str) -> str | None:
    """校验可选字符串字段；缺失或空白返回 ``None``。"""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: {field} must be a non-empty string when present")
    return value


def _text_list(value: object, field: str, context: str) -> tuple[str, ...]:
    """校验字符串列表字段；缺失返回空元组。"""
    if value is None:
        return ()
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{context}: {field} must be a list of strings")
    return tuple(item for item in value if item.strip())


def _mapping(value: object, context: str) -> Mapping[str, Any]:
    """校验一个 JSON 对象。"""
    if not isinstance(value, dict):
        raise ValueError(f"{context}: expected a JSON object")
    return value


def parse_memory(payload: object, context: str) -> EvalMemory:
    """解析并校验一条记忆。

    Args:
        payload: JSON 解码后的对象。
        context: 出错信息里的位置上下文。

    Returns:
        校验后的记忆。

    Raises:
        ValueError: 字段缺失、类型错误或取值非法时。
    """
    data = _mapping(payload, context)
    memory_id = _require_text(data.get("id"), "id", context)
    created_at = data.get("created_at")
    if not isinstance(created_at, int) or isinstance(created_at, bool) or created_at <= 0:
        raise ValueError(f"{context}: created_at must be a positive integer")
    memory_type = coerce_memory_type(
        _optional_text(data.get("memory_type"), "memory_type", context)
    )
    if memory_type is None:
        raise ValueError(f"{context}: memory_type is required")
    role_value = _optional_text(data.get("role"), "role", context) or MessageRole.PATIENT.value
    try:
        role = MessageRole(role_value)
    except ValueError as exc:
        raise ValueError(f"{context}: unknown role {role_value!r}") from exc
    return EvalMemory(
        memory_id=memory_id,
        content=_require_text(data.get("content"), "content", context),
        entities=_text_list(data.get("entities"), "entities", context),
        memory_type=memory_type,
        topic=_optional_text(data.get("topic"), "topic", context),
        created_at=created_at,
        role=role,
    )


def parse_question(payload: object, context: str, memory_ids: set[str]) -> EvalQuestion:
    """解析并校验一个带标注问题。

    Args:
        payload: JSON 解码后的对象。
        context: 出错信息里的位置上下文。
        memory_ids: 本场景已声明的记忆 ID，用于校验标注。

    Returns:
        校验后的问题。

    Raises:
        ValueError: 字段缺失、类型错误或标注引用了未知记忆时。
    """
    data = _mapping(payload, context)
    relevant = _text_list(data.get("relevant"), "relevant", context)
    if not relevant:
        raise ValueError(f"{context}: relevant must not be empty")
    unknown = [memory_id for memory_id in relevant if memory_id not in memory_ids]
    if unknown:
        raise ValueError(f"{context}: relevant references unknown memories: {unknown}")
    if len(set(relevant)) != len(relevant):
        raise ValueError(f"{context}: relevant contains duplicate ids")
    raw_types = _text_list(data.get("memory_types"), "memory_types", context)
    memory_types = tuple(dict.fromkeys(coerce_memory_type(item) for item in raw_types))
    return EvalQuestion(
        question_id=_require_text(data.get("id"), "id", context),
        query=_require_text(data.get("query"), "query", context),
        entities=_text_list(data.get("entities"), "entities", context),
        memory_types=memory_types,
        relevant=relevant,
    )


def parse_scenario(payload: object, context: str = "scenario") -> EvalScenario:
    """解析并校验一个场景。

    Args:
        payload: JSON 解码后的对象。
        context: 出错信息里的位置上下文。

    Returns:
        校验后的场景。

    Raises:
        ValueError: 字段缺失、类型错误、ID 重复或标注非法时。
    """
    data = _mapping(payload, context)
    scenario_id = _require_text(data.get("scenario_id"), "scenario_id", context)
    context = f"{context}[{scenario_id}]"
    description = _optional_text(data.get("description"), "description", context) or ""
    raw_memories = data.get("memories")
    raw_questions = data.get("questions")
    if not isinstance(raw_memories, list) or not raw_memories:
        raise ValueError(f"{context}: memories must be a non-empty list")
    if not isinstance(raw_questions, list) or not raw_questions:
        raise ValueError(f"{context}: questions must be a non-empty list")
    memories = tuple(
        parse_memory(item, f"{context}.memories[{index}]")
        for index, item in enumerate(raw_memories)
    )
    memory_ids = {memory.memory_id for memory in memories}
    if len(memory_ids) != len(memories):
        raise ValueError(f"{context}: duplicate memory id")
    if len({memory.created_at for memory in memories}) != len(memories):
        raise ValueError(f"{context}: created_at must be unique within a scenario")
    questions = tuple(
        parse_question(item, f"{context}.questions[{index}]", memory_ids)
        for index, item in enumerate(raw_questions)
    )
    if len({question.question_id for question in questions}) != len(questions):
        raise ValueError(f"{context}: duplicate question id")
    return EvalScenario(
        scenario_id=scenario_id,
        description=description,
        memories=memories,
        questions=questions,
    )


def load_dataset(path: Path = DEFAULT_DATASET) -> list[EvalScenario]:
    """读取 JSONL 数据集并逐行校验。

    Args:
        path: 数据集文件路径。

    Returns:
        全部场景，按文件顺序。

    Raises:
        ValueError: 某行不是合法 JSON 或字段校验失败时（带行号）。
        OSError: 文件不可读时。
    """
    scenarios: list[EvalScenario] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        scenario = parse_scenario(payload, f"{path.name}:{line_number}")
        if scenario.scenario_id in seen:
            raise ValueError(
                f"{path}:{line_number}: duplicate scenario_id {scenario.scenario_id!r}"
            )
        seen.add(scenario.scenario_id)
        scenarios.append(scenario)
    if not scenarios:
        raise ValueError(f"{path}: dataset is empty")
    return scenarios


# --------------------------------------------------------------------------- #
# 会话装配
# --------------------------------------------------------------------------- #
def message_id_for(scenario_id: str, memory_id: str) -> str:
    """由场景 ID 与记忆 ID 生成稳定的 UUID 消息 ID（跨运行可复现）。"""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"medmemory-eval:{scenario_id}:{memory_id}"))


def apply_supersession(messages: Sequence[MedMessage]) -> list[MedMessage]:
    """按写入顺序回放冲突消解：后写记忆取代与它冲突的旧记忆。

    与 ``MemoryTools.remember`` 的判定规则一致：共享主题或实体即冲突；
    新记忆在 ``supersedes`` 元数据里登记旧记忆 ID，旧记忆保留但失效。

    Args:
        messages: 同一会话的记忆（``created_at`` 升序）。

    Returns:
        补齐 ``supersedes`` 后的记忆，仍按 ``created_at`` 升序。
    """
    ordered = sorted(messages, key=lambda message: (message.created_at, message.message_id))
    effective: list[MedMessage] = []
    result: list[MedMessage] = []
    for message in ordered:
        conflicts = [old for old in effective if messages_conflict(old, message)]
        if conflicts:
            message = supersede(message, [old.message_id for old in conflicts])
            conflict_ids = {old.message_id for old in conflicts}
            effective = [old for old in effective if old.message_id not in conflict_ids]
        effective.append(message)
        result.append(message)
    return result


@dataclass
class ScenarioSession:
    """一个场景落到内存存储后的会话句柄与 ID 映射。"""

    scenario: EvalScenario
    history: InMemoryMedHistory
    memory_id_by_message: dict[str, str]


def build_session(scenario: EvalScenario) -> ScenarioSession:
    """把场景记忆写入内存会话，并返回消息 ID 到数据集 ID 的映射。"""
    created_at_by_id = {
        memory.memory_id: CREATED_AT_BASE_MS + memory.created_at * CREATED_AT_STEP_MS
        for memory in scenario.memories
    }
    messages: list[MedMessage] = []
    memory_id_by_message: dict[str, str] = {}
    for memory in scenario.memories:
        created_at = created_at_by_id[memory.memory_id]
        metadata = {VALID_FROM: str(created_at), MEMORY_TYPE: memory.memory_type.value}
        if memory.entities:
            metadata[ENTITIES] = ",".join(memory.entities)
        if memory.topic:
            metadata[TOPIC] = memory.topic
        message_id = message_id_for(scenario.scenario_id, memory.memory_id)
        memory_id_by_message[message_id] = memory.memory_id
        messages.append(
            MedMessage(
                message_id=message_id,
                session_id=scenario.scenario_id,
                tenant_id=EVAL_TENANT,
                dept_id=EVAL_DEPT,
                patient_id=EVAL_PATIENT,
                role=memory.role,
                content=memory.content,
                created_at=created_at,
                metadata=metadata,
            )
        )
    messages = apply_supersession(messages)
    history = InMemoryMedHistory(
        session_id=scenario.scenario_id,
        tenant_id=EVAL_TENANT,
        dept_id=EVAL_DEPT,
        patient_id=EVAL_PATIENT,
    )
    # 内存后端是进程级共享存储：先清空，保证同一进程内重复运行结果一致。
    history.clear()
    history.add_med_messages(messages)
    return ScenarioSession(
        scenario=scenario,
        history=history,
        memory_id_by_message=memory_id_by_message,
    )


# --------------------------------------------------------------------------- #
# 四种召回模式
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Mode:
    """一种召回配置。

    Attributes:
        name: 模式名（也用作报告里的键）。
        label: 中文展示名。
        hybrid: 是否启用混合召回。
        type_filter: 是否应用问题标注的记忆类型过滤。
        conflict: 是否启用冲突消解（只读有效记忆）。
    """

    name: str
    label: str
    hybrid: bool
    type_filter: bool
    conflict: bool


MODES: tuple[Mode, ...] = (
    Mode("temporal", "时序召回", hybrid=False, type_filter=False, conflict=False),
    Mode("hybrid", "混合召回", hybrid=True, type_filter=False, conflict=False),
    Mode("hybrid+type", "混合召回 + 类型过滤", hybrid=True, type_filter=True, conflict=False),
    Mode("hybrid+conflict", "混合召回 + 冲突消解", hybrid=True, type_filter=False, conflict=True),
)


def _tools_for(session: ScenarioSession, mode: Mode) -> MemoryTools:
    """按模式装配工具层：同一会话句柄 + 对应开关。"""

    def factory(session_id: str) -> InMemoryMedHistory:
        del session_id  # 评测里每个场景只有一个会话
        return session.history

    hybrid = HybridRecall(
        default_channels(),
        HybridRecallConfig(enabled=mode.hybrid, rrf_k=60),
    )
    settings = MedMemorySettings(
        hybrid_recall=mode.hybrid,
        conflict_resolution=mode.conflict,
        include_invalidated=False,
        rrf_k=60,
    )
    return MemoryTools(factory, hybrid, settings=settings)


def recall_ranking(session: ScenarioSession, question: EvalQuestion, mode: Mode) -> list[str]:
    """在给定模式下召回，返回数据集记忆 ID 的排序列表。

    时序模式取最近 N 条后反转为「新到旧」，与其它模式的降序排序同向比较。
    """
    tools = _tools_for(session, mode)
    limit = len(session.memory_id_by_message)
    memory_types = question.memory_types if mode.type_filter else None
    if mode.hybrid:
        rows = tools.recall(
            session.scenario.scenario_id,
            limit=limit,
            query=question.query,
            entities=question.entities,
            memory_types=memory_types,
        )
    else:
        rows = tools.recall(
            session.scenario.scenario_id,
            limit=limit,
            memory_types=memory_types,
        )
        rows.reverse()
    return [session.memory_id_by_message[str(row["message_id"])] for row in rows]


# --------------------------------------------------------------------------- #
# 指标聚合与门禁
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class QuestionRow:
    """一个模式下单个问题的评测明细。"""

    scenario_id: str
    question_id: str
    relevant: tuple[str, ...]
    ranking: tuple[str, ...]
    metrics: RankingMetrics
    evidence_coverage: float


def evidence_coverage(ranked: Sequence[str], evidence: Sequence[str], k: int) -> float:
    """证据覆盖率：前 k 个召回结果覆盖标注证据的比例。

    这是「答案忠实度」的可评估替代口径，与 ``recall@k`` 同公式，但语义不同：
    它只说明证据有没有被召回，不评价生成答案是否忠于证据。

    Args:
        ranked: 召回排序。
        evidence: 人工标注的证据记忆 ID。
        k: 证据预算，必须为正整数。

    Returns:
        覆盖率；无标注证据时为 0。
    """
    return recall_at_k(ranked, evidence, k)


def summarize(rows: Sequence[QuestionRow]) -> dict[str, float]:
    """对多行评测明细聚合出指标均值；空列表返回全 0。"""
    if not rows:
        return {"recall": 0.0, "mrr": 0.0, "ndcg": 0.0, "evidence_coverage": 0.0}
    mean = mean_metrics([row.metrics for row in rows])
    return {
        "recall": mean.recall_at_k,
        "mrr": mean.reciprocal_rank,
        "ndcg": mean.ndcg_at_k,
        "evidence_coverage": sum(row.evidence_coverage for row in rows) / len(rows),
    }


#: 回归门禁：模式名 -> 指标 -> 最低值。阈值对应 k=3、证据预算=5，
#: 按当前数据集的实测值留出约 0.02~0.05 的回归余量。
GATES: dict[str, dict[str, float]] = {
    "hybrid": {"recall": 0.90, "mrr": 0.88, "ndcg": 0.87, "evidence_coverage": 0.92},
    "hybrid+type": {"recall": 0.97, "mrr": 0.95, "ndcg": 0.95, "evidence_coverage": 0.97},
    "hybrid+conflict": {"recall": 0.90, "mrr": 0.89, "ndcg": 0.88, "evidence_coverage": 0.92},
}

#: 这些指标上混合召回必须严格高于时序基线。
MUST_BEAT_TEMPORAL: tuple[str, ...] = ("mrr", "ndcg")


def evaluate_gates(
    summaries: Mapping[str, Mapping[str, float]],
    gates: Mapping[str, Mapping[str, float]] = GATES,
) -> list[str]:
    """判定回归门禁。

    Args:
        summaries: 模式名 -> 聚合指标。
        gates: 模式名 -> 指标 -> 最低值。

    Returns:
        违规描述列表；空列表表示全部通过。
    """
    violations: list[str] = []
    for mode, thresholds in gates.items():
        summary = summaries.get(mode)
        if summary is None:
            violations.append(f"missing mode: {mode}")
            continue
        for metric, minimum in thresholds.items():
            value = summary.get(metric)
            if value is None:
                violations.append(f"{mode}: missing metric {metric}")
            elif value < minimum:
                violations.append(f"{mode}.{metric}={value:.3f} < {minimum:.3f}")
    baseline = summaries.get("temporal", {})
    hybrid = summaries.get("hybrid", {})
    for metric in MUST_BEAT_TEMPORAL:
        if hybrid.get(metric, 0.0) <= baseline.get(metric, 0.0):
            violations.append(
                f"hybrid.{metric}={hybrid.get(metric, 0.0):.3f} "
                f"is not better than temporal={baseline.get(metric, 0.0):.3f}"
            )
    return violations


# --------------------------------------------------------------------------- #
# 运行与报告
# --------------------------------------------------------------------------- #
def run_eval(
    scenarios: Sequence[EvalScenario],
    *,
    k: int,
    evidence_k: int,
) -> dict[str, list[QuestionRow]]:
    """对每个场景、每种模式、每个问题执行召回并计算指标。"""
    sessions = [build_session(scenario) for scenario in scenarios]
    results: dict[str, list[QuestionRow]] = {}
    for mode in MODES:
        rows: list[QuestionRow] = []
        for session in sessions:
            for question in session.scenario.questions:
                ranking = recall_ranking(session, question, mode)
                rows.append(
                    QuestionRow(
                        scenario_id=session.scenario.scenario_id,
                        question_id=question.question_id,
                        relevant=question.relevant,
                        ranking=tuple(ranking),
                        metrics=evaluate_ranking(ranking, question.relevant, k=k),
                        evidence_coverage=evidence_coverage(
                            ranking, question.relevant, k=evidence_k
                        ),
                    )
                )
        results[mode.name] = rows
    return results


def build_report(
    scenarios: Sequence[EvalScenario],
    results: Mapping[str, Sequence[QuestionRow]],
    *,
    dataset_path: Path,
    k: int,
    evidence_k: int,
) -> dict[str, Any]:
    """把评测结果整理成可写入 JSON 的报告。"""
    summaries = {mode: summarize(rows) for mode, rows in results.items()}
    violations = evaluate_gates(summaries)
    return {
        "dataset": {
            "path": str(dataset_path),
            "scenarios": len(scenarios),
            "memories": sum(len(scenario.memories) for scenario in scenarios),
            "questions": sum(len(scenario.questions) for scenario in scenarios),
        },
        "k": k,
        "evidence_k": evidence_k,
        "modes": {
            mode: {
                "label": next(item.label for item in MODES if item.name == mode),
                "summary": summaries[mode],
                "questions": [
                    {
                        "scenario_id": row.scenario_id,
                        "question_id": row.question_id,
                        "relevant": list(row.relevant),
                        "ranking": list(row.ranking),
                        "recall": row.metrics.recall_at_k,
                        "mrr": row.metrics.reciprocal_rank,
                        "ndcg": row.metrics.ndcg_at_k,
                        "evidence_coverage": row.evidence_coverage,
                    }
                    for row in results[mode]
                ],
            }
            for mode in results
        },
        "gate": {
            "thresholds": {mode: dict(values) for mode, values in GATES.items()},
            "must_beat_temporal": list(MUST_BEAT_TEMPORAL),
            "passed": not violations,
            "violations": violations,
        },
    }


def render_table(report: Mapping[str, Any]) -> str:
    """把报告渲染成 Markdown 表格。"""
    k = report["k"]
    evidence_k = report["evidence_k"]
    dataset = report["dataset"]
    lines = [
        f"数据集：{dataset['scenarios']} 个场景 / {dataset['memories']} 条记忆 / "
        f"{dataset['questions']} 个问题（k={k}，证据预算={evidence_k}）",
        "",
        f"| 模式 | recall@{k} | MRR | nDCG@{k} | evidence coverage@{evidence_k} |",
        "| --- | --- | --- | --- | --- |",
    ]
    for payload in report["modes"].values():
        summary = payload["summary"]
        lines.append(
            f"| {payload['label']} | {summary['recall']:.3f} | {summary['mrr']:.3f} "
            f"| {summary['ndcg']:.3f} | {summary['evidence_coverage']:.3f} |"
        )
    gate = report["gate"]
    lines.append("")
    if gate["passed"]:
        lines.append("门禁：通过")
    else:
        lines.append("门禁：未通过")
        lines.extend(f"- {violation}" for violation in gate["violations"])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """命令行入口：跑评测、渲染表格，可选写 JSON 与执行门禁。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="JSONL 数据集路径")
    parser.add_argument("--k", type=int, default=3, help="recall / nDCG 的截断位置")
    parser.add_argument("--evidence-k", type=int, default=5, help="证据覆盖率的预算")
    parser.add_argument("--json", type=Path, default=None, help="把完整报告写入该 JSON 文件")
    parser.add_argument("--check", action="store_true", help="门禁不通过时返回退出码 1")
    args = parser.parse_args(argv)
    if args.k <= 0:
        print("error: --k must be a positive integer", file=sys.stderr)
        return 2
    if args.evidence_k <= 0:
        print("error: --evidence-k must be a positive integer", file=sys.stderr)
        return 2

    scenarios = load_dataset(args.dataset)
    results = run_eval(scenarios, k=args.k, evidence_k=args.evidence_k)
    report = build_report(
        scenarios,
        results,
        dataset_path=args.dataset,
        k=args.k,
        evidence_k=args.evidence_k,
    )
    print(render_table(report))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.check and not report["gate"]["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
