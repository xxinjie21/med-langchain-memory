"""分层整合：摘要层与反思层的确定性规划。

整合产物是普通记忆条目：正文落在 ``MedMessage.content``，层次、来源与有效期
放在 ``metadata`` 的约定键里。因此六种存储后端无需新增列，召回路径也不需要
为整合记忆写特殊分支。

本模块只做窗口选择、结构化拼接与按主题分组去重，**不解析文本语义**：

* 摘要层把最近窗口之外的旧消息按「角色 + 截断正文」折叠成一条摘要；
* 反思层按消息已有的主题 / 实体标签分组，取组内最新一条作为当前结论，
  并把整组消息 ID 记为证据来源。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from medmemory.domain.memory_type import MEMORY_TYPE, MemoryType, message_memory_type
from medmemory.domain.message import MedMessage
from medmemory.domain.validity import (
    ENTITIES,
    SUPERSEDES,
    TOPIC,
    VALID_FROM,
    conflict_keys,
    split_ids,
)

#: 整合层次元数据键。
CONSOLIDATION = "consolidation"
#: 摘要层取值。
SUMMARY_KIND = "summary"
#: 反思层取值。
REFLECTION_KIND = "reflection"
#: 来源消息 ID 列表（逗号分隔）。
SOURCES = "sources"
#: 来源消息条数。
SOURCE_COUNT = "source_count"

#: 默认保留原文的最近消息条数。
DEFAULT_SUMMARY_WINDOW = 6
#: 默认触发摘要的最少候选条数。
DEFAULT_SUMMARY_THRESHOLD = 2
#: 默认触发反思的最少证据条数。
DEFAULT_REFLECTION_MIN_EVIDENCE = 2
#: 摘要正文默认长度上限（字符）。
DEFAULT_SUMMARY_MAX_CHARS = 800
#: 摘要中单条来源正文默认保留长度（字符）。
DEFAULT_SOURCE_PREVIEW_CHARS = 120

#: 摘要正文抬头，便于人工与程序识别整合边界。
SUMMARY_HEADER = "[摘要]"

#: 截断后缀。
_ELLIPSIS = "…"

#: 主题分组键前缀（与 :func:`conflict_keys` 的输出一致）。
_TOPIC_KEY_PREFIX = "topic:"
#: 实体分组键前缀。
_ENTITY_KEY_PREFIX = "entity:"

#: 高价值长期记忆类型：不参与摘要折叠。
_LONG_TERM_TYPES = frozenset({MemoryType.SEMANTIC, MemoryType.PROCEDURAL})


def consolidation_kind(message: MedMessage) -> str | None:
    """返回条目的整合层次（``summary`` / ``reflection``）。

    Args:
        message: 待判定的消息。

    Returns:
        元数据 ``consolidation`` 的非空取值；未标记时返回 ``None``。
    """
    kind = message.metadata.get(CONSOLIDATION, "").strip()
    return kind or None


def is_consolidated(message: MedMessage) -> bool:
    """判断条目是否由整合生成（摘要或反思）。"""
    return consolidation_kind(message) is not None


def source_ids(message: MedMessage) -> tuple[str, ...]:
    """读取整合记忆记录的来源消息 ID（保持写入顺序）。"""
    return split_ids(message.metadata.get(SOURCES))


def consolidated_source_ids(messages: Iterable[MedMessage]) -> set[str]:
    """汇总全部整合记忆已收录的来源 ID，避免同一批消息被反复整合。"""
    result: set[str] = set()
    for message in messages:
        result.update(source_ids(message))
    return result


@dataclass(frozen=True)
class SummaryWindow:
    """摘要窗口的规划结果。

    Attributes:
        summarized: 将被折叠的消息（时序升序）。
        recent: 保留原文的最近消息。
        protected: 最近窗口之外、因类型或已整合而跳过摘要的消息。
    """

    summarized: tuple[MedMessage, ...]
    recent: tuple[MedMessage, ...]
    protected: tuple[MedMessage, ...]

    @property
    def source_ids(self) -> tuple[str, ...]:
        """被折叠消息的 ID，写入摘要记忆的 ``sources`` 元数据。"""
        return tuple(message.message_id for message in self.summarized)


def _validate_window(window: int, threshold: int) -> None:
    """校验摘要窗口参数。"""
    if window < 0:
        raise ValueError("window must be non-negative")
    if threshold < 1:
        raise ValueError("threshold must be a positive integer")


def select_summary_window(
    messages: Sequence[MedMessage],
    *,
    window: int = DEFAULT_SUMMARY_WINDOW,
    threshold: int = DEFAULT_SUMMARY_THRESHOLD,
) -> SummaryWindow:
    """选择要被摘要的旧消息。

    规则（按顺序）：

    * 最近 ``window`` 条对话消息保留原文，不参与摘要（整合记忆不占窗口名额）；
    * 已整合的记忆不再被摘要，避免「摘要套摘要」；
    * 已被任一整合记忆收录为来源的消息不重复摘要；
    * 语义 / 程序性记忆是高价值长期记忆，不折叠进摘要；
    * 剩余候选不足 ``threshold`` 条时不摘要，返回空窗口。

    Args:
        messages: 会话消息（时序升序）。
        window: 保留原文的最近消息条数；``0`` 表示不保留。
        threshold: 触发摘要的最少候选条数。

    Returns:
        摘要窗口规划结果。

    Raises:
        ValueError: ``window`` 为负数或 ``threshold`` 非正时。
    """
    _validate_window(window, threshold)
    conversational = [
        index for index, message in enumerate(messages) if not is_consolidated(message)
    ]
    recent_indices = set(conversational[-window:]) if window > 0 else set()
    recent = tuple(messages[index] for index in sorted(recent_indices))
    protected_sources = consolidated_source_ids(messages)
    protected: list[MedMessage] = []
    candidates: list[MedMessage] = []
    for index, message in enumerate(messages):
        if index in recent_indices:
            continue
        if is_consolidated(message) or message.message_id in protected_sources:
            protected.append(message)
            continue
        if message_memory_type(message) in _LONG_TERM_TYPES:
            protected.append(message)
            continue
        candidates.append(message)
    if len(candidates) < threshold:
        candidates = []
    return SummaryWindow(
        summarized=tuple(candidates),
        recent=recent,
        protected=tuple(protected),
    )


def _truncate(text: str, limit: int) -> str:
    """按字符数上限截断文本（省略号计入上限）。"""
    if len(text) <= limit:
        return text
    if limit <= 1:
        return _ELLIPSIS[:limit]
    return text[: limit - 1] + _ELLIPSIS


def build_summary_text(
    messages: Sequence[MedMessage],
    *,
    max_chars: int = DEFAULT_SUMMARY_MAX_CHARS,
    preview_chars: int = DEFAULT_SOURCE_PREVIEW_CHARS,
) -> str:
    """把来源消息拼成确定性摘要正文。

    正文只含来源条数、角色分布、时间范围与截断后的原文，不做任何推断；
    完整的来源 ID 由 ``sources`` 元数据保存，可据此回看原文。

    Args:
        messages: 被折叠的消息（时序升序）。
        max_chars: 摘要总长度上限。
        preview_chars: 单条消息正文保留的最大长度。

    Returns:
        摘要正文。

    Raises:
        ValueError: 消息为空或长度上限非正时。
    """
    if not messages:
        raise ValueError("messages must not be empty")
    if max_chars <= 0 or preview_chars <= 0:
        raise ValueError("max_chars and preview_chars must be positive")
    roles: dict[str, int] = {}
    for message in messages:
        roles[message.role.value] = roles.get(message.role.value, 0) + 1
    role_text = "，".join(f"{role}={count}" for role, count in sorted(roles.items()))
    span = f"{messages[0].created_at}..{messages[-1].created_at}"
    lines = [f"{SUMMARY_HEADER} 共 {len(messages)} 条消息（{role_text}），时间范围 {span}"]
    lines.extend(
        f"- [{message.role.value}] {_truncate(message.content, preview_chars)}"
        for message in messages
    )
    return _truncate("\n".join(lines), max_chars)


@dataclass(frozen=True)
class ReflectionCandidate:
    """一条待写入的反思记忆。

    Attributes:
        key: 分组键（``topic:<值>`` 或 ``entity:<值>``）。
        content: 组内最新一条消息的正文，作为当前结论。
        sources: 证据消息 ID（整组，时序升序）。
        valid_from: 结论生效时间，取最新证据的 ``created_at``。
        supersedes: 被本条反思取代的旧反思记忆 ID。
    """

    key: str
    content: str
    sources: tuple[str, ...]
    valid_from: int
    supersedes: tuple[str, ...]

    @property
    def key_metadata(self) -> dict[str, str]:
        """把分组键还原成主题 / 实体元数据。"""
        if self.key.startswith(_TOPIC_KEY_PREFIX):
            return {TOPIC: self.key[len(_TOPIC_KEY_PREFIX) :]}
        return {ENTITIES: self.key[len(_ENTITY_KEY_PREFIX) :]}


@dataclass(frozen=True)
class ReflectionSkip:
    """被跳过的一条反思。

    Attributes:
        key: 分组键。
        reason: 跳过原因（当前只有 ``duplicate``）。
    """

    key: str
    reason: str


@dataclass(frozen=True)
class ReflectionPlan:
    """反思层规划结果。

    Attributes:
        candidates: 待写入的反思记忆。
        skipped: 因去重而跳过的分组。
    """

    candidates: tuple[ReflectionCandidate, ...]
    skipped: tuple[ReflectionSkip, ...]


def select_reflections(
    messages: Sequence[MedMessage],
    *,
    min_evidence: int = DEFAULT_REFLECTION_MIN_EVIDENCE,
) -> ReflectionPlan:
    """从已发生的事件里提炼稳定的语义记忆。

    分组完全基于消息已有的主题 / 实体标签（本库不做实体抽取）：同一主题或同一
    实体的消息归为一组，组内最新一条视为当前结论。证据不足 ``min_evidence`` 条
    的分组不产生反思；已有反思在内容相同且来源已被覆盖时去重跳过，否则新反思
    在 ``supersedes`` 里登记同主题的旧反思。

    Args:
        messages: 会话消息（时序升序）。
        min_evidence: 触发反思的最少证据条数。

    Returns:
        反思规划结果。

    Raises:
        ValueError: ``min_evidence`` 非正时。
    """
    if min_evidence < 1:
        raise ValueError("min_evidence must be a positive integer")
    groups: dict[str, list[MedMessage]] = {}
    existing: dict[str, list[MedMessage]] = {}
    for message in messages:
        keys = conflict_keys(message)
        if not keys:
            continue
        if consolidation_kind(message) == REFLECTION_KIND:
            for key in keys:
                existing.setdefault(key, []).append(message)
            continue
        if is_consolidated(message):
            continue
        for key in sorted(keys):
            groups.setdefault(key, []).append(message)
    candidates: list[ReflectionCandidate] = []
    skipped: list[ReflectionSkip] = []
    for key in sorted(groups):
        evidence = groups[key]
        if len(evidence) < min_evidence:
            continue
        latest = evidence[-1]
        sources = tuple(message.message_id for message in evidence)
        previous = existing.get(key, [])
        if any(
            old.content == latest.content and set(source_ids(old)) >= set(sources)
            for old in previous
        ):
            skipped.append(ReflectionSkip(key=key, reason="duplicate"))
            continue
        candidates.append(
            ReflectionCandidate(
                key=key,
                content=latest.content,
                sources=sources,
                valid_from=latest.created_at,
                supersedes=tuple(old.message_id for old in previous),
            )
        )
    return ReflectionPlan(candidates=tuple(candidates), skipped=tuple(skipped))


def consolidation_metadata(
    kind: str,
    sources: Sequence[str],
    *,
    valid_from: int,
    memory_type: MemoryType,
    supersedes: Sequence[str] = (),
) -> dict[str, str]:
    """构造整合记忆的公共元数据。

    Args:
        kind: 整合层次（``summary`` / ``reflection``）。
        sources: 来源消息 ID。
        valid_from: 生效时间（UTC epoch 毫秒）。
        memory_type: 整合记忆的记忆类型。
        supersedes: 被取代的记忆 ID；为空时不写该键。

    Returns:
        元数据字典（键值均为字符串）。
    """
    metadata = {
        MEMORY_TYPE: memory_type.value,
        CONSOLIDATION: kind,
        SOURCES: ",".join(sources),
        SOURCE_COUNT: str(len(sources)),
        VALID_FROM: str(valid_from),
    }
    if supersedes:
        metadata[SUPERSEDES] = ",".join(supersedes)
    return metadata
