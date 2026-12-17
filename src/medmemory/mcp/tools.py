"""MCP 工具层：把记忆操作暴露成与协议无关的纯方法。

协议（stdio / HTTP）由 :mod:`medmemory.mcp.server` 负责；本模块不依赖 MCP SDK，
因此可以用内存存储完整单测。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

from medmemory.config import MedMemorySettings
from medmemory.domain.consolidation import (
    DEFAULT_SUMMARY_THRESHOLD,
    DEFAULT_SUMMARY_WINDOW,
    REFLECTION_KIND,
    SUMMARY_KIND,
    build_summary_text,
    consolidation_metadata,
    select_reflections,
    select_summary_window,
)
from medmemory.domain.memory_type import (
    MEMORY_TYPE,
    MemoryType,
    coerce_memory_type,
    normalize_memory_types,
    select_by_memory_type,
)
from medmemory.domain.message import MedMessage, MessageRole, now_millis
from medmemory.domain.validity import (
    VALID_FROM,
    is_effective,
    message_entities,
    messages_conflict,
    supersede,
    with_metadata,
)
from medmemory.exceptions import ValidationError
from medmemory.retrieval import (
    HybridRecall,
    HybridRecallConfig,
    RecallItem,
    RecallQuery,
    default_channels,
)
from medmemory.stores.base import MedChatMessageHistory

#: 会话存储工厂：session_id -> 共享同一底层存储的会话句柄。
HistoryFactory = Callable[[str], MedChatMessageHistory]

#: 快照中单条消息内容的最大展示长度，超出部分用省略号截断。
SNAPSHOT_PREVIEW_CHARS = 80


def _summarise_content(content: str) -> str:
    """截断消息正文，避免快照随消息变长而无限膨胀。"""
    text = content.strip()
    if len(text) <= SNAPSHOT_PREVIEW_CHARS:
        return text
    return text[:SNAPSHOT_PREVIEW_CHARS] + "…"


def _message_payload(message: MedMessage) -> dict[str, object]:
    """召回结果的公共字段（与时序召回返回的形状一致）。"""
    return {
        "message_id": message.message_id,
        "role": message.role.value,
        "content": message.content,
        "created_at": message.created_at,
    }


def _memory_message(
    history: MedChatMessageHistory,
    content: str,
    metadata: Mapping[str, str],
    *,
    created_at: int,
) -> MedMessage:
    """构造一条整合记忆（沿用会话命名空间，角色为 ``system``）。"""
    return MedMessage(
        session_id=history.session_id,
        tenant_id=history.tenant_id,
        dept_id=history.dept_id,
        patient_id=history.patient_id,
        role=MessageRole.SYSTEM,
        content=content,
        created_at=created_at,
        metadata=dict(metadata),
    )


class MemoryTools:
    """记忆工具集合：每次调用通过工厂拿一个会话存储。

    参数:
        history_factory: 会话存储工厂。
        hybrid_recall: 混合召回引擎；缺省按 :class:`MedMemorySettings` 装配
            （关键词 / 实体 / 新近度三通道，向量通道需外部注入嵌入函数）。
        settings: 全局配置；用于读取召回与冲突消解开关。

    异常:
        ValueError: 工厂为 ``None`` 时。
    """

    def __init__(
        self,
        history_factory: HistoryFactory,
        hybrid_recall: HybridRecall | None = None,
        *,
        settings: MedMemorySettings | None = None,
    ) -> None:
        if history_factory is None:
            raise ValueError("history_factory must not be None")
        self._history_factory = history_factory
        resolved = settings or MedMemorySettings()
        self._conflict_resolution = resolved.conflict_resolution
        self._include_invalidated = resolved.include_invalidated
        self._consolidation = resolved.consolidation
        if hybrid_recall is None:
            hybrid_recall = HybridRecall(
                default_channels(),
                HybridRecallConfig(enabled=resolved.hybrid_recall, rrf_k=resolved.rrf_k),
            )
        self._hybrid_recall = hybrid_recall

    @property
    def hybrid_recall(self) -> HybridRecall:
        """本工具层使用的混合召回引擎。"""
        return self._hybrid_recall

    @property
    def conflict_resolution(self) -> bool:
        """是否启用记忆冲突消解。"""
        return self._conflict_resolution

    @property
    def include_invalidated(self) -> bool:
        """冲突消解开启时，召回是否包含已失效的记忆。"""
        return self._include_invalidated

    @property
    def consolidation(self) -> bool:
        """是否启用分层整合（摘要 / 反思）。"""
        return self._consolidation

    def _recall_messages(
        self,
        history: MedChatMessageHistory,
        limit: int | None = None,
    ) -> list[MedMessage]:
        """按冲突消解开关读取召回候选。

        关闭时与原有时序读取完全一致；开启时只返回当前有效的记忆，
        ``include_invalidated`` 为真时额外保留已失效 / 已过期的条目。
        """
        if not self._conflict_resolution:
            return history.get_med_messages(limit)
        return history.get_effective_med_messages(
            limit,
            include_invalidated=self._include_invalidated,
        )

    def _history(self, session_id: str) -> MedChatMessageHistory:
        """解析会话存储并校验命名空间。

        参数:
            session_id: 会话 ID。

        返回:
            会话存储句柄。

        异常:
            ValueError: 会话 ID 为空时。
        """
        if session_id is None or not session_id.strip():
            raise ValueError("session_id must not be blank")
        return self._history_factory(session_id.strip())

    def remember(
        self,
        session_id: str,
        content: str,
        role: str = "patient",
        metadata: Mapping[str, str] | None = None,
        memory_type: str | MemoryType | None = None,
    ) -> dict[str, object]:
        """写入一条消息。

        冲突消解开启时：``valid_from`` 缺省补为写入时刻；与已有有效记忆共享主题或实体时，
        新记忆的 ``supersedes`` 记录被取代的旧记忆 ID，旧记忆仍保留在历史中但不再被召回。

        参数:
            session_id: 会话 ID。
            content: 消息正文。
            role: ``patient`` / ``doctor`` / ``assistant`` / ``system``。
            metadata: 扩展标签（实体 / 主题 / 有效期等，见 ``medmemory.domain.validity``）。
            memory_type: 可选记忆类型（``working`` / ``semantic`` / ``episodic`` /
                ``procedural``，大小写不敏感）；给出时写入 ``memory_type`` 元数据键，
                未给出时不写该键，读取方按默认类型 ``episodic`` 处理。

        返回:
            写入结果（``session_id``、``message_id``、``role``；给出 ``memory_type`` 时
            另有 ``memory_type``；冲突消解开启时另有 ``invalidated`` 列出被取代的旧记忆 ID）。

        异常:
            ValueError: 正文为空、角色非法或记忆类型非法时。
        """
        if content is None or not content.strip():
            raise ValueError("content must not be blank")
        history = self._history(session_id)
        try:
            message_role = MessageRole(role)
        except ValueError as exc:
            raise ValueError(f"unknown role: {role!r}") from exc
        resolved_type = coerce_memory_type(memory_type)
        tags = {str(key): str(value) for key, value in (metadata or {}).items()}
        if resolved_type is not None:
            tags[MEMORY_TYPE] = resolved_type.value
        message = MedMessage(
            session_id=history.session_id,
            tenant_id=history.tenant_id,
            dept_id=history.dept_id,
            patient_id=history.patient_id,
            role=message_role,
            content=content,
            created_at=now_millis(),
            metadata=tags,
        )
        invalidated: list[str] = []
        if self._conflict_resolution:
            message, invalidated = self._resolve_conflicts(history, message)
        history.add_med_messages([message])
        result: dict[str, object] = {
            "stored": True,
            "session_id": history.session_id,
            "message_id": message.message_id,
            "role": message_role.value,
        }
        if resolved_type is not None:
            result["memory_type"] = resolved_type.value
        if self._conflict_resolution:
            result["invalidated"] = invalidated
        return result

    def _resolve_conflicts(
        self,
        history: MedChatMessageHistory,
        message: MedMessage,
    ) -> tuple[MedMessage, list[str]]:
        """为待写入记忆补齐有效期并登记它取代的旧记忆。

        参数:
            history: 目标会话存储。
            message: 待写入的新记忆。

        返回:
            ``(补齐元数据后的新记忆, 被取代的旧记忆 ID 列表)``。
        """
        if VALID_FROM not in message.metadata:
            message = with_metadata(message, {VALID_FROM: str(message.created_at)})
        if not is_effective(message, now_ms=message.created_at):
            # 新记忆写入时已过期 / 尚未生效：它是历史记录，不应让当前记忆失效。
            return message, []
        conflicts = [
            old for old in history.get_effective_med_messages() if messages_conflict(old, message)
        ]
        if not conflicts:
            return message, []
        old_ids = [old.message_id for old in conflicts]
        return supersede(message, old_ids), old_ids

    def recall(
        self,
        session_id: str,
        limit: int = 10,
        query: str | None = None,
        entities: Sequence[str] | None = None,
        memory_types: Iterable[str | MemoryType | None] | str | MemoryType | None = None,
    ) -> list[dict[str, object]]:
        """读取会话消息。

        未给出 ``query`` 或混合召回关闭时保持原有时序语义：返回最近 ``limit`` 条，
        按时间升序。给出 ``query`` 且启用混合召回时，对会话全部消息做多通道
        （关键词 / 实体 / 新近度，注入时再加向量）RRF 融合，按融合得分返回前
        ``limit`` 条，并附带 ``score`` 与 ``ranks``。

        ``memory_types`` 在两条路径上都**先于截断与排序**生效：先筛出指定类型的
        候选，再做时序截断或 RRF 融合。不传时不过滤，结果与原来完全一致。

        参数:
            session_id: 会话 ID。
            limit: 最多返回条数。
            query: 查询文本；``None`` 表示按时序召回。
            entities: 查询实体（本库不做实体抽取，由调用方给出）。
            memory_types: 记忆类型过滤（单个类型或可多选的序列，大小写不敏感）；
                未标记类型的消息按默认类型 ``episodic`` 参与匹配。

        返回:
            消息列表（``message_id`` / ``role`` / ``content`` / ``created_at``，
            混合召回时另含 ``score`` 与 ``ranks``）。

        异常:
            ValueError: 会话 ID 为空、``limit`` 非正、记忆类型非法或通道参数非法时。
        """
        history = self._history(session_id)
        types = normalize_memory_types(memory_types)
        if query is None or not self._hybrid_recall.enabled:
            if types is None:
                return [
                    _message_payload(message) for message in self._recall_messages(history, limit)
                ]
            if limit <= 0:
                raise ValidationError("limit must be a positive integer")
            messages = select_by_memory_type(self._recall_messages(history), types)[-limit:]
            return [_message_payload(message) for message in messages]
        if limit <= 0:
            raise ValueError("limit must be a positive integer")
        messages = self._recall_messages(history)
        if types is not None:
            messages = select_by_memory_type(messages, types)
        items = [
            RecallItem(
                doc_id=message.message_id,
                text=message.content,
                entities=message_entities(message),
                updated_at=message.created_at,
            )
            for message in messages
        ]
        result = self._hybrid_recall.recall(
            RecallQuery(text=query, entities=tuple(entities or ())),
            items,
            limit=limit,
        )
        by_id = {message.message_id: message for message in messages}
        return [
            {
                **_message_payload(by_id[hit.doc_id]),
                "score": hit.score,
                "ranks": dict(hit.ranks),
            }
            for hit in result.hits
        ]

    def forget(self, session_id: str) -> dict[str, object]:
        """清空会话消息。

        参数:
            session_id: 会话 ID。

        返回:
            清理结果。

        异常:
            ValueError: 会话 ID 为空时。
        """
        history = self._history(session_id)
        history.clear()
        return {"cleared": True, "session_id": history.session_id}

    def consolidate(
        self,
        session_id: str,
        *,
        window: int | None = None,
        threshold: int | None = None,
        dry_run: bool = False,
        reflect: bool = True,
    ) -> dict[str, object]:
        """生成结构化摘要；启用分层整合后写入摘要记忆与语义反思。

        分层整合关闭（默认）时，本方法只返回条数、角色分布、总字符数与首末消息 id，
        不写库、行为与原来一致；分层参数只在开启后生效，非法取值始终被拒绝。

        开启后按两层整合：

        * 摘要层：把最近 ``window`` 条之外的旧消息折叠成一条摘要记忆，
          元数据记录来源 ID（可回看原文）；
        * 反思层：按主题 / 实体分组，把组内最新结论提炼成 ``semantic`` 记忆，
          元数据记录证据来源，重复反思会被去重。

        ``dry_run`` 只返回将要写入的内容，不修改会话。

        参数:
            session_id: 会话 ID。
            window: 保留原文的最近消息条数；缺省取 ``DEFAULT_SUMMARY_WINDOW``。
            threshold: 触发摘要的最少候选条数；缺省取 ``DEFAULT_SUMMARY_THRESHOLD``。
            dry_run: 为真时只做规划、不写入。
            reflect: 是否执行反思层。

        返回:
            关闭时：条数、角色分布、总字符数、首末消息 id。
            开启时：``message_count`` / ``dry_run`` / ``summary`` / ``reflections`` /
            ``skipped``，每项整合记忆含正文、来源、取代关系与写入的 ``message_id``
            （``dry_run`` 时为 ``None``）。

        异常:
            ValueError: 会话 ID 为空或分层参数非法时。
        """
        if window is not None and window < 0:
            raise ValueError("window must be non-negative")
        if threshold is not None and threshold < 1:
            raise ValueError("threshold must be a positive integer")
        history = self._history(session_id)
        if not self._consolidation:
            return self._consolidate_stats(history)
        resolved_window = DEFAULT_SUMMARY_WINDOW if window is None else window
        resolved_threshold = DEFAULT_SUMMARY_THRESHOLD if threshold is None else threshold
        messages = history.get_med_messages()
        window_plan = select_summary_window(
            messages,
            window=resolved_window,
            threshold=resolved_threshold,
        )
        created_at = now_millis()
        pending: list[MedMessage] = []
        summary_report: dict[str, object] | None = None
        if window_plan.summarized:
            sources = window_plan.source_ids
            metadata = consolidation_metadata(
                SUMMARY_KIND,
                sources,
                valid_from=window_plan.summarized[0].created_at,
                memory_type=MemoryType.EPISODIC,
                supersedes=sources,
            )
            summary = _memory_message(
                history,
                build_summary_text(window_plan.summarized),
                metadata,
                created_at=created_at,
            )
            pending.append(summary)
            summary_report = {
                "kind": SUMMARY_KIND,
                "memory_type": MemoryType.EPISODIC.value,
                "content": summary.content,
                "sources": list(sources),
                "source_count": len(sources),
                "supersedes": list(sources),
                "message_id": None if dry_run else summary.message_id,
            }
        reflections: list[dict[str, object]] = []
        skipped: list[dict[str, object]] = []
        if reflect:
            reflection_plan = select_reflections(messages)
            for candidate in reflection_plan.candidates:
                metadata = {
                    **consolidation_metadata(
                        REFLECTION_KIND,
                        candidate.sources,
                        valid_from=candidate.valid_from,
                        memory_type=MemoryType.SEMANTIC,
                        supersedes=candidate.supersedes,
                    ),
                    **candidate.key_metadata,
                }
                reflection = _memory_message(
                    history,
                    candidate.content,
                    metadata,
                    created_at=created_at,
                )
                pending.append(reflection)
                reflections.append(
                    {
                        "kind": REFLECTION_KIND,
                        "key": candidate.key,
                        "memory_type": MemoryType.SEMANTIC.value,
                        "content": candidate.content,
                        "sources": list(candidate.sources),
                        "source_count": len(candidate.sources),
                        "supersedes": list(candidate.supersedes),
                        "message_id": None if dry_run else reflection.message_id,
                    }
                )
            skipped = [
                {"kind": REFLECTION_KIND, "key": item.key, "reason": item.reason}
                for item in reflection_plan.skipped
            ]
        if pending and not dry_run:
            history.add_med_messages(pending)
        return {
            "session_id": history.session_id,
            "message_count": len(messages),
            "dry_run": dry_run,
            "summary": summary_report,
            "reflections": reflections,
            "skipped": skipped,
        }

    def _consolidate_stats(self, history: MedChatMessageHistory) -> dict[str, object]:
        """原有的结构化统计摘要（不分层、不写入）。"""
        messages = history.get_med_messages()
        roles: dict[str, int] = {}
        for message in messages:
            roles[message.role.value] = roles.get(message.role.value, 0) + 1
        return {
            "session_id": history.session_id,
            "message_count": len(messages),
            "roles": roles,
            "total_chars": sum(len(message.content) for message in messages),
            "first_message_id": messages[0].message_id if messages else None,
            "last_message_id": messages[-1].message_id if messages else None,
        }

    def snapshot(self, session_id: str, limit: int = 5) -> dict[str, object]:
        """生成会话的结构化记忆快照（供 MCP resource 读取）。

        参数:
            session_id: 会话 ID。
            limit: 最近消息条数，必须是正整数。

        返回:
            会话命名空间（``session_id`` / ``tenant_id`` / ``dept_id`` / ``patient_id``）、
            消息总数，以及最近 ``limit`` 条消息的 ``role`` 与截断后的 ``content``。

        异常:
            ValueError: 会话 ID 为空或 ``limit`` 非正时。
        """
        if limit <= 0:
            raise ValueError("limit must be a positive integer")
        history = self._history(session_id)
        messages = history.get_med_messages()
        return {
            "session_id": history.session_id,
            "tenant_id": history.tenant_id,
            "dept_id": history.dept_id,
            "patient_id": history.patient_id,
            "message_count": len(messages),
            "recent_messages": [
                {
                    "role": message.role.value,
                    "content": _summarise_content(message.content),
                }
                for message in messages[-limit:]
            ],
        }
