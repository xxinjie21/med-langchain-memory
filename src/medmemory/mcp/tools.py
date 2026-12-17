"""MCP 工具层：把记忆操作暴露成与协议无关的纯方法。

协议（stdio / HTTP）由 :mod:`medmemory.mcp.server` 负责；本模块不依赖 MCP SDK，
因此可以用内存存储完整单测。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from medmemory.config import MedMemorySettings
from medmemory.domain.message import MedMessage, MessageRole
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


def _message_entities(message: MedMessage) -> tuple[str, ...]:
    """从消息元数据收集实体标签。

    约定：键 ``entities`` 的值按逗号分隔，键 ``entity:*`` 的值各自是一个实体。
    本库不做实体抽取，实体由写入方按该约定提供。
    """
    entities: list[str] = []
    for key, value in message.metadata.items():
        if key == "entities":
            entities.extend(part.strip() for part in value.split(","))
        elif key.startswith("entity:"):
            entities.append(value.strip())
    return tuple(entity for entity in entities if entity)


class MemoryTools:
    """记忆工具集合：每次调用通过工厂拿一个会话存储。

    参数:
        history_factory: 会话存储工厂。
        hybrid_recall: 混合召回引擎；缺省按 :class:`MedMemorySettings` 装配
            （关键词 / 实体 / 新近度三通道，向量通道需外部注入嵌入函数）。
        settings: 全局配置；``hybrid_recall`` 缺省时用于读取召回开关。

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
        if hybrid_recall is None:
            resolved = settings or MedMemorySettings()
            hybrid_recall = HybridRecall(
                default_channels(),
                HybridRecallConfig(enabled=resolved.hybrid_recall, rrf_k=resolved.rrf_k),
            )
        self._hybrid_recall = hybrid_recall

    @property
    def hybrid_recall(self) -> HybridRecall:
        """本工具层使用的混合召回引擎。"""
        return self._hybrid_recall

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

    def remember(self, session_id: str, content: str, role: str = "patient") -> dict[str, object]:
        """写入一条消息。

        参数:
            session_id: 会话 ID。
            content: 消息正文。
            role: ``patient`` / ``doctor`` / ``assistant`` / ``system``。

        返回:
            写入结果（``session_id``、``message_id``、``role``）。

        异常:
            ValueError: 正文为空或角色非法时。
        """
        if content is None or not content.strip():
            raise ValueError("content must not be blank")
        history = self._history(session_id)
        try:
            message_role = MessageRole(role)
        except ValueError as exc:
            raise ValueError(f"unknown role: {role!r}") from exc
        message = MedMessage(
            session_id=history.session_id,
            tenant_id=history.tenant_id,
            dept_id=history.dept_id,
            patient_id=history.patient_id,
            role=message_role,
            content=content,
        )
        history.add_med_messages([message])
        return {
            "stored": True,
            "session_id": history.session_id,
            "message_id": message.message_id,
            "role": message_role.value,
        }

    def recall(
        self,
        session_id: str,
        limit: int = 10,
        query: str | None = None,
        entities: Sequence[str] | None = None,
    ) -> list[dict[str, object]]:
        """读取会话消息。

        未给出 ``query`` 或混合召回关闭时保持原有时序语义：返回最近 ``limit`` 条，
        按时间升序。给出 ``query`` 且启用混合召回时，对会话全部消息做多通道
        （关键词 / 实体 / 新近度，注入时再加向量）RRF 融合，按融合得分返回前
        ``limit`` 条，并附带 ``score`` 与 ``ranks``。

        参数:
            session_id: 会话 ID。
            limit: 最多返回条数。
            query: 查询文本；``None`` 表示按时序召回。
            entities: 查询实体（本库不做实体抽取，由调用方给出）。

        返回:
            消息列表（``message_id`` / ``role`` / ``content`` / ``created_at``，
            混合召回时另含 ``score`` 与 ``ranks``）。

        异常:
            ValueError: 会话 ID 为空、``limit`` 非正或通道参数非法时。
        """
        history = self._history(session_id)
        if query is None or not self._hybrid_recall.enabled:
            return [_message_payload(message) for message in history.get_med_messages(limit)]
        if limit <= 0:
            raise ValueError("limit must be a positive integer")
        messages = history.get_med_messages()
        items = [
            RecallItem(
                doc_id=message.message_id,
                text=message.content,
                entities=_message_entities(message),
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

    def consolidate(self, session_id: str) -> dict[str, object]:
        """生成结构化摘要（不调用 LLM）。

        参数:
            session_id: 会话 ID。

        返回:
            条数、角色分布、总字符数、首末消息 id。

        异常:
            ValueError: 会话 ID 为空时。
        """
        history = self._history(session_id)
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
