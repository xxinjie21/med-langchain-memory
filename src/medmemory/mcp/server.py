"""MCP server：把 :class:`~medmemory.mcp.tools.MemoryTools` 暴露成 MCP 工具（stdio）。

需要可选依赖：``pip install "medmemory[mcp]"``。

注意：本模块**不能**写 ``from __future__ import annotations`` —— FastMCP 在注册工具时
直接对注解做 ``issubclass``，字符串注解会抛 ``TypeError``。
"""

import json
import os
from collections.abc import Callable

from mcp.server.fastmcp import FastMCP

from medmemory.domain.consolidation import DEFAULT_SUMMARY_THRESHOLD, DEFAULT_SUMMARY_WINDOW
from medmemory.mcp.tools import MemoryTools
from medmemory.stores.base import MedChatMessageHistory
from medmemory.stores.factory import StoreFactory


def build_server(history_factory: Callable[[str], MedChatMessageHistory]) -> FastMCP:
    """装配 MCP server。

    参数:
        history_factory: 会话存储工厂。

    返回:
        已注册 remember / recall / forget / consolidate 四个工具，
        以及 ``session://memory/{session_id}`` 记忆快照资源的实例。
    """
    server = FastMCP("medmemory")
    tools = MemoryTools(history_factory)

    @server.tool()
    def remember(
        session_id: str,
        content: str,
        role: str = "patient",
        metadata: dict[str, str] | None = None,
        memory_type: str = "",
    ) -> dict[str, object]:
        """写入一条医疗消息；metadata 可携带实体、主题与有效期标签，memory_type 标记记忆类型。"""
        return tools.remember(session_id, content, role, metadata, memory_type or None)

    @server.tool()
    def recall(
        session_id: str,
        limit: int = 10,
        query: str = "",
        entities: str = "",
        memory_types: str = "",
    ) -> list[dict[str, object]]:
        """读取会话消息；给出 query 且启用混合召回时按相关度返回（entities 逗号分隔）。

        memory_types 为逗号分隔的记忆类型（可多选），先过滤再截断 / 排序。
        """
        parsed_entities = [part.strip() for part in entities.split(",") if part.strip()]
        parsed_types = [part.strip() for part in memory_types.split(",") if part.strip()]
        return tools.recall(
            session_id,
            limit,
            query=query or None,
            entities=parsed_entities or None,
            memory_types=parsed_types or None,
        )

    @server.tool()
    def forget(session_id: str) -> dict[str, object]:
        """清空会话消息。"""
        return tools.forget(session_id)

    @server.tool()
    def consolidate(
        session_id: str,
        window: int = DEFAULT_SUMMARY_WINDOW,
        threshold: int = DEFAULT_SUMMARY_THRESHOLD,
        dry_run: bool = False,
        reflect: bool = True,
    ) -> dict[str, object]:
        """生成会话的结构化摘要。

        启用分层整合（MED_MEMORY_CONSOLIDATION=1）后：window 为保留原文的最近消息数，
        threshold 为触发摘要的最少候选条数，dry_run 只规划不写入，
        reflect 控制是否提炼语义反思。
        """
        return tools.consolidate(
            session_id,
            window=window,
            threshold=threshold,
            dry_run=dry_run,
            reflect=reflect,
        )

    @server.resource(
        "session://memory/{session_id}",
        name="memory_snapshot",
        description="会话记忆快照（JSON）：命名空间、消息总数与最近消息摘要。",
        mime_type="application/json",
    )
    def memory_snapshot(session_id: str) -> str:
        """读取会话记忆快照，返回 JSON 文本。"""
        return json.dumps(tools.snapshot(session_id), ensure_ascii=False)

    return server


def factory_from_env() -> Callable[[str], MedChatMessageHistory]:
    """按环境变量装配存储工厂。

    环境变量:
        MEDMEMORY_BACKEND: 后端名（默认 ``memory``）。
        MEDMEMORY_TENANT_ID / MEDMEMORY_DEPT_ID / MEDMEMORY_PATIENT_ID: 命名空间。

    返回:
        会话存储工厂；同一 session 复用同一实例（memory 后端的数据就在实例里）。
    """
    backend = os.getenv("MEDMEMORY_BACKEND", "memory")
    tenant_id = os.getenv("MEDMEMORY_TENANT_ID", "default")
    dept_id = os.getenv("MEDMEMORY_DEPT_ID", "default")
    patient_id = os.getenv("MEDMEMORY_PATIENT_ID", "default")
    stores: dict[str, MedChatMessageHistory] = {}

    def factory(session_id: str) -> MedChatMessageHistory:
        return stores.setdefault(
            session_id,
            StoreFactory.create(
                backend,
                session_id=session_id,
                tenant_id=tenant_id,
                dept_id=dept_id,
                patient_id=patient_id,
            ),
        )

    return factory


def main() -> None:
    """stdio 入口。"""
    build_server(factory_from_env()).run()


if __name__ == "__main__":
    main()
