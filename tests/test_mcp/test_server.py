"""MCP server 冒烟测试：工具已注册，不真正启动 stdio。"""

from __future__ import annotations

import asyncio

from medmemory.mcp.server import build_server
from medmemory.stores.memory_store import InMemoryMedHistory

EXPECTED_TOOLS = {"remember", "recall", "forget", "consolidate"}


def _factory(session_id: str) -> InMemoryMedHistory:
    return InMemoryMedHistory(
        session_id=session_id, tenant_id="hosp-a", dept_id="cardio", patient_id="p-1"
    )


def test_build_server_registers_the_memory_tools() -> None:
    server = build_server(_factory)

    tools = asyncio.run(server.list_tools())

    assert {tool.name for tool in tools} == EXPECTED_TOOLS
