"""MCP server 冒烟测试：工具与资源已注册，不真正启动 stdio。"""

from __future__ import annotations

import asyncio
import json
import uuid

from medmemory.mcp.server import build_server
from medmemory.mcp.tools import MemoryTools
from medmemory.stores.memory_store import InMemoryMedHistory

EXPECTED_TOOLS = {"remember", "recall", "forget", "consolidate"}
EXPECTED_RESOURCE_TEMPLATES = {"session://memory/{session_id}"}


def _factory(session_id: str) -> InMemoryMedHistory:
    return InMemoryMedHistory(
        session_id=session_id, tenant_id="hosp-a", dept_id="cardio", patient_id="p-1"
    )


def test_build_server_registers_the_memory_tools() -> None:
    server = build_server(_factory)

    tools = asyncio.run(server.list_tools())

    assert {tool.name for tool in tools} == EXPECTED_TOOLS


def test_consolidate_tool_exposes_layered_parameters() -> None:
    """consolidate 工具签名包含分层整合参数（开关在工具层判定）。"""
    server = build_server(_factory)

    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}

    properties = tools["consolidate"].inputSchema["properties"]
    assert {"session_id", "window", "threshold", "dry_run", "reflect"} <= set(properties)


def test_build_server_registers_the_memory_resource() -> None:
    server = build_server(_factory)

    templates = asyncio.run(server.list_resource_templates())

    assert {template.uriTemplate for template in templates} == EXPECTED_RESOURCE_TEMPLATES


def _call_tool(server, name: str, arguments: dict) -> list:
    """兼容 mcp 1.9 与 1.30 的 call_tool 返回：后者会把内容列表包在元组首位。"""
    result = asyncio.run(server.call_tool(name, arguments))
    return result[0] if isinstance(result, tuple) else result


def test_remember_and_recall_expose_memory_types() -> None:
    """工具签名透传 memory_type / memory_types：写入标记类型，召回按类型过滤。"""
    server = build_server(_factory)
    session_id = f"types-{uuid.uuid4().hex[:8]}"
    _call_tool(
        server,
        "remember",
        {"session_id": session_id, "content": "高血压病史", "memory_type": "semantic"},
    )
    _call_tool(server, "remember", {"session_id": session_id, "content": "头晕三天"})

    contents = _call_tool(server, "recall", {"session_id": session_id, "memory_types": "semantic"})

    # 列表结果的每个元素各是一条 TextContent（JSON 文本）。
    payload = [json.loads(item.text) for item in contents]
    assert [item["content"] for item in payload] == ["高血压病史"]


def test_memory_resource_returns_snapshot_json() -> None:
    server = build_server(_factory)
    session_id = f"snapshot-{uuid.uuid4().hex[:8]}"
    MemoryTools(_factory).remember(session_id, "头晕三天", role="patient")

    contents = asyncio.run(server.read_resource(f"session://memory/{session_id}"))

    payload = json.loads(contents[0].content)
    assert payload["session_id"] == session_id
    assert payload["tenant_id"] == "hosp-a"
    assert payload["message_count"] == 1
    assert payload["recent_messages"] == [{"role": "patient", "content": "头晕三天"}]
