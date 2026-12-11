"""MCP 工具层测试：用内存存储验证 remember / recall / forget / consolidate / snapshot。"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import cast

import pytest

from medmemory.mcp.tools import SNAPSHOT_PREVIEW_CHARS, MemoryTools
from medmemory.stores.memory_store import InMemoryMedHistory

TENANT = "hosp-a"
DEPT = "cardio"
PATIENT = "p-1"


@pytest.fixture
def tools() -> MemoryTools:
    """每个测试用独立租户，避免内存存储的跨实例共享造成测试串扰。"""
    tenant = f"{TENANT}-{uuid.uuid4().hex[:8]}"
    stores: dict[str, InMemoryMedHistory] = {}

    def factory(session_id: str) -> InMemoryMedHistory:
        return stores.setdefault(
            session_id,
            InMemoryMedHistory(
                session_id=session_id, tenant_id=tenant, dept_id=DEPT, patient_id=PATIENT
            ),
        )

    return MemoryTools(factory)


def test_remember_then_recall(tools: MemoryTools) -> None:
    stored = tools.remember("s-1", "头晕三天", role="patient")
    assert stored["stored"] is True
    assert stored["session_id"] == "s-1"

    recalled = tools.recall("s-1")
    assert len(recalled) == 1
    assert recalled[0]["content"] == "头晕三天"
    assert recalled[0]["role"] == "patient"


def test_remember_rejects_blank_content(tools: MemoryTools) -> None:
    with pytest.raises(ValueError, match="content"):
        tools.remember("s-1", "  ")


def test_remember_rejects_unknown_role(tools: MemoryTools) -> None:
    with pytest.raises(ValueError, match="role"):
        tools.remember("s-1", "内容", role="robot")


def test_session_id_is_required(tools: MemoryTools) -> None:
    with pytest.raises(ValueError, match="session_id"):
        tools.recall(" ")


def test_forget_clears_the_session(tools: MemoryTools) -> None:
    tools.remember("s-1", "第一条")
    assert tools.forget("s-1")["cleared"] is True
    assert tools.recall("s-1") == []


def test_sessions_are_isolated(tools: MemoryTools) -> None:
    tools.remember("s-1", "会话一")
    tools.remember("s-2", "会话二")

    assert [m["content"] for m in tools.recall("s-1")] == ["会话一"]
    assert [m["content"] for m in tools.recall("s-2")] == ["会话二"]


def test_consolidate_summarises_without_llm(tools: MemoryTools) -> None:
    tools.remember("s-1", "头晕", role="patient")
    tools.remember("s-1", "建议休息", role="assistant")

    summary = tools.consolidate("s-1")

    assert summary["message_count"] == 2
    assert summary["roles"] == {"patient": 1, "assistant": 1}
    assert summary["total_chars"] == len("头晕") + len("建议休息")
    assert summary["first_message_id"] is not None
    assert summary["last_message_id"] is not None


def test_consolidate_empty_session(tools: MemoryTools) -> None:
    summary = tools.consolidate("empty")

    assert summary["message_count"] == 0
    assert summary["first_message_id"] is None
    assert summary["last_message_id"] is None


def test_snapshot_empty_session(tools: MemoryTools) -> None:
    snapshot = tools.snapshot("empty")

    assert snapshot["session_id"] == "empty"
    assert snapshot["tenant_id"]
    assert snapshot["dept_id"] == DEPT
    assert snapshot["patient_id"] == PATIENT
    assert snapshot["message_count"] == 0
    assert snapshot["recent_messages"] == []


def test_snapshot_keeps_namespace_and_recent_roles(tools: MemoryTools) -> None:
    for role, content in (
        ("patient", "头晕三天"),
        ("doctor", "血压偏高"),
        ("assistant", "建议休息"),
        ("system", "提示"),
    ):
        tools.remember("s-1", content, role=role)

    snapshot = tools.snapshot("s-1", limit=3)

    assert snapshot["session_id"] == "s-1"
    assert snapshot["dept_id"] == DEPT
    assert snapshot["patient_id"] == PATIENT
    assert snapshot["message_count"] == 4
    recent = cast(list[dict[str, str]], snapshot["recent_messages"])
    assert [m["role"] for m in recent] == ["doctor", "assistant", "system"]


def test_snapshot_truncates_long_content(tools: MemoryTools) -> None:
    tools.remember("s-1", "长" * 200)

    snapshot = tools.snapshot("s-1")
    recent = cast(list[dict[str, str]], snapshot["recent_messages"])
    content = recent[0]["content"]

    assert len(content) == SNAPSHOT_PREVIEW_CHARS + 1
    assert content.endswith("…")


def test_snapshot_rejects_non_positive_limit(tools: MemoryTools) -> None:
    with pytest.raises(ValueError, match="limit"):
        tools.snapshot("s-1", limit=0)


def test_snapshot_is_isolated_between_tenants() -> None:
    """同一 session_id 在不同租户下必须是互不可见的独立快照。"""
    tenant_a = f"hosp-a-{uuid.uuid4().hex[:8]}"
    tenant_b = f"hosp-b-{uuid.uuid4().hex[:8]}"
    stores: dict[tuple[str, str], InMemoryMedHistory] = {}

    def factory_for(tenant: str) -> Callable[[str], InMemoryMedHistory]:
        def factory(session_id: str) -> InMemoryMedHistory:
            return stores.setdefault(
                (tenant, session_id),
                InMemoryMedHistory(
                    session_id=session_id,
                    tenant_id=tenant,
                    dept_id=DEPT,
                    patient_id=PATIENT,
                ),
            )

        return factory

    tools_a = MemoryTools(factory_for(tenant_a))
    tools_b = MemoryTools(factory_for(tenant_b))
    tools_a.remember("s-1", "A 的消息")
    tools_b.remember("s-1", "B 的消息")

    snapshot_a = tools_a.snapshot("s-1")
    snapshot_b = tools_b.snapshot("s-1")

    assert snapshot_a["tenant_id"] == tenant_a
    assert snapshot_b["tenant_id"] == tenant_b
    recent_a = cast(list[dict[str, str]], snapshot_a["recent_messages"])
    recent_b = cast(list[dict[str, str]], snapshot_b["recent_messages"])
    assert [m["content"] for m in recent_a] == ["A 的消息"]
    assert [m["content"] for m in recent_b] == ["B 的消息"]
