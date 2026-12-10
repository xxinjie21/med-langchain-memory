"""MCP 工具层测试：用内存存储验证 remember / recall / forget / consolidate。"""

from __future__ import annotations

import uuid

import pytest

from medmemory.mcp.tools import MemoryTools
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
