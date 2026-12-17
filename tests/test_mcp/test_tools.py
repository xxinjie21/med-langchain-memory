"""MCP 工具层测试：用内存存储验证 remember / recall / forget / consolidate / snapshot。"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import cast

import pytest

from medmemory.mcp.tools import SNAPSHOT_PREVIEW_CHARS, MemoryTools
from medmemory.retrieval import HybridRecall, HybridRecallConfig, default_channels
from medmemory.stores.memory_store import InMemoryMedHistory

TENANT = "hosp-a"
DEPT = "cardio"
PATIENT = "p-1"


def _tools_with(hybrid: HybridRecall | None) -> MemoryTools:
    """用独立租户装配工具实例，避免内存存储的跨实例共享造成测试串扰。"""
    tenant = f"{TENANT}-{uuid.uuid4().hex[:8]}"
    stores: dict[str, InMemoryMedHistory] = {}

    def factory(session_id: str) -> InMemoryMedHistory:
        return stores.setdefault(
            session_id,
            InMemoryMedHistory(
                session_id=session_id, tenant_id=tenant, dept_id=DEPT, patient_id=PATIENT
            ),
        )

    return MemoryTools(factory, hybrid)


@pytest.fixture
def tools() -> MemoryTools:
    """默认装配（混合召回开关取环境变量，未设置时为关闭）。"""
    return _tools_with(None)


@pytest.fixture
def hybrid_tools() -> MemoryTools:
    """启用混合召回（关键词/实体/新近度三通道）。"""
    return _tools_with(HybridRecall(default_channels(), HybridRecallConfig(enabled=True)))


@pytest.fixture
def legacy_tools() -> MemoryTools:
    """显式关闭混合召回，用于对照原有时序召回行为。"""
    return _tools_with(HybridRecall(default_channels(), HybridRecallConfig(enabled=False)))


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


def test_recall_without_query_returns_recent_messages_in_chronological_order(
    legacy_tools: MemoryTools,
) -> None:
    """不给查询时保持原有时序语义：最近 limit 条，时间升序。"""
    for content in ("第一条", "第二条", "第三条"):
        legacy_tools.remember("s-1", content)

    assert [m["content"] for m in legacy_tools.recall("s-1", limit=2)] == ["第二条", "第三条"]


def test_recall_with_query_stays_legacy_when_hybrid_disabled(
    legacy_tools: MemoryTools,
) -> None:
    """开关关闭时，即使给出 query 也不改变原召回结果与返回形状。"""
    for content in ("头晕", "高血压", "复查"):
        legacy_tools.remember("s-1", content)

    recalled = legacy_tools.recall("s-1", query="头晕")

    assert [m["content"] for m in recalled] == ["头晕", "高血压", "复查"]
    assert all("score" not in message for message in recalled)


def test_recall_with_query_uses_hybrid_ranking(hybrid_tools: MemoryTools) -> None:
    """开启后按 RRF 融合得分返回，并附带 score / ranks。"""
    hybrid_tools.remember("s-1", "患者主诉头晕三天")
    hybrid_tools.remember("s-1", "患者有高血压病史")
    hybrid_tools.remember("s-1", "建议监测血压")

    recalled = hybrid_tools.recall("s-1", query="头晕")

    assert recalled[0]["content"] == "患者主诉头晕三天"
    assert recalled[0]["score"] > 0
    ranks = cast(dict[str, int], recalled[0]["ranks"])
    assert ranks["keyword"] == 1


def test_recall_hybrid_rejects_non_positive_limit(hybrid_tools: MemoryTools) -> None:
    """边界：混合召回路径同样校验 limit。"""
    with pytest.raises(ValueError, match="limit"):
        hybrid_tools.recall("s-1", limit=0, query="头晕")


def test_memory_tools_reads_hybrid_switch_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """默认装配读取 MED_MEMORY_HYBRID_RECALL / MED_MEMORY_RRF_K。"""
    monkeypatch.setenv("MED_MEMORY_HYBRID_RECALL", "1")
    monkeypatch.setenv("MED_MEMORY_RRF_K", "30")

    tools = _tools_with(None)

    assert tools.hybrid_recall.enabled is True
    assert tools.hybrid_recall.rrf_k == 30
