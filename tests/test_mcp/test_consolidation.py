"""分层整合在 MCP 工具层的测试：开关、窗口、来源保留、反思去重与 dry-run。"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import cast

import pytest

from medmemory.config import MedMemorySettings
from medmemory.domain.consolidation import (
    CONSOLIDATION,
    REFLECTION_KIND,
    SOURCE_COUNT,
    SOURCES,
    SUMMARY_KIND,
)
from medmemory.domain.memory_type import MEMORY_TYPE
from medmemory.domain.validity import SUPERSEDES, TOPIC, VALID_FROM
from medmemory.mcp.tools import MemoryTools
from medmemory.stores.memory_store import InMemoryMedHistory

DEPT = "cardio"
PATIENT = "p-1"


def _factory(
    tenant: str,
) -> tuple[dict[str, InMemoryMedHistory], Callable[[str], InMemoryMedHistory]]:
    """构造独立租户下的会话工厂，避免内存存储跨测试串扰。"""
    stores: dict[str, InMemoryMedHistory] = {}

    def factory(session_id: str) -> InMemoryMedHistory:
        return stores.setdefault(
            session_id,
            InMemoryMedHistory(
                session_id=session_id, tenant_id=tenant, dept_id=DEPT, patient_id=PATIENT
            ),
        )

    return stores, factory


def _tools(*, consolidation: bool = True) -> tuple[MemoryTools, dict[str, InMemoryMedHistory]]:
    """装配工具实例并返回底层会话表。"""
    tenant = f"hosp-{uuid.uuid4().hex[:8]}"
    stores, factory = _factory(tenant)
    settings = MedMemorySettings(consolidation=consolidation)
    return MemoryTools(factory, settings=settings), stores


def _remember_many(tools: MemoryTools, count: int, session_id: str = "s-1") -> list[str]:
    """写入 ``count`` 条消息并返回它们的 ID。"""
    ids: list[str] = []
    for index in range(count):
        stored = tools.remember(session_id, f"消息{index}")
        ids.append(str(stored["message_id"]))
    return ids


class TestSwitch:
    def test_default_is_off_and_legacy_report_is_unchanged(self) -> None:
        tools, stores = _tools(consolidation=False)
        tools.remember("s-1", "头晕")
        tools.remember("s-1", "建议休息", role="assistant")

        report = tools.consolidate("s-1")

        assert tools.consolidation is False
        assert report["message_count"] == 2
        assert report["roles"] == {"patient": 1, "assistant": 1}
        assert "summary" not in report
        assert "reflections" not in report
        assert stores["s-1"].size == 2

    def test_env_switch_enables_consolidation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MED_MEMORY_CONSOLIDATION", "1")
        tenant = f"hosp-{uuid.uuid4().hex[:8]}"
        _, factory = _factory(tenant)

        assert MemoryTools(factory).consolidation is True

    def test_invalid_layered_parameters_are_rejected_even_when_off(self) -> None:
        tools, _ = _tools(consolidation=False)

        with pytest.raises(ValueError, match="window"):
            tools.consolidate("s-1", window=-1)
        with pytest.raises(ValueError, match="threshold"):
            tools.consolidate("s-1", threshold=0)


class TestSummaryLayer:
    def test_summarizes_messages_outside_the_window(self) -> None:
        tools, stores = _tools()
        ids = _remember_many(tools, 8)
        first_created_at = stores["s-1"].get_med_messages()[0].created_at

        report = tools.consolidate("s-1", window=3, reflect=False)

        summary = cast(dict[str, object], report["summary"])
        assert summary["sources"] == ids[:5]
        assert summary["source_count"] == 5
        assert summary["message_id"] is not None

        messages = stores["s-1"].get_med_messages()
        stored = next(
            message for message in messages if message.metadata.get(CONSOLIDATION) == SUMMARY_KIND
        )
        assert stored.content.startswith("[摘要]")
        assert stored.metadata[MEMORY_TYPE] == "episodic"
        assert stored.metadata[SOURCES] == ",".join(ids[:5])
        assert stored.metadata[SOURCE_COUNT] == "5"
        assert stored.metadata[VALID_FROM] == str(first_created_at)
        assert stored.metadata[SUPERSEDES] == ",".join(ids[:5])

    def test_originals_are_kept_for_review(self) -> None:
        tools, stores = _tools()
        ids = _remember_many(tools, 5)

        tools.consolidate("s-1", window=1, reflect=False)

        stored_ids = {message.message_id for message in stores["s-1"].get_med_messages()}
        assert set(ids) <= stored_ids

    def test_summary_participates_in_default_recall(self) -> None:
        tools, _ = _tools()
        _remember_many(tools, 5)

        tools.consolidate("s-1", window=1, reflect=False)

        recalled = tools.recall("s-1")
        assert any(str(item["content"]).startswith("[摘要]") for item in recalled)

    def test_threshold_not_met_writes_nothing(self) -> None:
        tools, stores = _tools()
        _remember_many(tools, 8)
        before = stores["s-1"].size

        report = tools.consolidate("s-1", window=3, threshold=6, reflect=False)

        assert report["summary"] is None
        assert stores["s-1"].size == before

    def test_second_run_does_not_summarize_the_same_sources(self) -> None:
        tools, stores = _tools()
        _remember_many(tools, 8)
        tools.consolidate("s-1", window=3, reflect=False)
        after_first = stores["s-1"].size

        report = tools.consolidate("s-1", window=3, reflect=False)

        assert report["summary"] is None
        assert stores["s-1"].size == after_first


class TestReflectionLayer:
    def test_reflection_is_semantic_with_evidence_sources(self) -> None:
        tools, stores = _tools()
        first = str(
            tools.remember("s-1", "患者血压 150/95", metadata={TOPIC: "血压"})["message_id"]
        )
        second = str(
            tools.remember("s-1", "复测血压 120/80", metadata={TOPIC: "血压"})["message_id"]
        )
        latest_created_at = stores["s-1"].get_med_messages()[-1].created_at

        report = tools.consolidate("s-1", window=100)

        reflections = cast(list[dict[str, object]], report["reflections"])
        assert len(reflections) == 1
        assert reflections[0]["key"] == "topic:血压"
        assert reflections[0]["sources"] == [first, second]

        stored = next(
            message
            for message in stores["s-1"].get_med_messages()
            if message.metadata.get(CONSOLIDATION) == REFLECTION_KIND
        )
        assert stored.metadata[MEMORY_TYPE] == "semantic"
        assert stored.metadata[TOPIC] == "血压"
        assert stored.metadata[SOURCES] == f"{first},{second}"
        assert stored.metadata[VALID_FROM] == str(latest_created_at)

    def test_repeated_reflection_is_deduplicated(self) -> None:
        tools, stores = _tools()
        tools.remember("s-1", "患者血压 150/95", metadata={TOPIC: "血压"})
        tools.remember("s-1", "复测血压 120/80", metadata={TOPIC: "血压"})
        tools.consolidate("s-1", window=100)
        after_first = stores["s-1"].size

        report = tools.consolidate("s-1", window=100)

        assert report["reflections"] == []
        skipped = cast(list[dict[str, object]], report["skipped"])
        assert skipped == [{"kind": REFLECTION_KIND, "key": "topic:血压", "reason": "duplicate"}]
        assert stores["s-1"].size == after_first

    def test_reflect_false_skips_the_reflection_layer(self) -> None:
        tools, _ = _tools()
        tools.remember("s-1", "患者血压 150/95", metadata={TOPIC: "血压"})
        tools.remember("s-1", "复测血压 120/80", metadata={TOPIC: "血压"})

        report = tools.consolidate("s-1", window=100, reflect=False)

        assert report["reflections"] == []


class TestDryRun:
    def test_dry_run_plans_without_writing(self) -> None:
        tools, stores = _tools()
        _remember_many(tools, 4)
        tools.remember("s-1", "患者血压 150/95", metadata={TOPIC: "血压"})
        tools.remember("s-1", "复测血压 120/80", metadata={TOPIC: "血压"})
        before = stores["s-1"].size

        report = tools.consolidate("s-1", window=2, dry_run=True)

        assert report["dry_run"] is True
        summary = cast(dict[str, object], report["summary"])
        assert summary["message_id"] is None
        reflections = cast(list[dict[str, object]], report["reflections"])
        assert reflections[0]["message_id"] is None
        assert stores["s-1"].size == before
