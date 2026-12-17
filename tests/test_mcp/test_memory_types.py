"""记忆类型在 MCP 工具层的测试：写入、过滤与失效标记 / 混合召回的交互。"""

from __future__ import annotations

import uuid

import pytest

from medmemory.config import MedMemorySettings
from medmemory.domain.memory_type import MEMORY_TYPE, MemoryType
from medmemory.domain.validity import TOPIC
from medmemory.mcp.tools import MemoryTools
from medmemory.retrieval import HybridRecall, HybridRecallConfig, default_channels
from medmemory.stores.memory_store import InMemoryMedHistory

DEPT = "cardio"
PATIENT = "p-1"


def _tools(
    *,
    conflict_resolution: bool = False,
    include_invalidated: bool = False,
    hybrid: HybridRecall | None = None,
) -> tuple[MemoryTools, dict[str, InMemoryMedHistory]]:
    """用独立租户装配工具实例，返回工具与底层会话表。"""
    tenant = f"hosp-{uuid.uuid4().hex[:8]}"
    stores: dict[str, InMemoryMedHistory] = {}

    def factory(session_id: str) -> InMemoryMedHistory:
        return stores.setdefault(
            session_id,
            InMemoryMedHistory(
                session_id=session_id, tenant_id=tenant, dept_id=DEPT, patient_id=PATIENT
            ),
        )

    settings = MedMemorySettings(
        conflict_resolution=conflict_resolution,
        include_invalidated=include_invalidated,
    )
    return MemoryTools(factory, hybrid, settings=settings), stores


def _hybrid() -> HybridRecall:
    return HybridRecall(default_channels(), HybridRecallConfig(enabled=True))


def _contents(messages: list[dict[str, object]]) -> list[str]:
    return [str(message["content"]) for message in messages]


class TestRemember:
    def test_memory_type_is_stored_in_metadata(self) -> None:
        tools, stores = _tools()

        stored = tools.remember("s-1", "高血压病史", memory_type="semantic")

        assert stored["memory_type"] == "semantic"
        assert stores["s-1"].get_med_messages()[0].metadata[MEMORY_TYPE] == "semantic"

    def test_memory_type_is_case_insensitive(self) -> None:
        tools, stores = _tools()

        tools.remember("s-1", "内容", memory_type="SEMANTIC")

        assert stores["s-1"].get_med_messages()[0].metadata[MEMORY_TYPE] == "semantic"

    def test_without_memory_type_metadata_and_result_are_unchanged(self) -> None:
        """不传类型：不写元数据键，返回形状与原来一致，读取时按默认类型处理。"""
        tools, stores = _tools()

        stored = tools.remember("s-1", "头晕三天")

        assert "memory_type" not in stored
        assert MEMORY_TYPE not in stores["s-1"].get_med_messages()[0].metadata
        assert _contents(tools.recall("s-1", memory_types=["episodic"])) == ["头晕三天"]

    def test_metadata_is_kept_alongside_memory_type(self) -> None:
        tools, stores = _tools()

        tools.remember("s-1", "内容", metadata={TOPIC: "血压"}, memory_type="working")

        metadata = stores["s-1"].get_med_messages()[0].metadata
        assert metadata == {TOPIC: "血压", MEMORY_TYPE: "working"}

    def test_unknown_memory_type_is_rejected(self) -> None:
        tools, stores = _tools()

        with pytest.raises(ValueError, match="memory type"):
            tools.remember("s-1", "内容", memory_type="dream")

        assert stores["s-1"].get_med_messages() == []


class TestRecallFilter:
    def test_filter_single_type(self) -> None:
        tools, _ = _tools()
        tools.remember("s-1", "头晕三天", memory_type="episodic")
        tools.remember("s-1", "高血压病史", memory_type="semantic")

        assert _contents(tools.recall("s-1", memory_types=["semantic"])) == ["高血压病史"]

    def test_filter_multiple_types_keeps_chronological_order(self) -> None:
        tools, _ = _tools()
        tools.remember("s-1", "工作记忆", memory_type="working")
        tools.remember("s-1", "情景记忆")
        tools.remember("s-1", "语义记忆", memory_type="semantic")
        tools.remember("s-1", "程序记忆", memory_type="procedural")

        recalled = tools.recall("s-1", memory_types=MemoryType.SEMANTIC)

        assert _contents(recalled) == ["语义记忆"]
        assert _contents(tools.recall("s-1", memory_types=["semantic", "episodic", "working"])) == [
            "工作记忆",
            "情景记忆",
            "语义记忆",
        ]

    def test_no_filter_returns_everything_as_before(self) -> None:
        tools, _ = _tools()
        for content in ("第一条", "第二条", "第三条"):
            tools.remember("s-1", content)

        assert _contents(tools.recall("s-1")) == ["第一条", "第二条", "第三条"]

    def test_empty_filter_means_no_filter(self) -> None:
        tools, _ = _tools()
        tools.remember("s-1", "第一条")
        tools.remember("s-1", "第二条")

        assert _contents(tools.recall("s-1", memory_types=[])) == ["第一条", "第二条"]

    def test_filter_without_match_returns_empty(self) -> None:
        tools, _ = _tools()
        tools.remember("s-1", "头晕三天")

        assert tools.recall("s-1", memory_types=["procedural"]) == []

    def test_filter_applies_before_limit(self) -> None:
        """先过滤再截断：最近一条是情景记忆，也不能挤掉更早的语义记忆。"""
        tools, _ = _tools()
        tools.remember("s-1", "语义一", memory_type="semantic")
        tools.remember("s-1", "情景一")
        tools.remember("s-1", "情景二")

        assert _contents(tools.recall("s-1", limit=1, memory_types=["semantic"])) == ["语义一"]

    def test_unknown_filter_type_is_rejected(self) -> None:
        tools, _ = _tools()
        tools.remember("s-1", "内容")

        with pytest.raises(ValueError, match="memory type"):
            tools.recall("s-1", memory_types=["dream"])


class TestInteractionWithValidity:
    def test_superseded_memory_is_excluded_before_type_filter(self) -> None:
        """被取代的旧记忆即使类型命中也不召回；开启 include_invalidated 才可见。"""
        tools, _ = _tools(conflict_resolution=True)
        tools.remember("s-1", "旧结论", metadata={TOPIC: "诊断"}, memory_type="episodic")
        tools.remember("s-1", "新结论", metadata={TOPIC: "诊断"}, memory_type="semantic")

        assert tools.recall("s-1", memory_types=["episodic"]) == []
        assert _contents(tools.recall("s-1", memory_types=["semantic"])) == ["新结论"]

    def test_include_invalidated_returns_old_memory_under_its_type(self) -> None:
        tools, _ = _tools(conflict_resolution=True, include_invalidated=True)
        tools.remember("s-1", "旧结论", metadata={TOPIC: "诊断"}, memory_type="episodic")
        tools.remember("s-1", "新结论", metadata={TOPIC: "诊断"}, memory_type="semantic")

        assert _contents(tools.recall("s-1", memory_types=["episodic"])) == ["旧结论"]
        assert _contents(tools.recall("s-1", memory_types=["episodic", "semantic"])) == [
            "旧结论",
            "新结论",
        ]

    def test_expired_memory_is_excluded_from_type_filter(self) -> None:
        tools, _ = _tools(conflict_resolution=True)
        tools.remember("s-1", "过期用药", metadata={"valid_to": "1"}, memory_type="procedural")

        assert tools.recall("s-1", memory_types=["procedural"]) == []


class TestInteractionWithHybrid:
    def test_filter_applies_before_rrf_ranking(self) -> None:
        """先过滤再融合：关键词命中的其它类型记忆不得进入候选。"""
        tools, _ = _tools(hybrid=_hybrid())
        tools.remember("s-1", "患者主诉头晕三天")
        tools.remember("s-1", "高血压病史", memory_type="semantic")
        tools.remember("s-1", "建议监测血压", memory_type="semantic")

        assert _contents(tools.recall("s-1", limit=1, query="头晕")) == ["患者主诉头晕三天"]
        filtered = _contents(tools.recall("s-1", limit=1, query="头晕", memory_types=["semantic"]))
        # 过滤后再融合：top-1 只能来自语义记忆，关键词命中的情景记忆不参与排序。
        assert len(filtered) == 1
        assert filtered[0] in {"高血压病史", "建议监测血压"}

    def test_multiple_types_participate_in_ranking(self) -> None:
        tools, _ = _tools(hybrid=_hybrid())
        tools.remember("s-1", "头晕三天", memory_type="episodic")
        tools.remember("s-1", "头晕伴恶心", memory_type="semantic")
        tools.remember("s-1", "血压偏高", memory_type="working")

        recalled = tools.recall("s-1", query="头晕", memory_types=["episodic", "semantic"])

        assert set(_contents(recalled)) == {"头晕三天", "头晕伴恶心"}
        assert all("score" in message for message in recalled)
