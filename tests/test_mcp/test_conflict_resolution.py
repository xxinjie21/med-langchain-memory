"""记忆冲突消解测试：时间有效期、失效标记与开关行为。"""

from __future__ import annotations

import uuid

import pytest

from medmemory.config import MedMemorySettings
from medmemory.domain.message import now_millis
from medmemory.domain.validity import (
    INVALIDATED_AT,
    SUPERSEDES,
    TOPIC,
    VALID_FROM,
    VALID_TO,
)
from medmemory.mcp.tools import MemoryTools
from medmemory.retrieval import HybridRecall, HybridRecallConfig, default_channels
from medmemory.stores.memory_store import InMemoryMedHistory

DEPT = "cardio"
PATIENT = "p-1"


def _tools(
    *,
    conflict_resolution: bool = True,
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


def _contents(messages: list[dict[str, object]]) -> list[str]:
    return [str(message["content"]) for message in messages]


class TestConflictResolution:
    def test_conflicting_memory_is_kept_but_not_recalled(self) -> None:
        """同主题新记忆取代旧记忆：两条都保留，召回只返回新的。"""
        tools, stores = _tools()
        old = tools.remember("s-1", "患者血压 150/95", metadata={TOPIC: "血压"})
        new = tools.remember("s-1", "患者血压 120/80", metadata={TOPIC: "血压"})

        assert new["invalidated"] == [old["message_id"]]
        raw = stores["s-1"].get_med_messages()
        assert [m.content for m in raw] == ["患者血压 150/95", "患者血压 120/80"]
        assert raw[1].metadata[SUPERSEDES] == old["message_id"]
        assert _contents(tools.recall("s-1")) == ["患者血压 120/80"]

    def test_shared_entity_also_conflicts(self) -> None:
        """实体标签重合即视为冲突，不要求主题键完全相同。"""
        tools, _ = _tools()
        tools.remember("s-1", "诊断高血压", metadata={"entities": "高血压"})
        second = tools.remember("s-1", "高血压已控制", metadata={"entity:disease": "高血压"})

        assert second["invalidated"]
        assert _contents(tools.recall("s-1")) == ["高血压已控制"]

    def test_different_topics_are_both_recalled(self) -> None:
        tools, _ = _tools()
        tools.remember("s-1", "血压偏高", metadata={TOPIC: "血压"})
        result = tools.remember("s-1", "血糖正常", metadata={TOPIC: "血糖"})

        assert result["invalidated"] == []
        assert _contents(tools.recall("s-1")) == ["血压偏高", "血糖正常"]

    def test_include_invalidated_returns_history(self) -> None:
        """开启 include_invalidated 后旧记忆重新可见。"""
        tools, _ = _tools(include_invalidated=True)
        tools.remember("s-1", "旧结论", metadata={TOPIC: "诊断"})
        tools.remember("s-1", "新结论", metadata={TOPIC: "诊断"})

        assert _contents(tools.recall("s-1")) == ["旧结论", "新结论"]

    def test_hybrid_recall_also_skips_invalidated(self) -> None:
        """混合召回路径同样只看有效记忆。"""
        hybrid = HybridRecall(default_channels(), HybridRecallConfig(enabled=True))
        tools, _ = _tools(hybrid=hybrid)
        tools.remember("s-1", "头晕三天", metadata={TOPIC: "主诉"})
        tools.remember("s-1", "头晕已缓解", metadata={TOPIC: "主诉"})

        recalled = tools.recall("s-1", query="头晕")

        assert _contents(recalled) == ["头晕已缓解"]


class TestTimeValidity:
    def test_expired_memory_is_not_recalled(self) -> None:
        tools, _ = _tools()
        tools.remember("s-1", "旧用药", metadata={VALID_TO: str(now_millis() - 1)})

        assert tools.recall("s-1") == []

    def test_expired_memory_is_visible_when_include_invalidated(self) -> None:
        tools, _ = _tools(include_invalidated=True)
        tools.remember("s-1", "旧用药", metadata={VALID_TO: str(now_millis() - 1)})

        assert _contents(tools.recall("s-1")) == ["旧用药"]

    def test_future_memory_is_hidden_even_with_include_invalidated(self) -> None:
        tools, _ = _tools(include_invalidated=True)
        tools.remember("s-1", "未来用药", metadata={VALID_FROM: str(now_millis() + 60_000)})

        assert tools.recall("s-1") == []

    def test_valid_from_is_filled_on_write(self) -> None:
        """开启后每条记忆都带显式 valid_from，便于下游直接过滤。"""
        tools, stores = _tools()
        tools.remember("s-1", "内容")

        assert stores["s-1"].get_med_messages()[0].metadata[VALID_FROM]


class TestSwitchOff:
    def test_default_off_keeps_existing_recall_behavior(self) -> None:
        """开关关闭：同主题两条都召回，不写 supersedes，返回形状不变。"""
        tools, stores = _tools(conflict_resolution=False)
        first = tools.remember("s-1", "旧结论", metadata={TOPIC: "诊断"})
        second = tools.remember("s-1", "新结论", metadata={TOPIC: "诊断"})

        assert "invalidated" not in first
        assert "invalidated" not in second
        assert SUPERSEDES not in stores["s-1"].get_med_messages()[1].metadata
        assert _contents(tools.recall("s-1")) == ["旧结论", "新结论"]

    def test_default_off_ignores_expiry_metadata(self) -> None:
        """开关关闭：即使带 valid_to，召回仍保持原有时序行为。"""
        tools, _ = _tools(conflict_resolution=False)
        tools.remember("s-1", "旧用药", metadata={VALID_TO: "1"})

        assert _contents(tools.recall("s-1")) == ["旧用药"]


class TestSettings:
    def test_environment_switch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """MED_MEMORY_CONFLICT_RESOLUTION / MED_MEMORY_INCLUDE_INVALIDATED 可覆盖默认值。"""
        monkeypatch.setenv("MED_MEMORY_CONFLICT_RESOLUTION", "1")
        monkeypatch.setenv("MED_MEMORY_INCLUDE_INVALIDATED", "true")

        settings = MedMemorySettings()

        assert settings.conflict_resolution is True
        assert settings.include_invalidated is True

    def test_tools_read_flags_from_settings(self) -> None:
        tools, _ = _tools(conflict_resolution=True, include_invalidated=True)

        assert tools.conflict_resolution is True
        assert tools.include_invalidated is True


class TestExplicitInvalidation:
    def test_invalidated_at_is_excluded_from_recall(self) -> None:
        tools, _ = _tools()
        tools.remember("s-1", "已失效", metadata={INVALIDATED_AT: "1"})

        assert tools.recall("s-1") == []
