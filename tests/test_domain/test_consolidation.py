"""分层整合的纯函数单元测试：窗口选择、摘要拼接、反思分组与去重。"""

from __future__ import annotations

import pytest

from medmemory.domain.consolidation import (
    CONSOLIDATION,
    REFLECTION_KIND,
    SOURCES,
    SUMMARY_KIND,
    ReflectionSkip,
    build_summary_text,
    consolidated_source_ids,
    consolidation_kind,
    select_reflections,
    select_summary_window,
    source_ids,
)
from medmemory.domain.memory_type import MEMORY_TYPE
from medmemory.domain.message import MedMessage, MessageRole
from medmemory.domain.validity import ENTITIES, TOPIC

BASE = 1_700_000_000_000


def make_message(index: int, content: str = "", **overrides: object) -> MedMessage:
    """构造一条合法消息，允许字段覆盖；``created_at`` 随下标递增。"""
    kwargs: dict[str, object] = {
        "session_id": "s-001",
        "tenant_id": "hospital_a",
        "dept_id": "cardiology",
        "patient_id": "p-1024",
        "role": MessageRole.PATIENT,
        "content": content or f"消息{index}",
        "created_at": BASE + index,
    }
    kwargs.update(overrides)
    return MedMessage(**kwargs)


class TestMetadataHelpers:
    def test_kind_and_sources_round_trip(self) -> None:
        message = make_message(
            0,
            metadata={CONSOLIDATION: SUMMARY_KIND, SOURCES: "id-1, id-2"},
        )

        assert consolidation_kind(message) == SUMMARY_KIND
        assert source_ids(message) == ("id-1", "id-2")

    def test_unmarked_message_has_no_kind_or_sources(self) -> None:
        message = make_message(0)

        assert consolidation_kind(message) is None
        assert source_ids(message) == ()

    def test_consolidated_source_ids_unions_all_memories(self) -> None:
        first = make_message(0, metadata={CONSOLIDATION: SUMMARY_KIND, SOURCES: "a,b"})
        second = make_message(1, metadata={CONSOLIDATION: REFLECTION_KIND, SOURCES: "b,c"})

        assert consolidated_source_ids([first, second, make_message(2)]) == {"a", "b", "c"}


class TestSummaryWindow:
    def test_keeps_the_recent_window(self) -> None:
        messages = [make_message(index) for index in range(10)]

        plan = select_summary_window(messages, window=4, threshold=2)

        assert [message.content for message in plan.summarized] == [
            f"消息{index}" for index in range(6)
        ]
        assert [message.content for message in plan.recent] == [
            f"消息{index}" for index in range(6, 10)
        ]

    def test_threshold_not_met_returns_empty_window(self) -> None:
        messages = [make_message(index) for index in range(5)]

        plan = select_summary_window(messages, window=4, threshold=2)

        assert plan.summarized == ()
        assert len(plan.recent) == 4

    def test_window_zero_summarizes_all_low_value_messages(self) -> None:
        messages = [make_message(index) for index in range(3)]

        plan = select_summary_window(messages, window=0, threshold=1)

        assert plan.recent == ()
        assert [message.content for message in plan.summarized] == ["消息0", "消息1", "消息2"]

    def test_semantic_and_procedural_memories_are_protected(self) -> None:
        messages = [
            make_message(0, metadata={MEMORY_TYPE: "semantic"}),
            make_message(1),
            make_message(2, metadata={MEMORY_TYPE: "procedural"}),
            make_message(3),
        ]

        plan = select_summary_window(messages, window=0, threshold=1)

        assert [message.content for message in plan.summarized] == ["消息1", "消息3"]
        assert [message.content for message in plan.protected] == ["消息0", "消息2"]

    def test_consolidated_memories_do_not_consume_recent_slots(self) -> None:
        messages = [make_message(index) for index in range(3)]
        summary = make_message(
            10,
            content="[摘要] 旧摘要",
            metadata={CONSOLIDATION: SUMMARY_KIND, SOURCES: "other"},
        )

        plan = select_summary_window([*messages, summary], window=2, threshold=1)

        assert [message.message_id for message in plan.recent] == [
            messages[1].message_id,
            messages[2].message_id,
        ]
        assert [message.message_id for message in plan.summarized] == [messages[0].message_id]

    def test_existing_summaries_and_their_sources_are_excluded(self) -> None:
        messages = [make_message(index) for index in range(4)]
        summary = make_message(
            10,
            content="[摘要] 旧摘要",
            metadata={
                CONSOLIDATION: SUMMARY_KIND,
                SOURCES: f"{messages[0].message_id},{messages[1].message_id}",
            },
        )

        plan = select_summary_window([*messages, summary], window=0, threshold=1)

        summarized = [message.message_id for message in plan.summarized]
        assert summarized == [messages[2].message_id, messages[3].message_id]
        assert summary in plan.protected

    @pytest.mark.parametrize(("window", "threshold"), [(-1, 1), (0, 0)])
    def test_invalid_parameters_are_rejected(self, window: int, threshold: int) -> None:
        with pytest.raises(ValueError):
            select_summary_window([], window=window, threshold=threshold)


class TestSummaryText:
    def test_lists_role_distribution_and_truncated_content(self) -> None:
        messages = [
            make_message(0, content="长" * 200, role=MessageRole.PATIENT),
            make_message(1, content="短", role=MessageRole.DOCTOR),
        ]

        text = build_summary_text(messages, max_chars=1000, preview_chars=10)

        assert text.startswith("[摘要] 共 2 条消息（doctor=1，patient=1）")
        assert f"- [patient] {'长' * 9}…" in text
        assert "- [doctor] 短" in text

    def test_total_length_never_exceeds_the_limit(self) -> None:
        messages = [make_message(index, content="内容" * 100) for index in range(5)]

        text = build_summary_text(messages, max_chars=80, preview_chars=50)

        assert len(text) == 80
        assert text.endswith("…")

    def test_empty_messages_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            build_summary_text([])

    @pytest.mark.parametrize(("max_chars", "preview_chars"), [(0, 10), (10, 0)])
    def test_non_positive_limits_are_rejected(self, max_chars: int, preview_chars: int) -> None:
        with pytest.raises(ValueError, match="positive"):
            build_summary_text([make_message(0)], max_chars=max_chars, preview_chars=preview_chars)


class TestReflections:
    def test_groups_by_topic_and_takes_the_latest_conclusion(self) -> None:
        first = make_message(0, "血压 150/95", metadata={TOPIC: "血压"})
        second = make_message(1, "血压 120/80", metadata={TOPIC: "血压"})

        plan = select_reflections([first, second])

        assert len(plan.candidates) == 1
        candidate = plan.candidates[0]
        assert candidate.key == "topic:血压"
        assert candidate.content == "血压 120/80"
        assert candidate.sources == (first.message_id, second.message_id)
        assert candidate.valid_from == second.created_at
        assert candidate.key_metadata == {TOPIC: "血压"}

    def test_requires_minimum_evidence(self) -> None:
        plan = select_reflections([make_message(0, metadata={TOPIC: "血压"})])

        assert plan.candidates == ()
        assert plan.skipped == ()

    def test_existing_reflection_with_same_content_and_sources_is_skipped(self) -> None:
        first = make_message(0, "血压 120/80", metadata={TOPIC: "血压"})
        second = make_message(1, "血压 120/80", metadata={TOPIC: "血压"})
        reflection = make_message(
            2,
            "血压 120/80",
            metadata={
                CONSOLIDATION: REFLECTION_KIND,
                SOURCES: f"{first.message_id},{second.message_id}",
                TOPIC: "血压",
            },
        )

        plan = select_reflections([first, second, reflection])

        assert plan.candidates == ()
        assert plan.skipped == (ReflectionSkip(key="topic:血压", reason="duplicate"),)

    def test_new_evidence_supersedes_the_previous_reflection(self) -> None:
        first = make_message(0, "血压 150/95", metadata={TOPIC: "血压"})
        second = make_message(1, "血压 120/80", metadata={TOPIC: "血压"})
        reflection = make_message(
            2,
            "血压 150/95",
            metadata={
                CONSOLIDATION: REFLECTION_KIND,
                SOURCES: first.message_id,
                TOPIC: "血压",
            },
        )

        plan = select_reflections([first, second, reflection])

        assert len(plan.candidates) == 1
        assert plan.candidates[0].supersedes == (reflection.message_id,)

    def test_entity_group_uses_entity_metadata(self) -> None:
        first = make_message(0, "青霉素过敏", metadata={ENTITIES: "青霉素"})
        second = make_message(1, "确认青霉素过敏", metadata={ENTITIES: "青霉素"})

        plan = select_reflections([first, second])

        assert plan.candidates[0].key == "entity:青霉素"
        assert plan.candidates[0].key_metadata == {ENTITIES: "青霉素"}

    def test_consolidated_messages_do_not_join_groups(self) -> None:
        summary = make_message(
            0,
            "[摘要] 旧消息",
            metadata={CONSOLIDATION: SUMMARY_KIND, SOURCES: "a,b", TOPIC: "血压"},
        )
        event = make_message(1, "血压 120/80", metadata={TOPIC: "血压"})

        plan = select_reflections([summary, event])

        assert plan.candidates == ()

    def test_non_positive_min_evidence_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="min_evidence"):
            select_reflections([], min_evidence=0)
