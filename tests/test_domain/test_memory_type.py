"""记忆类型的纯函数单元测试：解析、默认值、过滤与非法取值。"""

from __future__ import annotations

import pytest

from medmemory.domain import MedMessage, MessageRole
from medmemory.domain.memory_type import (
    DEFAULT_MEMORY_TYPE,
    MEMORY_TYPE,
    MemoryType,
    coerce_memory_type,
    message_memory_type,
    normalize_memory_types,
    parse_memory_type,
    select_by_memory_type,
)

NOW = 1_700_000_000_000


def make_message(content: str = "记忆内容", **overrides: object) -> MedMessage:
    """构造一条合法消息，允许字段覆盖。"""
    kwargs: dict[str, object] = {
        "session_id": "s-001",
        "tenant_id": "hospital_a",
        "dept_id": "cardiology",
        "patient_id": "p-1024",
        "role": MessageRole.PATIENT,
        "content": content,
        "created_at": NOW,
    }
    kwargs.update(overrides)
    return MedMessage(**kwargs)


class TestEnum:
    def test_four_memory_types(self) -> None:
        assert [memory_type.value for memory_type in MemoryType] == [
            "working",
            "semantic",
            "episodic",
            "procedural",
        ]

    def test_default_is_episodic(self) -> None:
        """对话消息是按时间发生的情景记忆，默认值沿用该语义。"""
        assert DEFAULT_MEMORY_TYPE is MemoryType.EPISODIC


class TestParsing:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("semantic", MemoryType.SEMANTIC),
            ("  SEMANTIC  ", MemoryType.SEMANTIC),
            ("Working", MemoryType.WORKING),
            (MemoryType.PROCEDURAL, MemoryType.PROCEDURAL),
        ],
    )
    def test_parse_accepts_known_values(self, raw: str | MemoryType, expected: MemoryType) -> None:
        assert coerce_memory_type(raw) is expected

    @pytest.mark.parametrize("raw", [None, "", "   ", "dream", "episode"])
    def test_parse_returns_none_for_missing_or_unknown(self, raw: str | None) -> None:
        assert parse_memory_type(raw) is None

    @pytest.mark.parametrize("raw", ["", "dream"])
    def test_coerce_rejects_unknown(self, raw: str) -> None:
        with pytest.raises(ValueError, match="memory type"):
            coerce_memory_type(raw)

    def test_coerce_none_stays_none(self) -> None:
        assert coerce_memory_type(None) is None


class TestMessageType:
    def test_missing_key_falls_back_to_default(self) -> None:
        assert message_memory_type(make_message()) is DEFAULT_MEMORY_TYPE

    def test_explicit_type_is_read(self) -> None:
        message = make_message(metadata={MEMORY_TYPE: "procedural"})

        assert message_memory_type(message) is MemoryType.PROCEDURAL

    def test_unrecognised_stored_value_falls_back_to_default(self) -> None:
        message = make_message(metadata={MEMORY_TYPE: "dream"})

        assert message_memory_type(message) is DEFAULT_MEMORY_TYPE


class TestNormalize:
    def test_none_and_empty_mean_no_filter(self) -> None:
        assert normalize_memory_types(None) is None
        assert normalize_memory_types([]) is None
        assert normalize_memory_types(["", "  "]) is None

    def test_single_value_is_wrapped(self) -> None:
        assert normalize_memory_types("semantic") == frozenset({MemoryType.SEMANTIC})
        assert normalize_memory_types(MemoryType.WORKING) == frozenset({MemoryType.WORKING})

    def test_multiple_values_are_deduplicated(self) -> None:
        result = normalize_memory_types(["semantic", "EPISODIC", MemoryType.SEMANTIC])

        assert result == frozenset({MemoryType.SEMANTIC, MemoryType.EPISODIC})

    def test_blank_items_are_skipped(self) -> None:
        assert normalize_memory_types(["", "semantic", None]) == frozenset({MemoryType.SEMANTIC})

    def test_unknown_value_rejects_the_whole_group(self) -> None:
        with pytest.raises(ValueError, match="memory type"):
            normalize_memory_types(["semantic", "dream"])


class TestSelect:
    def test_filters_and_keeps_input_order(self) -> None:
        first = make_message("语义", metadata={MEMORY_TYPE: "semantic"})
        second = make_message("默认")
        third = make_message("程序", metadata={MEMORY_TYPE: "procedural"})

        selected = select_by_memory_type(
            [first, second, third], {MemoryType.SEMANTIC, MemoryType.EPISODIC}
        )

        assert selected == [first, second]

    def test_unmarked_message_matches_default_type(self) -> None:
        message = make_message()

        assert select_by_memory_type([message], {MemoryType.EPISODIC}) == [message]
        assert select_by_memory_type([message], {MemoryType.SEMANTIC}) == []

    def test_empty_type_set_selects_nothing(self) -> None:
        assert select_by_memory_type([make_message()], set()) == []
