"""记忆有效期与失效标记的纯函数单元测试。"""

from __future__ import annotations

from medmemory.domain import MedMessage, MessageRole
from medmemory.domain.validity import (
    ENTITIES,
    ENTITY_PREFIX,
    EXPIRED_AT,
    INVALIDATED_AT,
    INVALIDATED_BY,
    SUBJECT,
    SUPERSEDES,
    TOPIC,
    VALID_FROM,
    VALID_TO,
    conflict_keys,
    is_effective,
    message_entities,
    message_valid_from,
    message_valid_to,
    messages_conflict,
    parse_millis,
    select_effective,
    split_ids,
    supersede,
    superseded_ids,
    with_metadata,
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


class TestMetadataParsing:
    def test_parse_millis(self) -> None:
        assert parse_millis("123") == 123
        assert parse_millis(" 123 ") == 123
        assert parse_millis(None) is None
        assert parse_millis("") is None
        assert parse_millis("not-a-number") is None

    def test_split_ids(self) -> None:
        assert split_ids("a, b,,c") == ("a", "b", "c")
        assert split_ids("") == ()
        assert split_ids(None) == ()


class TestTimeValidity:
    def test_valid_from_defaults_to_created_at(self) -> None:
        message = make_message()
        assert message_valid_from(message) == NOW

    def test_explicit_valid_from_wins(self) -> None:
        message = make_message(metadata={VALID_FROM: str(NOW - 10)})
        assert message_valid_from(message) == NOW - 10

    def test_valid_to_and_expired_at_alias(self) -> None:
        assert message_valid_to(make_message()) is None
        assert message_valid_to(make_message(metadata={VALID_TO: "5"})) == 5
        assert message_valid_to(make_message(metadata={EXPIRED_AT: "7"})) == 7
        # 规范名优先于兼容别名
        assert message_valid_to(make_message(metadata={VALID_TO: "5", EXPIRED_AT: "7"})) == 5

    def test_is_effective_respects_time_window(self) -> None:
        valid = make_message()
        expired = make_message(metadata={VALID_TO: str(NOW)})
        future = make_message(metadata={VALID_FROM: str(NOW + 1)})

        assert is_effective(valid, now_ms=NOW) is True
        assert is_effective(expired, now_ms=NOW) is False
        assert is_effective(future, now_ms=NOW) is False

    def test_is_effective_respects_invalidation_markers(self) -> None:
        invalidated = make_message(metadata={INVALIDATED_AT: str(NOW)})
        superseded = make_message()

        assert is_effective(invalidated, now_ms=NOW) is False
        assert is_effective(superseded, now_ms=NOW, superseded={superseded.message_id}) is False
        assert is_effective(superseded, now_ms=NOW) is True


class TestConflictKeys:
    def test_entities_from_metadata_convention(self) -> None:
        message = make_message(
            metadata={ENTITIES: "高血压, 头晕", f"{ENTITY_PREFIX}disease": "糖尿病"}
        )
        assert message_entities(message) == ("高血压", "头晕", "糖尿病")

    def test_topic_and_subject_are_equivalent(self) -> None:
        by_topic = make_message(metadata={TOPIC: "用药"})
        by_subject = make_message(metadata={SUBJECT: "用药"})

        assert conflict_keys(by_topic) == conflict_keys(by_subject)
        assert messages_conflict(by_topic, by_subject) is True

    def test_shared_entity_conflicts(self) -> None:
        first = make_message(metadata={ENTITIES: "高血压"})
        second = make_message(metadata={f"{ENTITY_PREFIX}x": "高血压"})
        unrelated = make_message(metadata={ENTITIES: "糖尿病"})

        assert messages_conflict(first, second) is True
        assert messages_conflict(first, unrelated) is False

    def test_message_without_keys_never_conflicts(self) -> None:
        assert conflict_keys(make_message()) == frozenset()
        assert messages_conflict(make_message(), make_message()) is False


class TestSupersede:
    def test_superseded_ids_maps_old_to_new(self) -> None:
        new = make_message(metadata={SUPERSEDES: "old-1,old-2"})
        later = make_message(metadata={SUPERSEDES: "old-1,old-3"})

        assert superseded_ids([new, later]) == {
            "old-1": new.message_id,
            "old-2": new.message_id,
            "old-3": later.message_id,
        }

    def test_supersede_merges_and_deduplicates(self) -> None:
        message = make_message(metadata={SUPERSEDES: "old-1"})

        updated = supersede(message, ["old-1", "old-2"])

        assert updated.metadata[SUPERSEDES] == "old-1,old-2"
        assert message.metadata[SUPERSEDES] == "old-1"  # 原消息不可变

    def test_supersede_without_ids_is_noop(self) -> None:
        message = make_message()
        assert supersede(message, []) is message

    def test_with_metadata_keeps_original_untouched(self) -> None:
        message = make_message(metadata={TOPIC: "用药"})

        updated = with_metadata(message, {INVALIDATED_BY: "new-id"})

        assert updated.metadata == {TOPIC: "用药", INVALIDATED_BY: "new-id"}
        assert message.metadata == {TOPIC: "用药"}


class TestSelectEffective:
    def test_filters_expired_invalidated_and_superseded(self) -> None:
        old = make_message("旧", metadata={TOPIC: "血压"})
        new = make_message("新", metadata={TOPIC: "血压", SUPERSEDES: old.message_id})
        expired = make_message("过期", metadata={VALID_TO: str(NOW - 1)})
        invalidated = make_message("失效", metadata={INVALIDATED_AT: str(NOW)})
        valid = make_message("有效")

        selected = select_effective([old, new, expired, invalidated, valid], now_ms=NOW)

        assert selected == [new, valid]

    def test_include_invalidated_keeps_history_but_not_future(self) -> None:
        old = make_message("旧")
        new = make_message("新", metadata={SUPERSEDES: old.message_id})
        expired = make_message("过期", metadata={VALID_TO: str(NOW - 1)})
        future = make_message("未来", metadata={VALID_FROM: str(NOW + 1)})

        selected = select_effective(
            [old, new, expired, future], now_ms=NOW, include_invalidated=True
        )

        assert selected == [old, new, expired]
