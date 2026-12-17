"""记忆条目的时间有效期与失效标记。

有效期与失效信息保存在 :attr:`~medmemory.domain.message.MedMessage.metadata`
的约定键里，因此所有存储后端无需新增列即可持久化；读取时由本模块的纯函数判定
条目是否仍然有效。

约定键：

* ``valid_from``：生效时间（UTC epoch 毫秒），缺省取消息的 ``created_at``；
* ``valid_to`` / ``expired_at``：失效时间（UTC epoch 毫秒），到达后视为已失效；
* ``invalidated_at`` / ``invalidated_by``：显式失效标记与发起失效的新记忆 ID；
* ``supersedes``：本条记忆取代的旧记忆 ID（逗号分隔），被取代的旧记忆因此失效；
* ``topic`` / ``subject`` / ``entities`` / ``entity:*``：冲突判定用的主题与实体标签。

本模块不做任何文本理解：实体与主题全部来自写入方给出的元数据。
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

from medmemory.domain.message import MedMessage, now_millis

#: 生效时间键。
VALID_FROM = "valid_from"
#: 失效时间键（规范名）。
VALID_TO = "valid_to"
#: 失效时间键（兼容别名）。
EXPIRED_AT = "expired_at"
#: 失效标记：失效发生的时刻。
INVALIDATED_AT = "invalidated_at"
#: 失效标记：发起失效的新记忆 ID。
INVALIDATED_BY = "invalidated_by"
#: 本条记忆取代的旧记忆 ID，逗号分隔。
SUPERSEDES = "supersedes"
#: 冲突主题键。
TOPIC = "topic"
#: 冲突主题键（兼容别名）。
SUBJECT = "subject"
#: 实体标签键（逗号分隔）。
ENTITIES = "entities"
#: 单个实体标签的键前缀。
ENTITY_PREFIX = "entity:"

#: 主题类键：语义相同，统一归并成 ``topic:<值>`` 参与冲突判定。
_TOPIC_KEYS = (TOPIC, SUBJECT)


def parse_millis(value: str | None) -> int | None:
    """把元数据里的时间戳解析为 epoch 毫秒。

    Args:
        value: 元数据原始值。

    Returns:
        合法整数时返回该值；缺失、空白或非整数时返回 ``None``（按未设置处理）。
    """
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def split_ids(value: str | None) -> tuple[str, ...]:
    """拆分逗号分隔的 ID 列表，去掉空白项并保持原顺序。"""
    if not value:
        return ()
    return tuple(part.strip() for part in value.split(",") if part.strip())


def message_valid_from(message: MedMessage) -> int:
    """返回条目生效时间；未显式设置时回落到 ``created_at``。"""
    parsed = parse_millis(message.metadata.get(VALID_FROM))
    return message.created_at if parsed is None else parsed


def message_valid_to(message: MedMessage) -> int | None:
    """返回条目失效时间；``valid_to`` 优先于兼容别名 ``expired_at``。"""
    for key in (VALID_TO, EXPIRED_AT):
        parsed = parse_millis(message.metadata.get(key))
        if parsed is not None:
            return parsed
    return None


def message_entities(message: MedMessage) -> tuple[str, ...]:
    """从消息元数据收集实体标签。

    约定：键 ``entities`` 的值按逗号分隔，键 ``entity:*`` 的值各自是一个实体。
    本库不做实体抽取，实体由写入方按该约定提供。
    """
    entities: list[str] = []
    for key, value in message.metadata.items():
        if key == ENTITIES:
            entities.extend(part.strip() for part in value.split(","))
        elif key.startswith(ENTITY_PREFIX):
            entities.append(value.strip())
    return tuple(entity for entity in entities if entity)


def conflict_keys(message: MedMessage) -> frozenset[str]:
    """返回参与冲突判定的键集合（主题 + 实体）。

    主题键 ``topic`` 与 ``subject`` 语义相同，统一归并为 ``topic:<值>``；
    实体归并为 ``entity:<值>``。两条记忆只要有一个键相同即视为冲突。
    """
    keys = {f"entity:{entity}" for entity in message_entities(message)}
    for key in _TOPIC_KEYS:
        value = message.metadata.get(key, "").strip()
        if value:
            keys.add(f"topic:{value}")
    return frozenset(keys)


def messages_conflict(first: MedMessage, second: MedMessage) -> bool:
    """判断两条记忆是否讨论同一实体或同一主题。"""
    return bool(conflict_keys(first) & conflict_keys(second))


def superseded_ids(messages: Sequence[MedMessage]) -> dict[str, str]:
    """汇总取代关系：旧记忆 ID -> 取代它的新记忆 ID。

    同一条旧记忆被多次声明时保留最先出现的取代者。
    """
    result: dict[str, str] = {}
    for message in messages:
        for old_id in split_ids(message.metadata.get(SUPERSEDES)):
            result.setdefault(old_id, message.message_id)
    return result


def is_effective(
    message: MedMessage,
    *,
    now_ms: int,
    superseded: Collection[str] = frozenset(),
) -> bool:
    """判断条目在 ``now_ms`` 时刻是否有效。

    有效需同时满足：已到生效时间、未被取代、无显式失效标记、未过失效时间。
    """
    if message_valid_from(message) > now_ms:
        return False
    if message.message_id in superseded:
        return False
    if message.metadata.get(INVALIDATED_AT):
        return False
    valid_to = message_valid_to(message)
    return valid_to is None or now_ms < valid_to


def select_effective(
    messages: Sequence[MedMessage],
    *,
    now_ms: int | None = None,
    include_invalidated: bool = False,
) -> list[MedMessage]:
    """过滤出当前有效的记忆，保持输入顺序。

    Args:
        messages: 待过滤的消息（时序升序）。
        now_ms: 判定时刻，缺省取系统时间。
        include_invalidated: 为真时保留已失效 / 已过期的条目，但仍排除尚未生效的条目。

    Returns:
        过滤后的消息列表。
    """
    now = now_millis() if now_ms is None else now_ms
    superseded = set(superseded_ids(messages))
    selected: list[MedMessage] = []
    for message in messages:
        if message_valid_from(message) > now:
            continue
        if include_invalidated or is_effective(message, now_ms=now, superseded=superseded):
            selected.append(message)
    return selected


def with_metadata(message: MedMessage, updates: Mapping[str, str]) -> MedMessage:
    """返回合并了元数据更新的新消息（原消息不可变）。"""
    return message.model_copy(update={"metadata": {**message.metadata, **updates}})


def supersede(message: MedMessage, old_ids: Collection[str]) -> MedMessage:
    """在消息元数据里登记它取代的旧记忆 ID（与已有取值去重合并）。"""
    merged = list(dict.fromkeys((*split_ids(message.metadata.get(SUPERSEDES)), *old_ids)))
    if not merged:
        return message
    return with_metadata(message, {SUPERSEDES: ",".join(merged)})
