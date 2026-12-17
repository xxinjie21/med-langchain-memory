"""记忆类型：工作 / 语义 / 情景 / 程序性。

类型保存在 :attr:`~medmemory.domain.message.MedMessage.metadata` 的约定键
``memory_type`` 里，所有存储后端无需新增列即可持久化。没有写入该键的条目
（包括功能上线前的历史数据）按默认类型 ``EPISODIC`` 处理：会话消息本身就是
按时间发生的情景记忆，因此默认值不改变既有召回结果。

本模块不做任何文本理解：类型由写入方给出，未标记时只做默认归类。
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from enum import StrEnum

from medmemory.domain.message import MedMessage

#: 记忆类型的元数据键。
MEMORY_TYPE = "memory_type"


class MemoryType(StrEnum):
    """记忆类型枚举（与 ``memory_type`` 元数据的取值一致）。"""

    WORKING = "working"
    SEMANTIC = "semantic"
    EPISODIC = "episodic"
    PROCEDURAL = "procedural"


#: 默认记忆类型：对话消息是按时间发生的情景记忆。
DEFAULT_MEMORY_TYPE = MemoryType.EPISODIC


def parse_memory_type(value: str | None) -> MemoryType | None:
    """解析单个类型名（去空白、不区分大小写）。

    Args:
        value: 元数据或调用方给出的原始取值。

    Returns:
        合法时返回枚举；缺失、空白或非法时返回 ``None``。
    """
    if value is None:
        return None
    text = value.strip().lower()
    if not text:
        return None
    try:
        return MemoryType(text)
    except ValueError:
        return None


def coerce_memory_type(value: str | MemoryType | None) -> MemoryType | None:
    """把调用方给出的类型规整为枚举。

    Args:
        value: 单个类型名或枚举；``None`` 表示未给出。

    Returns:
        规整后的枚举，未给出时为 ``None``。

    Raises:
        ValueError: 取值不是已定义的类型时。
    """
    if value is None:
        return None
    if isinstance(value, MemoryType):
        return value
    parsed = parse_memory_type(value)
    if parsed is None:
        raise ValueError(f"unknown memory type: {value!r}")
    return parsed


def normalize_memory_types(
    values: Iterable[str | MemoryType | None] | str | MemoryType | None,
) -> frozenset[MemoryType] | None:
    """把召回过滤参数规整为类型集合。

    接受单个类型或类型序列（可混用字符串与枚举，大小写不敏感）；
    空白项被忽略，重复项去重。``None`` 或没有有效项时返回 ``None``，
    表示不做类型过滤、召回行为保持不变。

    Args:
        values: 过滤参数。

    Returns:
        去重后的类型集合；无有效项时为 ``None``。

    Raises:
        ValueError: 任一取值不是已定义的类型（整组拒绝，避免静默少筛）。
    """
    if values is None:
        return None
    raw: Iterable[str | MemoryType | None] = [values] if isinstance(values, str) else values
    resolved: set[MemoryType] = set()
    for value in raw:
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        memory_type = coerce_memory_type(value)
        if memory_type is not None:
            resolved.add(memory_type)
    return frozenset(resolved) or None


def message_memory_type(message: MedMessage) -> MemoryType:
    """返回条目的记忆类型。

    未写入 ``memory_type`` 或取值无法识别时回落到默认类型，
    因此旧数据与显式标记为默认类型的数据行为一致。
    """
    return parse_memory_type(message.metadata.get(MEMORY_TYPE)) or DEFAULT_MEMORY_TYPE


def select_by_memory_type(
    messages: Sequence[MedMessage],
    memory_types: Collection[MemoryType],
) -> list[MedMessage]:
    """按类型集合过滤消息，保持输入顺序。

    Args:
        messages: 待过滤的消息。
        memory_types: 允许的类型集合；未标记类型的消息按默认类型参与匹配。

    Returns:
        类型命中的消息列表；集合为空时返回空列表。
    """
    wanted = set(memory_types)
    return [message for message in messages if message_memory_type(message) in wanted]
