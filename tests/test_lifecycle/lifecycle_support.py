"""test_lifecycle 共享测试替身：隔离的内存存储与消息工厂。

被测模块由 pytest 注入 ``src`` 路径引入；本模块用独立文件名供同目录测试导入，
避免与集成测试目录的 ``conftest.py`` 重名导致导入错位。
"""

from __future__ import annotations

from medmemory.domain import MedMessage, MessageRole
from medmemory.stores.base import MedChatMessageHistory

NAMESPACE = {
    "session_id": "s-1",
    "tenant_id": "hosp-a",
    "dept_id": "cardio",
    "patient_id": "p-1",
}


class FakeHistory(MedChatMessageHistory):
    """隔离的内存存储替身：每条实例持有独立数据，不按 storage_key 共享。"""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._data: list[MedMessage] = []

    def _append(self, messages: list[MedMessage]) -> None:
        self._data.extend(messages)

    def _read(self, limit: int | None = None) -> list[MedMessage]:
        if limit is None:
            return list(self._data)
        return list(self._data[-limit:])

    def clear(self) -> None:
        self._data.clear()


def make_messages(n: int, **overrides) -> list[MedMessage]:
    """构造 ``n`` 条属于 :data:`NAMESPACE` 的合法医疗消息。"""
    role_cycle = [
        MessageRole.PATIENT,
        MessageRole.DOCTOR,
        MessageRole.ASSISTANT,
        MessageRole.SYSTEM,
    ]
    out: list[MedMessage] = []
    for i in range(n):
        out.append(
            MedMessage(
                session_id=NAMESPACE["session_id"],
                tenant_id=NAMESPACE["tenant_id"],
                dept_id=NAMESPACE["dept_id"],
                patient_id=NAMESPACE["patient_id"],
                role=role_cycle[i % len(role_cycle)],
                content=f"msg-{i}",
                **overrides,
            )
        )
    return out
