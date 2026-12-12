"""开箱即用集成层（@remember / MedMemoryContext）行为测试。

三条不变量（与 ai-billing 的 @AiMetered 一致）：
1. 业务函数返回值不变；
2. 入参与结果分别落为用户 / 助手消息；
3. 记忆写入失败不影响业务调用（业务异常同样原样抛出）。

测试载荷统一用 ASCII：仓库源码已是 UTF-8，这里只为避免终端默认编码差异
干扰日志与断言输出。
"""

from __future__ import annotations

import pytest

from medmemory import MedMemoryContext, remember
from medmemory.domain import MessageRole
from medmemory.integrations import _MEMORY_STORES, _history
from medmemory.stores import InMemoryMedHistory

NS = dict(session_id="s-integration-001", tenant_id="hospital-a",
          dept_id="cardiology", patient_id="p-001")


@pytest.fixture(autouse=True)
def clean_memory_store():
    """每个用例前清空内存后端，保证用例之间不串台。"""
    _MEMORY_STORES.clear()
    InMemoryMedHistory.reset()
    yield
    _MEMORY_STORES.clear()
    InMemoryMedHistory.reset()


@pytest.fixture
def history():
    """读取装饰器/上下文实际写入的那个实例（memory 后端按命名空间复用）。"""
    return _history("memory", **NS)


def test_decorator_captures_args_and_result(history):
    @remember(**NS)
    def diagnose(symptom: str) -> str:
        return "check " + symptom

    assert diagnose("headache") == "check headache"

    messages = history.get_med_messages()
    assert len(messages) == 2
    assert messages[0].role is MessageRole.PATIENT
    assert messages[0].content == "headache"
    assert messages[1].role is MessageRole.ASSISTANT
    assert messages[1].content == "check headache"


def test_decorator_captures_mapping_result(history):
    @remember(**NS)
    def chat(question: str):
        return {"answer": "drink water", "tokens": 12}

    chat("cough")

    messages = history.get_med_messages()
    assert messages[0].content == "cough"
    assert messages[1].content == "drink water"


def test_decorator_preserves_business_exception(history):
    @remember(**NS)
    def boom(prompt: str):
        raise RuntimeError("model down")

    with pytest.raises(RuntimeError, match="model down"):
        boom("hi")

    # 失败前的上下文 + 系统消息都要留痕
    roles = [m.role for m in history.get_med_messages()]
    assert MessageRole.PATIENT in roles
    assert MessageRole.SYSTEM in roles


def test_decorator_never_breaks_business_on_store_failure(monkeypatch):
    """记忆写入抛异常时，业务返回照常。"""
    def broken_create(*args, **kwargs):
        raise RuntimeError("storage down")

    monkeypatch.setattr("medmemory.integrations._history", broken_create)

    @remember(**NS)
    def work(user_input: str):
        return {"answer": "ok"}

    assert work("q") == {"answer": "ok"}


def test_decorator_rejects_blank_session_id():
    with pytest.raises(ValueError, match="session_id"):
        @remember(session_id="", tenant_id="t")
        def f():
            return "x"


def test_context_manager_records_multiple_turns(history):
    with MedMemoryContext(**NS) as memory:
        memory.say_patient("insomnia")
        memory.say_assistant("sleep regularly")
        memory.say("doctor", "bring sleep log")

    messages = history.get_med_messages()
    assert len(messages) == 3
    assert [m.role for m in messages] == [
        MessageRole.PATIENT, MessageRole.ASSISTANT, MessageRole.DOCTOR,
    ]


def test_context_manager_snapshot(history):
    with MedMemoryContext(**NS) as memory:
        memory.say_patient("headache")
        snap = memory.snapshot()

    assert snap["session_id"] == NS["session_id"]
    assert snap["tenant_id"] == NS["tenant_id"]
    assert snap["message_count"] == 1
    assert snap["recent_messages"][0]["role"] == "patient"


def test_context_manager_preserves_exception(history):
    with pytest.raises(ValueError, match="business error"):
        with MedMemoryContext(**NS) as memory:
            memory.say_patient("before")
            raise ValueError("business error")

    roles = [m.role for m in history.get_med_messages()]
    assert MessageRole.PATIENT in roles
    assert MessageRole.SYSTEM in roles
