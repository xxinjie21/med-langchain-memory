"""medmemory 的零侵入集成入口。

设计目标：**业务函数加一行装饰器，对话自动进记忆**。
调用方不需要 import stores、构造 MedMessage、手写 add_med_messages——这些样板代码
全在本模块里。记忆写入失败不影响业务返回（与 ai-billing 的 @AiMetered 同一条原则：
旁路能力不能让主流程失败）。

提供两种接入形态：
* :func:`remember` —— 装饰器，业务函数入口/出口自动落一条用户消息与一条助手消息；
* :class:`MedMemoryContext` —— 上下文管理器，适合一段代码块里多次对话要归到同一会话。
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Mapping
from typing import Any, Literal, TypeVar, overload

from medmemory.domain.message import MedMessage, MessageRole
from medmemory.stores import MedChatMessageHistory, StoreFactory

logger = logging.getLogger("medmemory.integrations")

F = TypeVar("F", bound=Callable[..., Any])

#: 从返回值/入参里提取文本时，这些键名会被当作「用户输入」
USER_KEYS = ("user_input", "question", "symptom", "query", "prompt", "message")
#: 从返回值/入参里提取文本时，这些键名会被当作「助手输出」
ASSISTANT_KEYS = ("answer", "response", "result", "reply", "output", "content")


def _text_of(value: Any, keys: tuple[str, ...]) -> str | None:
    """从任意值里抽一段文本：字符串直接用，映射按约定键名取，对象取同名属性。"""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        for key in keys:
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate
        return None
    for key in keys:
        candidate = getattr(value, key, None)
        if isinstance(candidate, str) and candidate.strip():
            return candidate
    return None


#: memory 后端的数据在实例里，必须按命名空间复用同一实例，
#: 否则「装饰器写入」与「函数外读取」拿到的是两个空会话（真实使用也会踩到）。
#: redis/mysql/es 后端数据外置，每次 create 无副作用，无需缓存。
_MEMORY_STORES: dict[tuple[str, str, str, str], MedChatMessageHistory] = {}


def _history(
    backend: str,
    session_id: str,
    tenant_id: str,
    dept_id: str,
    patient_id: str,
    **store_kwargs: Any,
) -> MedChatMessageHistory:
    """构造会话历史；存储参数原样透传给 StoreFactory（ttl / 分表键等都支持）。"""
    if backend == "memory":
        key = (session_id, tenant_id, dept_id, patient_id)
        if key not in _MEMORY_STORES:
            _MEMORY_STORES[key] = StoreFactory.create(
                backend,
                session_id=session_id,
                tenant_id=tenant_id,
                dept_id=dept_id,
                patient_id=patient_id,
                **store_kwargs,
            )
        return _MEMORY_STORES[key]
    return StoreFactory.create(
        backend,
        session_id=session_id,
        tenant_id=tenant_id,
        dept_id=dept_id,
        patient_id=patient_id,
        **store_kwargs,
    )


def _append(history: MedChatMessageHistory, role: MessageRole, content: str | None) -> None:
    """写一条消息；空内容直接跳过（不写空消息污染会话）。"""
    if not content or not content.strip():
        return
    history.add_med_messages(
        [
            MedMessage(
                session_id=history.session_id,
                tenant_id=history.tenant_id,
                dept_id=history.dept_id,
                patient_id=history.patient_id,
                role=role,
                content=content,
            )
        ]
    )


@overload
def remember(func: F) -> F: ...


@overload
def remember(
    *,
    session_id: str,
    tenant_id: str = "default",
    dept_id: str = "default",
    patient_id: str = "default",
    backend: str = "memory",
    capture_args: bool = True,
    capture_result: bool = True,
    **store_kwargs: Any,
) -> Callable[[F], F]: ...


def remember(
    func: F | None = None,
    *,
    session_id: str = "",
    tenant_id: str = "default",
    dept_id: str = "default",
    patient_id: str = "default",
    backend: str = "memory",
    capture_args: bool = True,
    capture_result: bool = True,
    **store_kwargs: Any,
) -> F | Callable[[F], F]:
    """装饰器：业务函数运行时，把入参与返回值自动写入 medmemory。

    用法（加一行装饰器即可）：:

        from medmemory import remember

        @remember(session_id="s-001", tenant_id="hospital-a",
                  dept_id="cardiology", patient_id="p-001")
        def diagnose(symptom: str) -> str:
            return llm.chat(symptom)     # 入参记为用户消息，返回值记为助手消息

    参数:
        func: 被装饰函数（无参调用 ``@remember`` 时由装饰器协议传入）。
        session_id: 会话 ID；**必填**，空值在首次调用时抛 ValueError。
        tenant_id / dept_id / patient_id: 命名空间坐标，用于越权隔离。
        backend: 存储后端名（``memory`` / ``file`` / ``redis`` / ``mysql`` / ``es``）。
        capture_args: 是否把函数入参里的文本记为 ``patient`` 消息。
        capture_result: 是否把返回值里的文本记为 ``assistant`` 消息。
        **store_kwargs: 原样透传给 StoreFactory（如 ``ttl_seconds=3600``）。

    返回:
        装饰后的函数；行为与原函数完全一致（记住异常也会原样抛出）。

    异常:
        ValueError: 显式传了空的 ``session_id`` 时。
    """

    def decorate(inner: F) -> F:
        if not session_id:
            raise ValueError("session_id must not be blank when using @remember")

        @functools.wraps(inner)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            result = None
            error: BaseException | None = None
            try:
                result = inner(*args, **kwargs)
                return result
            except BaseException as exc:  # noqa: BLE001 - 记忆层要看到异常但不吞它
                error = exc
                raise
            finally:
                # 旁路写入：任何失败只记日志，绝不影响业务返回值/异常
                try:
                    history = _history(
                        backend, session_id, tenant_id, dept_id, patient_id, **store_kwargs
                    )
                    if capture_args:
                        user_text = _text_of(kwargs, USER_KEYS)
                        if user_text is None and args:
                            user_text = _text_of(args[0], USER_KEYS)
                        _append(history, MessageRole.PATIENT, user_text)
                    if capture_result:
                        assistant_text = _text_of(result, ASSISTANT_KEYS)
                        _append(history, MessageRole.ASSISTANT, assistant_text)
                    if error is not None:
                        # 异常也记一条系统消息，方便事后复盘「模型/服务失败前的上下文」
                        _append(
                            history,
                            MessageRole.SYSTEM,
                            f"业务调用失败: {type(error).__name__}: {error}",
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("remember failed, business result unaffected: %s", exc)

        return wrapper  # type: ignore[return-value]

    if func is not None:
        return decorate(func)
    return decorate


class MedMemoryContext:
    """上下文管理器：把一段代码里的多次对话归到同一会话。

    适合多轮 Agent / 一段诊疗流程里多次调用模型的场景——不用每次调用都传一遍
    命名空间参数，退出 with 块时可选生成结构化快照。

    用法::

        with MedMemoryContext(session_id="s-001", tenant_id="hospital-a") as memory:
            memory.say("patient", "最近头痛")
            memory.say("assistant", "建议测量血压")
            snapshot = memory.snapshot()
    """

    def __init__(
        self,
        *,
        session_id: str,
        tenant_id: str = "default",
        dept_id: str = "default",
        patient_id: str = "default",
        backend: str = "memory",
        **store_kwargs: Any,
    ) -> None:
        if not session_id or not session_id.strip():
            raise ValueError("session_id must not be blank")
        self._history = _history(
            backend, session_id, tenant_id, dept_id, patient_id, **store_kwargs
        )

    def __enter__(self) -> MedMemoryContext:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Literal[False]:
        # 不吞异常：记忆层失败只记日志，业务异常照常抛出
        if exc_type is not None:
            try:
                self.say("system", f"上下文执行失败: {exc_type.__name__}: {exc}")
            except Exception as log_exc:  # noqa: BLE001
                logger.warning("记录失败上下文时出错: %s", log_exc)
        return False

    def say(self, role: str, content: str) -> None:
        """手动记一条消息（role: patient / doctor / assistant / system）。"""
        try:
            message_role = MessageRole(role)
        except ValueError as exc:
            raise ValueError(f"unknown role: {role!r}") from exc
        _append(self._history, message_role, content)

    def say_patient(self, content: str) -> None:
        """记一条患者消息（语义化快捷方法）。"""
        self.say("patient", content)

    def say_assistant(self, content: str) -> None:
        """记一条助手消息（语义化快捷方法）。"""
        self.say("assistant", content)

    def messages(self, limit: int = 10) -> list[MedMessage]:
        """读取最近消息，便于在上下文里做上下文拼装。"""
        return list(self._history.get_med_messages(limit))

    def snapshot(self, limit: int = 5) -> dict[str, Any]:
        """生成结构化快照（命名空间 + 消息数 + 最近 N 条摘要）。"""
        messages = list(self._history.get_med_messages())
        return {
            "session_id": self._history.session_id,
            "tenant_id": self._history.tenant_id,
            "dept_id": self._history.dept_id,
            "patient_id": self._history.patient_id,
            "message_count": len(messages),
            "recent_messages": [
                {"role": m.role.value, "content": m.content[:80]} for m in messages[-limit:]
            ],
        }
