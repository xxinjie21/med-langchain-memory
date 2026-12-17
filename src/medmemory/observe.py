"""统一观测 SDK：一次接入，同时喂饱「记忆层」与「成本层」。

这是 medmemory 与 ai-billing 的**互相消费**入口。业务侧不再需要写两套代码：
既 @remember 记对话、又手写 HTTP 上报用量——加一个 ``@observe`` 装饰器即可。

设计要点（与 ai-billing 的 @AiMetered 同一条铁律）：
* 观测是旁路：记忆写入或成本上报失败，只记 WARN，**绝不影响业务返回值**；
* 成本上报异步：用 daemon 线程池，不阻塞业务线程；
* token 从返回值自动抽，抽不到按字符粗估，调用方零改动。

用法::

    from medmemory import observe

    @observe(
        session_id="s-001", tenant_id="hospital-a", dept_id="cardiology",
        patient_id="p-001", feature="tcm-qc", model="gpt-4o",
        billing_url="http://localhost:8080/api/usage/report",
    )
    def diagnose(symptom: str, billing_token: str = "") -> str:
        return llm.chat(symptom)     # 一行都不用改
"""

from __future__ import annotations

import functools
import logging
import os
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

from medmemory.domain.message import MedMessage, MessageRole
from medmemory.integrations import ASSISTANT_KEYS, USER_KEYS, _history, _text_of
from medmemory.stores import MedChatMessageHistory

logger = logging.getLogger("medmemory.observe")

F = TypeVar("F", bound=Callable[..., Any])

#: 成本上报线程池：观测是旁路，用 daemon 线程且不做无界堆积
_REPORT_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="medmemory-observe")

#: 每 1.5 个字符粗估 1 token（与 ai-billing 的 @AiMetered 同口径，保证两边对账一致）
_CHARS_PER_TOKEN = 1.5


def _channel(value: Any, keys: tuple[str, ...]) -> str | None:
    return _text_of(value, keys)


def _append(history: MedChatMessageHistory, role: MessageRole, content: str | None) -> None:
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


def _int_of(value: Any, keys: tuple[str, ...]) -> int | None:
    """从 Map/对象里取整数字段（token 数是数字，_text_of 只认字符串）。"""
    if value is None or isinstance(value, (str, int, float)):
        return None
    for key in keys:
        candidate = value.get(key) if isinstance(value, Mapping) else getattr(value, key, None)
        if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
            return int(candidate)
        if isinstance(candidate, str) and candidate.strip().isdigit():
            return int(candidate.strip())
    return None


def _tokens(result: Any, args: tuple[Any, ...]) -> tuple[int, int]:
    """从返回值/入参抽 token 数，抽不到按字符数粗估。

    与 tcm-ehr 的 ``AiBillingReporter`` 口径一致：输入和输出各按字符数独立粗估，
    不把全部字符算作输出 token，避免成本被高估。
    """
    prompt_keys = ("promptTokens", "prompt_tokens", "inputTokens", "input_tokens")
    completion_keys = ("completionTokens", "completion_tokens", "outputTokens", "output_tokens")
    for source in (result, *args):
        prompt = _int_of(source, prompt_keys)
        completion = _int_of(source, completion_keys)
        if prompt is not None or completion is not None:
            return prompt or 0, completion or 0
    # 粗估：入参和返回值各自按字符数 / 1.5，输出侧至少 1 token
    prompt = max(1, int(sum(len(str(a)) for a in args) / _CHARS_PER_TOKEN))
    completion = max(1, int(len(str(result)) / _CHARS_PER_TOKEN)) if result is not None else 1
    return prompt, completion


def _post_usage(
    *,
    url: str,
    token: str,
    request_id: str,
    dept_id: str,
    patient_id: str,
    feature: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> None:
    """异步上报用量到 ai-billing；失败只记日志。"""
    payload = {
        "requestId": request_id,
        # ai-billing 的 deptId 用科室；这里把患者 ID 放进 userId，科室 ID 放进 deptId
        "deptId": dept_id,
        "userId": patient_id,
        "feature": feature,
        "model": model,
        "promptTokens": prompt_tokens,
        "completionTokens": completion_tokens,
        # cost 不传：由 ai-billing 按模型单价服务端计算，避免调用方自报不可信
    }
    headers = {"Content-Type": "application/json"}
    if token:
        headers["token"] = token
    try:
        # httpx 只服务于成本上报这一旁路能力：核心包不强制安装，
        # 缺失时降级为告警，记忆写入与业务返回值都不受影响。
        import httpx
    except ImportError:
        logger.warning("ai-billing 上报需要 httpx（pip install httpx），已跳过本次上报")
        return
    try:
        with httpx.Client(timeout=3.0) as client:
            response = client.post(url, json=payload, headers=headers)
            if response.status_code >= 400:
                logger.warning(
                    "ai-billing 上报返回 HTTP %s: %s", response.status_code, response.text[:200]
                )
                return

            # ai-billing 常用 HTTP 200 + success=false + errorMsg 返回业务拒绝；
            # 不能只看 HTTP status 就打「成功」。
            try:
                body = response.json()
            except ValueError:
                body = None
            if isinstance(body, Mapping) and body.get("success") is False:
                reason = body.get("errorMsg") or body.get("msg") or response.text[:200]
                logger.warning("ai-billing 上报被拒绝 requestId=%s: %s", request_id, reason)
            else:
                logger.debug("ai-billing 上报成功 requestId=%s", request_id)
    except Exception as exc:  # noqa: BLE001 - 旁路失败不影响业务
        logger.warning("ai-billing 上报失败（不影响业务）: %s", exc)


def observe(
    *,
    session_id: str,
    feature: str,
    tenant_id: str = "default",
    dept_id: str = "default",
    patient_id: str = "default",
    model: str = "unknown",
    backend: str = "memory",
    billing_url: str | None = None,
    billing_token: str = "",
    **store_kwargs: Any,
) -> Callable[[F], F]:
    """装饰器：一次接入，同时完成「对话入记忆 + 用量入 ai-billing」。

    参数:
        session_id / tenant_id / dept_id / patient_id: 记忆命名空间，同时用于成本归属。
        feature: 功能标识（tcm-qc / med-qa / interpret ...），写入 ai-billing。
        model: 模型名，ai-billing 据此查单价。
        backend: 记忆存储后端（memory / file / redis / mysql / es）。
        billing_url: ai-billing 上报地址；默认读环境变量 ``AI_BILLING_REPORT_URL``。
        billing_token: 登录 token；默认读环境变量 ``AI_BILLING_TOKEN``。
            也可作为被装饰函数的关键字参数 ``billing_token`` 传入（动态 token 场景）。
        **store_kwargs: 原样透传给 StoreFactory（如 ttl_seconds）。

    异常:
        ValueError: session_id / feature 为空时。
    """
    if not session_id or not session_id.strip():
        raise ValueError("session_id must not be blank")
    if not feature or not feature.strip():
        raise ValueError("feature must not be blank")

    url = billing_url or os.getenv("AI_BILLING_REPORT_URL", "")
    env_token = billing_token or os.getenv("AI_BILLING_TOKEN", "")

    def decorate(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            result: Any = None
            error: BaseException | None = None
            try:
                result = func(*args, **kwargs)
                return result
            except BaseException as exc:  # noqa: BLE001
                error = exc
                raise
            finally:
                try:
                    # 1) 记忆：入参→患者，返回值→助手，异常→系统（与 @remember 一致）
                    history = _history(
                        backend, session_id, tenant_id, dept_id, patient_id, **store_kwargs
                    )
                    user_text = _channel(kwargs, USER_KEYS)
                    if user_text is None and args:
                        user_text = _channel(args[0], USER_KEYS)
                    _append(history, MessageRole.PATIENT, user_text)
                    _append(history, MessageRole.ASSISTANT, _channel(result, ASSISTANT_KEYS))
                    if error is not None:
                        _append(
                            history,
                            MessageRole.SYSTEM,
                            f"call failed: {type(error).__name__}: {error}",
                        )

                    # 2) 成本：异步上报（token 由业务返回值自动抽，或按字符粗估）
                    if url:
                        prompt, completion = _tokens(result, args)
                        # ai-billing ai_usage.request_id 为 varchar(64) + 唯一索引；
                        # 不带 session_id（太长），feature 截断再加短 uuid，保证唯一且不超长。
                        request_id = f"{feature[:20]}:{uuid.uuid4().hex[:12]}"
                        # 动态 token 优先（函数调用方可临时传），其次环境变量
                        token = kwargs.get("billing_token") or env_token
                        _REPORT_POOL.submit(
                            _post_usage,
                            url=url,
                            token=token,
                            request_id=request_id,
                            dept_id=dept_id,
                            patient_id=patient_id,
                            feature=feature,
                            model=model,
                            prompt_tokens=prompt,
                            completion_tokens=completion,
                        )
                except Exception as exc:  # noqa: BLE001 - 双保险，观测永不破坏业务
                    logger.warning("observe failed, business result unaffected: %s", exc)

        return wrapper  # type: ignore[return-value]

    return decorate
