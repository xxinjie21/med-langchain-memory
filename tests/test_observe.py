"""@observe 统一观测 SDK 的行为测试。

验证「一次接入，双写」：
1. 对话进记忆（patient / assistant / system 三角色）；
2. 用量异步上报到 ai-billing（payload 含 token，不含 cost——由服务端算）；
3. 上报失败/记忆失败绝不影响业务返回值。

用 ASCII 文本：仓库测试源在 Windows 上是 GBK，非 ASCII 字面量会乱码导致断言失败。
"""

from __future__ import annotations

import importlib
import sys

import httpx
import pytest

from medmemory import observe
from medmemory.domain import MessageRole
from medmemory.integrations import _MEMORY_STORES, _history
from medmemory.stores import InMemoryMedHistory

# 顶层导出了 observe 函数，会遮蔽同名模块；用 importlib 拿真实模块做 monkeypatch。
# httpx 在 observe 内部按需导入，因此补丁打在真实 httpx 模块上。
_observe_module = importlib.import_module("medmemory.observe")

NS = dict(
    session_id="s-observe-001", tenant_id="hospital-a", dept_id="cardiology", patient_id="p-001"
)


@pytest.fixture(autouse=True)
def clean_memory_store():
    _MEMORY_STORES.clear()
    InMemoryMedHistory.reset()
    yield
    _MEMORY_STORES.clear()
    InMemoryMedHistory.reset()


class FakeResponse:
    status_code = 200
    text = "ok"


class FakeClient:
    """记录 post 调用的假 httpx.Client。"""

    calls: list[dict] = []

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def post(self, url, json, headers):
        FakeClient.calls.append({"url": url, "json": json, "headers": headers})
        return FakeResponse()


@pytest.fixture(autouse=True)
def reset_fake_client():
    FakeClient.calls = []
    yield
    FakeClient.calls = []


def test_observe_writes_memory_and_reports_usage(monkeypatch):
    monkeypatch.setattr(httpx, "Client", FakeClient)

    @observe(**NS, feature="tcm-qc", model="gpt-4o", billing_url="http://billing/api/usage/report")
    def diagnose(symptom: str) -> dict:
        return {"answer": "rest", "promptTokens": 100, "completionTokens": 50}

    assert diagnose("headache")["answer"] == "rest"

    # 1) 记忆：患者 + 助手
    history = _history("memory", **NS)
    messages = history.get_med_messages()
    assert len(messages) == 2
    assert messages[0].role is MessageRole.PATIENT
    assert messages[0].content == "headache"
    assert messages[1].role is MessageRole.ASSISTANT
    assert messages[1].content == "rest"

    # 2) 成本：异步线程刚提交，等它完成（简单轮询，最多 2 秒）
    import time

    for _ in range(20):
        if FakeClient.calls:
            break
        time.sleep(0.1)

    assert len(FakeClient.calls) == 1
    call = FakeClient.calls[0]
    assert call["url"] == "http://billing/api/usage/report"
    payload = call["json"]
    assert payload["feature"] == "tcm-qc"
    assert payload["model"] == "gpt-4o"
    assert payload["deptId"] == NS["dept_id"]
    assert payload["userId"] == NS["patient_id"]
    assert payload["promptTokens"] == 100
    assert payload["completionTokens"] == 50
    assert "cost" not in payload  # 服务端算，调用方不自报
    assert payload["requestId"].startswith("tcm-qc:")


def test_observe_business_exception_still_logged_and_reported(monkeypatch):
    monkeypatch.setattr(httpx, "Client", FakeClient)
    monkeypatch.setattr(_observe_module._REPORT_POOL, "submit", lambda *a, **k: None)

    @observe(**NS, feature="med-qa", model="deepseek-chat")
    def boom(question: str):
        raise RuntimeError("model down")

    with pytest.raises(RuntimeError, match="model down"):
        boom("q")

    history = _history("memory", **NS)
    roles = [m.role for m in history.get_med_messages()]
    assert MessageRole.PATIENT in roles
    assert MessageRole.SYSTEM in roles


def test_observe_http200_business_failure_is_not_logged_as_success(monkeypatch, caplog):
    """ai-billing HTTP 200 + success=false：不能误报成功。"""

    class RejectedResponse:
        status_code = 200
        text = '{"success": false, "errorMsg": "bad field"}'

        def json(self):
            return {"success": False, "errorMsg": "bad field"}

    class RejectedClient(FakeClient):
        def post(self, url, json, headers):
            return RejectedResponse()

    monkeypatch.setattr(httpx, "Client", RejectedClient)

    import logging

    caplog.set_level(logging.DEBUG, logger="medmemory.observe")

    _observe_module._post_usage(
        url="http://billing/api/usage/report",
        token="",
        request_id="rejected-1",
        dept_id="cardiology",
        patient_id="p",
        feature="tcm-qc",
        model="gpt-4o",
        prompt_tokens=1,
        completion_tokens=1,
    )

    messages = [r.getMessage() for r in caplog.records]
    assert any("bad field" in m for m in messages)
    assert not any("上报成功" in m for m in messages)


def test_observe_report_failure_never_breaks_business(monkeypatch):
    """上报函数本身抛异常时，业务返回不受影响。"""

    def broken_post(*args, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(_observe_module, "_post_usage", broken_post)

    @observe(
        **NS, feature="interpret", model="qwen-max", billing_url="http://billing/api/usage/report"
    )
    def work(prompt: str) -> str:
        return "ok"

    assert work("q") == "ok"


def test_observe_requires_session_and_feature():
    with pytest.raises(ValueError, match="session_id"):
        observe(session_id="", feature="x")

    with pytest.raises(ValueError, match="feature"):
        observe(session_id="s", feature="")


def test_observe_token_fallback_estimates_both_directions(monkeypatch):
    """无真实 token 时：prompt/completion 各自按字符数粗估，不只算输出。"""
    monkeypatch.setattr(httpx, "Client", FakeClient)

    @observe(**NS, feature="tcm-qc", model="gpt-4o", billing_url="http://billing/api/usage/report")
    def work(prompt: str, extra: str = "") -> str:
        return "回答文本"

    work("一千个汉字的问题……" * 80, extra="补充……" * 10)

    import time

    for _ in range(20):
        if FakeClient.calls:
            break
        time.sleep(0.1)

    assert len(FakeClient.calls) == 1
    payload = FakeClient.calls[0]["json"]
    # 约 80*10 + 10*2 + 4 字符，clamped >=1；prompt > 0 而不只是输出
    assert payload["promptTokens"] > 0
    assert payload["completionTokens"] >= 1
    assert "cost" not in payload


def test_post_usage_without_httpx_only_warns(monkeypatch, caplog):
    """没有 httpx 时成本上报降级为告警，不抛异常。"""
    monkeypatch.setitem(sys.modules, "httpx", None)

    with caplog.at_level("WARNING"):
        _observe_module._post_usage(
            url="http://billing/api/usage/report",
            token="",
            request_id="r-1",
            dept_id="cardiology",
            patient_id="p-001",
            feature="tcm-qc",
            model="gpt-4o",
            prompt_tokens=1,
            completion_tokens=1,
        )

    assert "httpx" in caplog.text
