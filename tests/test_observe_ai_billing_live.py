"""Live e2e: medmemory @observe -> real ai-billing -> MySQL aggregation.

Skipped unless MED_MEMORY_IT=1 + AI_BILLING_REPORT_URL are set.
Requires a running ai-billing server and its MySQL schema.

Env:
  AI_BILLING_TOKEN       - ai-billing login token
  AI_BILLING_DB_URL      - SQLAlchemy URL, default mysql+pymysql://root:123456@localhost:3306/ai_billing

The test uses a unique feature name and cleans up the ai_usage row it creates
plus the matching ai_usage_daily row; it does not verify pricing math itself,
only that medmemory reports correctly and ai-billing records + aggregates.
"""

from __future__ import annotations

import importlib
import os
import time
import uuid
from decimal import Decimal

import pytest

os.environ.setdefault("AI_BILLING_DB_URL", "")

_observe_module = importlib.import_module("medmemory.observe")

LIVE = os.getenv("MED_MEMORY_IT") == "1" and bool(os.getenv("AI_BILLING_REPORT_URL"))
SKIP_REASON = "set MED_MEMORY_IT=1 + AI_BILLING_REPORT_URL + real ai-billing server"

pytestmark = [pytest.mark.integration, pytest.mark.skipif(not LIVE, reason=SKIP_REASON)]

DB_URL = os.getenv("AI_BILLING_DB_URL") or "mysql+pymysql://root:123456@localhost:3306/ai_billing"


def test_observe_real_ai_billing_e2e() -> None:
    from medmemory import observe
    from medmemory.domain import MessageRole
    from medmemory.integrations import _MEMORY_STORES, _history
    from medmemory.stores import InMemoryMedHistory

    sqlalchemy = pytest.importorskip("sqlalchemy")

    suffix = uuid.uuid4().hex
    session_id = f"s-observe-live-{suffix}"
    tenant_id = "hospital-e2e"
    dept_id = "cardiology"
    patient_id = "p-observe-live"
    feature = f"observe-e2e-{suffix[:12]}"
    model = "gpt-4o"

    @observe(
        session_id=session_id,
        tenant_id=tenant_id,
        dept_id=dept_id,
        patient_id=patient_id,
        feature=feature,
        model=model,
        backend="memory",
        billing_url=os.environ["AI_BILLING_REPORT_URL"],
        billing_token=os.getenv("AI_BILLING_TOKEN", ""),
    )
    def diagnose(symptom: str) -> dict:
        return {
            "answer": "observation recorded",
            "promptTokens": 1000,
            "completionTokens": 500,
        }

    result = diagnose("头晕头痛")  # patient symptom; memory content not asserted strictly
    assert result["answer"] == "observation recorded"

    # 1) memory dual-write
    memory = _history("memory", session_id, tenant_id, dept_id, patient_id)
    roles = [m.role for m in memory.get_med_messages()]
    assert MessageRole.PATIENT in roles
    assert MessageRole.ASSISTANT in roles

    engine = sqlalchemy.create_engine(DB_URL)
    query = sqlalchemy.text(
        """
        SELECT request_id, dept_id, user_id, feature, model,
               prompt_tokens, completion_tokens, cost
        FROM ai_usage
        WHERE feature = :feature
        ORDER BY id DESC
        LIMIT 1
        """
    )

    usage_row = None
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with engine.connect() as conn:
            usage_row = conn.execute(query, {"feature": feature}).mappings().first()
        if usage_row:
            break
        time.sleep(0.1)

    try:
        assert usage_row is not None, f"ai_usage row not found for feature {feature}"
        assert usage_row["request_id"].startswith(feature[:20] + ":")
        assert len(usage_row["request_id"]) <= 64
        assert usage_row["dept_id"] == dept_id
        assert usage_row["user_id"] == patient_id
        assert usage_row["feature"] == feature
        assert usage_row["model"] == model
        assert usage_row["prompt_tokens"] == 1000
        assert usage_row["completion_tokens"] == 500
        assert Decimal(str(usage_row["cost"])) >= 0

        daily_query = sqlalchemy.text(
            """
            SELECT calls, tokens, cost
            FROM ai_usage_daily
            WHERE dept_id = :dept_id AND feature = :feature
            ORDER BY id DESC
            LIMIT 1
            """
        )
        with engine.connect() as conn:
            daily = conn.execute(daily_query, {"dept_id": dept_id, "feature": feature}).mappings().first()

        assert daily is not None
        assert daily["calls"] == 1
        assert daily["tokens"] == 1500
        assert Decimal(str(daily["cost"])) == Decimal(str(usage_row["cost"]))
    finally:
        with engine.begin() as conn:
            conn.execute(
                sqlalchemy.text("DELETE FROM ai_usage WHERE feature = :feature"),
                {"feature": feature},
            )
            conn.execute(
                sqlalchemy.text("DELETE FROM ai_usage_daily WHERE dept_id = :dept_id AND feature = :feature"),
                {"dept_id": dept_id, "feature": feature},
            )
        engine.dispose()
        _MEMORY_STORES.clear()
        InMemoryMedHistory.reset()
