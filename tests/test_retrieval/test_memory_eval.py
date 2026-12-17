"""记忆评测脚本的单元测试：数据集校验、取代关系、指标聚合与门禁判定。"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts" / "memory_eval.py"
DATASET = PROJECT_ROOT / "scripts" / "data" / "medical_memory_eval.jsonl"


def _load_script() -> ModuleType:
    """按文件路径加载评测脚本（它不是安装包的一部分）。"""
    spec = importlib.util.spec_from_file_location("memory_eval", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


memory_eval = _load_script()


def _scenario_payload() -> dict[str, object]:
    """最小合法场景，供各校验用例按需破坏。"""
    return {
        "scenario_id": "s-test",
        "description": "测试场景",
        "memories": [
            {
                "id": "m01",
                "content": "患者血压 150/95",
                "entities": ["血压"],
                "memory_type": "episodic",
                "topic": "血压",
                "created_at": 1,
            },
            {
                "id": "m02",
                "content": "复查血压 120/80",
                "entities": ["血压"],
                "memory_type": "episodic",
                "topic": "血压",
                "created_at": 2,
            },
        ],
        "questions": [
            {"id": "q01", "query": "血压多少", "entities": ["血压"], "relevant": ["m02"]},
        ],
    }


class TestDataset:
    def test_committed_dataset_has_expected_shape(self) -> None:
        """数据集在 10~20 个场景之间，且所有标注都引用已声明记忆。"""
        scenarios = memory_eval.load_dataset(DATASET)

        assert 10 <= len(scenarios) <= 20
        assert sum(len(item.memories) for item in scenarios) == 96
        assert sum(len(item.questions) for item in scenarios) == 25
        for scenario in scenarios:
            memory_ids = {memory.memory_id for memory in scenario.memories}
            for question in scenario.questions:
                assert set(question.relevant) <= memory_ids

    def test_parse_scenario_rejects_unknown_relevant(self) -> None:
        """标注引用了不存在的记忆时整行拒绝。"""
        payload = _scenario_payload()
        payload["questions"] = [{"id": "q01", "query": "血压", "relevant": ["m99"]}]

        with pytest.raises(ValueError, match="unknown memories"):
            memory_eval.parse_scenario(payload)

    def test_parse_scenario_rejects_duplicate_memory_id(self) -> None:
        """同一场景内记忆 ID 必须唯一。"""
        payload = _scenario_payload()
        memories = list(payload["memories"])  # type: ignore[call-overload]
        memories[1] = {**memories[1], "id": "m01", "created_at": 3}
        payload["memories"] = memories

        with pytest.raises(ValueError, match="duplicate memory id"):
            memory_eval.parse_scenario(payload)

    def test_parse_scenario_rejects_duplicate_created_at(self) -> None:
        """created_at 重复会让新近度排序不确定，直接拒绝。"""
        payload = _scenario_payload()
        memories = list(payload["memories"])  # type: ignore[call-overload]
        memories[1] = {**memories[1], "created_at": 1}
        payload["memories"] = memories

        with pytest.raises(ValueError, match="created_at"):
            memory_eval.parse_scenario(payload)

    def test_load_dataset_reports_bad_json_line(self, tmp_path: Path) -> None:
        """坏行带行号报错，不静默跳过。"""
        path = tmp_path / "bad.jsonl"
        valid = json.dumps(_scenario_payload(), ensure_ascii=False)
        path.write_text(f"{valid}\nnot-json\n", encoding="utf-8")

        with pytest.raises(ValueError, match="bad.jsonl:2"):
            memory_eval.load_dataset(path)


class TestSupersession:
    def test_conflicting_later_memory_supersedes_earlier_one(self) -> None:
        """共享主题的两条记忆：后写者登记 supersedes，读者只看到后者。"""
        scenario = memory_eval.parse_scenario(_scenario_payload())
        session = memory_eval.build_session(scenario)

        raw = session.history.get_med_messages()
        effective = session.history.get_effective_med_messages()

        assert len(raw) == 2
        assert [message.content for message in effective] == ["复查血压 120/80"]
        assert raw[1].metadata["supersedes"] == raw[0].message_id

    def test_unrelated_memories_stay_effective(self) -> None:
        """没有共享主题或实体时不产生取代关系。"""
        payload = _scenario_payload()
        memories = list(payload["memories"])  # type: ignore[call-overload]
        memories[1] = {**memories[1], "entities": ["心率"], "topic": "心率"}
        payload["memories"] = memories
        session = memory_eval.build_session(memory_eval.parse_scenario(payload))

        assert len(session.history.get_effective_med_messages()) == 2


class TestMetrics:
    def test_evidence_coverage_reuses_recall_budget(self) -> None:
        """证据覆盖率 = 前 k 个结果命中标注证据的比例。"""
        ranked = ["m01", "m02", "m03"]

        assert memory_eval.evidence_coverage(ranked, ["m02", "m04"], k=3) == 0.5
        assert memory_eval.evidence_coverage(ranked, ["m02", "m04"], k=1) == 0.0
        assert memory_eval.evidence_coverage(ranked, [], k=3) == 0.0

    def test_summarize_averages_each_metric(self) -> None:
        """聚合逐项取平均；空列表返回全 0。"""
        rows = [
            memory_eval.QuestionRow(
                scenario_id="s1",
                question_id="q1",
                relevant=("m1",),
                ranking=("m1",),
                metrics=memory_eval.RankingMetrics(
                    recall_at_k=1.0, reciprocal_rank=1.0, ndcg_at_k=1.0
                ),
                evidence_coverage=1.0,
            ),
            memory_eval.QuestionRow(
                scenario_id="s1",
                question_id="q2",
                relevant=("m2",),
                ranking=("m1", "m2"),
                metrics=memory_eval.RankingMetrics(
                    recall_at_k=1.0, reciprocal_rank=0.5, ndcg_at_k=0.5
                ),
                evidence_coverage=0.5,
            ),
        ]

        summary = memory_eval.summarize(rows)

        assert summary == {
            "recall": 1.0,
            "mrr": 0.75,
            "ndcg": 0.75,
            "evidence_coverage": 0.75,
        }
        assert memory_eval.summarize([]) == {
            "recall": 0.0,
            "mrr": 0.0,
            "ndcg": 0.0,
            "evidence_coverage": 0.0,
        }


class TestGates:
    def _passing_summary(self) -> dict[str, dict[str, float]]:
        return {
            "temporal": {"recall": 0.3, "mrr": 0.3, "ndcg": 0.2, "evidence_coverage": 0.8},
            "hybrid": {"recall": 0.95, "mrr": 0.93, "ndcg": 0.92, "evidence_coverage": 0.96},
            "hybrid+type": {
                "recall": 1.0,
                "mrr": 0.98,
                "ndcg": 0.98,
                "evidence_coverage": 1.0,
            },
            "hybrid+conflict": {
                "recall": 0.94,
                "mrr": 0.93,
                "ndcg": 0.92,
                "evidence_coverage": 0.96,
            },
        }

    def test_passes_when_all_thresholds_and_baseline_comparison_hold(self) -> None:
        assert memory_eval.evaluate_gates(self._passing_summary()) == []

    def test_reports_threshold_violation_with_mode_and_metric(self) -> None:
        """低于阈值时报告模式、指标、实测值与阈值。"""
        summary = self._passing_summary()
        summary["hybrid"] = {**summary["hybrid"], "mrr": 0.5}

        violations = memory_eval.evaluate_gates(summary)

        assert any("hybrid.mrr=0.500" in item for item in violations)

    def test_requires_hybrid_to_strictly_beat_temporal(self) -> None:
        """混合召回与基线打平也算门禁失败。"""
        summary = self._passing_summary()
        summary["hybrid"] = {**summary["hybrid"], "mrr": summary["temporal"]["mrr"]}

        violations = memory_eval.evaluate_gates(summary)

        assert any("not better than temporal" in item for item in violations)

    def test_reports_missing_mode(self) -> None:
        summary = self._passing_summary()
        del summary["hybrid+type"]

        violations = memory_eval.evaluate_gates(summary)

        assert "missing mode: hybrid+type" in violations


class TestCli:
    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            check=False,
        )

    def test_check_passes_and_writes_json_report(self, tmp_path: Path) -> None:
        """端到端：--check 通过，JSON 报告含四种模式与门禁结论。"""
        output = tmp_path / "report.json"

        result = self._run("--check", "--json", str(output))

        assert result.returncode == 0, result.stdout + result.stderr
        report = json.loads(output.read_text(encoding="utf-8"))
        assert set(report["modes"]) == {
            "temporal",
            "hybrid",
            "hybrid+type",
            "hybrid+conflict",
        }
        assert report["gate"]["passed"] is True
        assert report["dataset"]["scenarios"] == 12

    def test_rejects_non_positive_k(self) -> None:
        """边界：--k 非正时返回用法错误码 2。"""
        result = self._run("--k", "0")

        assert result.returncode == 2
        assert "--k" in result.stderr
