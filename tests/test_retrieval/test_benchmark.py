"""离线对比脚本的可复现性测试：真实子进程入口 + 混合召回不低于基线。"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts" / "hybrid_recall_benchmark.py"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")},
        check=False,
    )


def test_benchmark_renders_baseline_and_hybrid_rows() -> None:
    """正向：脚本输出逐查询对比表与平均行。"""
    result = _run()

    assert result.returncode == 0, result.stderr
    assert "基线 recall@3" in result.stdout
    assert "混合 recall@3" in result.stdout
    assert "**平均**" in result.stdout
    assert "头晕" in result.stdout


def test_benchmark_check_passes_when_hybrid_beats_recency() -> None:
    """门禁：混合召回的 MRR 必须高于仅新近度基线。"""
    result = _run("--check")

    assert result.returncode == 0, result.stdout + result.stderr


def test_benchmark_rejects_non_positive_k() -> None:
    """边界：--k 非正时返回用法错误码 2。"""
    result = _run("--k", "0")

    assert result.returncode == 2
    assert "--k" in result.stderr
