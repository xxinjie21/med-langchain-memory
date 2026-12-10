"""包骨架的冒烟测试。"""

import re
import tomllib
from pathlib import Path

import med_langchain_memory

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_version_is_semver() -> None:
    """包对外暴露语义化版本字符串。"""
    assert re.fullmatch(r"\d+\.\d+\.\d+", med_langchain_memory.__version__)


def test_version_matches_pyproject() -> None:
    """``__version__`` 与 pyproject.toml 保持同步（边界：漂移检查）。"""
    pyproject = PROJECT_ROOT / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert data["project"]["version"] == med_langchain_memory.__version__


def test_py_typed_marker_exists() -> None:
    """包内随附 PEP 561 标记文件。"""
    pkg_dir = Path(med_langchain_memory.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file()
