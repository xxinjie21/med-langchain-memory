"""从 SQLAlchemy schema 定义生成 MySQL 基线 DDL。

生成的 SQL 是 DBA 建库的唯一真源；手工改动会在下次生成时被覆盖。

用法：
    python scripts/gen_mysql_ddl.py [--dialect mysql]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
MIGRATIONS_DIR = ROOT / "migrations"

HEADER = """-- 由 scripts/gen_mysql_ddl.py 生成，请勿手工修改。
-- 基线版本：{revision}
-- 数据库方言：{dialect}
"""


def main() -> int:
    """渲染基线 DDL 并写入 ``migrations/``。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dialect", default="mysql", help="target SQL dialect (mysql/sqlite)")
    args = parser.parse_args()

    sys.path.insert(0, str(SRC_DIR))
    try:
        from medmemory.stores.mysql_schema import BASELINE_REVISION, render_ddl
    except ImportError as exc:
        print(f"error: SQLAlchemy is required: {exc}", file=sys.stderr)
        return 1

    ddl = render_ddl(args.dialect)
    MIGRATIONS_DIR.mkdir(parents=True, exist_ok=True)
    target = MIGRATIONS_DIR / f"{BASELINE_REVISION}.sql"
    header = HEADER.format(revision=BASELINE_REVISION, dialect=args.dialect)
    target.write_text(f"{header}\n{ddl}", encoding="utf-8")

    print(f"generated: {target.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
