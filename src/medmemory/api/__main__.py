"""HTTP API 启动入口：``python -m medmemory.api``。

用应用工厂起 uvicorn（``factory=True``，不在模块导入时创建应用实例）：

.. code-block:: bash

    python -m medmemory.api            # 默认 0.0.0.0:8000
    MED_MEMORY_HOST=127.0.0.1 python -m medmemory.api

环境变量前缀 ``MED_MEMORY_``，具体配置见 :mod:`medmemory.config`。
"""

from __future__ import annotations

import os


def main() -> None:
    """按环境变量启动 uvicorn（应用工厂模式）。"""
    import uvicorn

    host = os.getenv("MED_MEMORY_HOST", "0.0.0.0")
    port = int(os.getenv("MED_MEMORY_PORT", "8000"))
    uvicorn.run("medmemory.api.app:create_app", factory=True, host=host, port=port)


if __name__ == "__main__":
    main()
