"""medmemory。

构建在 LangChain ``BaseChatMessageHistory`` 抽象之上的医疗级分布式聊天消息历史中间件。

提供可插拔的存储适配器（内存 / 文件 / Redis / MySQL / ES）、
统一的 protobuf 序列化协议、会话生命周期管理、
基于规则的字段级隐私脱敏，以及面向医疗场景增强的
``RunnableWithMessageHistory``。
"""

from .integrations import MedMemoryContext, remember
from .observe import observe
from .runnable import (
    MedRunnableWithMessageHistory,
    SessionNamespace,
    TenantContext,
    TenantGuard,
)

__version__ = "0.1.0"

__all__ = [
    "MedMemoryContext",
    "MedRunnableWithMessageHistory",
    "SessionNamespace",
    "TenantContext",
    "TenantGuard",
    "remember",
    "observe",
    "__version__",
]
