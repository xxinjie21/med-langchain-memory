# medmemory

[![CI](https://github.com/xxinjie21/medmemory/actions/workflows/ci.yml/badge.svg)](https://github.com/xxinjie21/medmemory/actions/workflows/ci.yml)
[![Integration nightly](https://img.shields.io/github/actions/workflow/status/xxinjie21/medmemory/integration.yml?branch=main&label=integration%20nightly)](https://github.com/xxinjie21/medmemory/actions/workflows/integration.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Mypy](https://img.shields.io/badge/types-mypy%20strict-blue.svg)](https://mypy-lang.org/)

> Spring AI 医疗问答的记忆服务 · Medical-grade distributed memory middleware for the Spring AI medical Q&A backend（Python 3.11+ / LangChain）

它是 [`springai-med-qa`](https://github.com/xxinjie21/springai-med-qa)（Spring AI 医疗问答后端）的**记忆服务**：面向医院医患问诊会话，只负责对话历史的「存、管、取」，不内置任何 NLP / 中文分词 / 实体抽取逻辑。两仓库存储字段、键规范、序列化协议严格对齐，数据可互通；Java 侧可经 MCP 或 REST 调用，也可直接共享同一套存储。

## 亮点 / Highlights

- **AI 问诊会话的记忆中间件**：只负责对话历史的存、管、取，零 NLP 依赖；字段级正则脱敏、多租户科室隔离、到期自动归档。与 [springai-med-qa](https://github.com/xxinjie21/springai-med-qa) 存储字段、键规范、Protobuf 序列化协议对齐，Java 侧经 MCP stdio 或 REST 接入。
- **多通道混合召回 + RRF 融合**：向量 / BM25 关键词 / 实体 / 新近度四通道排序，通道失败自动跳过；配套记忆类型多选过滤、时间有效期冲突消解、摘要 / 反思分层整合。
- **六种存储后端热插拔**：内存 / 文件 / Redis 单机 / Redis 集群 / MySQL 16 张分表 / ES 归档，装饰器注册、可选依赖缺失自动降级；Protobuf 二进制跨语言互通；REST API 与 MCP 双入口，hatchling 打包可安装发布。
- **离线记忆评测**：12 场景 / 96 条记忆 / 25 题合成集（虚构患者，无真实患者信息）；混合召回 recall@3 0.940 / MRR 0.927 / nDCG@3 0.917，混合 + 类型过滤 1.000 / 0.980 / 0.985，混合 + 冲突消解 0.940 / 0.933 / 0.923（详见下文「记忆评测」章节）。
- **工程质量门禁**：全量 pytest 2624 passed / 134 skipped（fakeredis / SQLite 内存替身，无需真实中间件）；ruff check 与 ruff format 全过；mypy strict（83 源文件）无类型问题。

📖 **文档**：[对外存储规范](./docs/storage-spec.md) ｜ [架构与设计决策](./docs/architecture.md) ｜ [迭代路线图](./ROADMAP.md)

---

## 核心定位

| 维度 | 说明 |
|---|---|
| 角色 | AI 问诊系统的「记忆系统」——LLM 无状态，本库负责把对话规范地存好、管好、按需取回 |
| 职责边界 | 数据「肉身」始终躺在 Redis / MySQL / ES 等真实数据库里，本库只做调度与规则层（中间件） |
| 合规 | 字段级正则脱敏、多租户科室隔离、到期自动归档，满足医疗数据留存要求 |
| 约束 | 全程零 NLP 依赖，隐私处理仅字段级正则规则 |

---

## 特性矩阵

| 能力 | 说明 |
|---|---|
| 多存储适配 | 六种已注册后端（内存 / 文件 / Redis 单机 / Redis 集群 / MySQL 16 张分表 / ES 归档），装饰器注册、热插拔 |
| 统一序列化协议 | Protobuf 二进制 + 冻结字段号，跨语言（Java / Go / Python）互通 |
| 会话生命周期 | TTL 自动归档、软删除与合规保留期、快照备份/恢复、跨存储迁移（断点续传） |
| 上下文工程 | 时序窗口裁剪 → LLM 摘要压缩 → Token 预算裁剪，三级可组合流水线 |
| 混合召回 | 向量 / BM25 关键词 / 实体 / 新近度多通道排序，RRF 融合；默认关闭，通道失败自动跳过 |
| 冲突消解 | 记忆带 `valid_from` / `valid_to` 与失效标记；同主题/同实体冲突时保留历史、默认只召回有效条目；默认关闭 |
| 记忆类型 | 工作 / 语义 / 情景 / 程序性四类标签随消息落库；召回可按类型多选过滤（先过滤再截断 / 融合），未标记的条目按情景记忆处理 |
| 分层整合 | 摘要层把窗口外的旧消息折叠成带来源 ID 的摘要记忆，反思层按主题 / 实体提炼语义记忆；显式工具触发、支持 dry-run，默认关闭 |
| 并发与可用性 | Redis 分布式会话锁（看门狗续期 + 本地降级）、主备降级 + 熔断器 |
| 隐私合规 | 字段级正则脱敏（手机号 / 身份证 / 病历号 / 床号），策略可按租户组合 |
| API 层 | FastAPI 会话/消息/管理端点、API Key 鉴权 + 科室 scope 校验、统一异常与请求日志 |
| 工程质量 | 全量 pytest（fakeredis / SQLite 内存库替身，无需真实中间件）+ GitHub Actions CI |

---

## 技术栈

| 层次 | 技术 | 用途 |
|---|---|---|
| 框架基础 | LangChain（`langchain-core` 1.x，`>=1.0,<2`） | 实现 `BaseChatMessageHistory`，增强 `RunnableWithMessageHistory` |
| 数据建模 | Pydantic v2 + pydantic-settings | 消息 / 会话强类型实体、配置管理 |
| 序列化 | Protobuf | 统一二进制编码，跨语言与 Java 项目互通 |
| 存储引擎 | redis-py（Cluster） / SQLAlchemy + MySQL / elasticsearch-py | 热会话、持久化分表、冷归档 |
| Token 计算 | tiktoken | 上下文按 Token 预算裁剪 |
| API 层 | FastAPI | 轻量会话管理接口（增删查、迁移、归档触发） |
| 测试 | pytest + fakeredis + sqlite 内存库 | 全量单测，不依赖真实中间件 |
| CI | GitHub Actions | 多版本矩阵测试 + 覆盖率门禁 + lint/type-check + tag 发布流水线（版本守卫 + 构建 + Release） |

---

## 存储后端

后端通过 `@StoreFactory.register("<name>")` 装饰器自注册，`StoreFactory.available()` 返回当前
进程实际可用的后端（可选依赖缺失时该后端不注册，其余后端不受影响）。

| 后端名 | 实现 | 说明 | 依赖 |
|---|---|---|---|
| `memory` | `InMemoryMedHistory` | 进程内内存存储，测试与本地开发的行为基准 | 无 |
| `file` | `FileMedHistory` | 本地文件，支持 JSONL 追加与 protobuf 二进制两种模式 + 跨进程文件锁 | 无 |
| `redis` | `RedisMedHistory` | Redis 单机热会话存储，pipeline 批量写 + 原生 TTL 滑动续期 | `[redis]` |
| `redis-cluster` | `RedisClusterMedHistory` | Redis 集群，`{session_id}` hash tag 保证同会话同 slot | `[redis]` |
| `mysql` | `MySQLMedHistory` | MySQL 16 张同构分表，`crc32(session_id) % 16` 一致性 hash 路由 + `med_session` 会话行 upsert | `[mysql]` |
| `elasticsearch` | `EsArchiveMedHistory` | 冷归档，按月滚动索引 + bulk 批量写入 | `[es]` |

```python
from medmemory.stores import StoreFactory

StoreFactory.available()  # 例：['elasticsearch', 'file', 'memory', 'mysql', 'redis', 'redis-cluster']
```

> **MySQL 分表**：写入按 `crc32(session_id) % 16` 路由到唯一分表，同一次
> `add_med_messages` 的批量消息单次 `executemany` 落库；存储层为每条消息分配会话内
> 单调递增的 `ordinal`，读取按 `(created_at, ordinal)` 排序，保证同毫秒消息的写入顺序
> 与其余后端一致。表结构与列定义见 [存储规范 §7.2](./docs/storage-spec.md)。

---

## 架构一览

```
api/        FastAPI 接入层（health · sessions · messages · admin，可选依赖）
  ▲
runnable/   LCEL 上下文工程：租户隔离 · 时序裁剪 · Token 预算 · 摘要压缩 · 会话锁 · 降级熔断
  ▲
privacy/    字段级正则脱敏（零 NLP）
lifecycle/  TTL 归档 · 合规保留 · 快照 · 跨存储迁移
  ▲
stores/     存储适配层：内存 / 文件 / Redis 单机 / Redis 集群 / MySQL 分表 / ES 归档
  ▲
serde/      Serializer 抽象 + ProtobufSerializer
  ▲
domain/     MedMessage · SessionMeta · AuditEvent
```

依赖方向自上而下单向。`api/` 为可选依赖层，未安装 FastAPI 时整包仍可用。
详细分层说明与设计决策见 [docs/architecture.md](./docs/architecture.md)。

---

## 模块结构

```
src/medmemory/
├── domain/        # 领域模型：MedMessage、SessionMeta，以及有效期 / 记忆类型等记忆语义
├── serde/         # 序列化层：Protobuf 编解码（med_session_pb2）、统一序列化接口
├── stores/        # 存储适配器：内存 / 文件 / Redis / MySQL / ES，统一接口 + 工厂注册
├── lifecycle/     # 会话生命周期：TTL 归档、快照备份、跨存储迁移、合规保留
├── privacy/       # 字段级正则脱敏（手机号 / 身份证 / 病历号 / 床号）
├── retrieval/     # 混合召回：向量/BM25/实体/新近度通道 + RRF 融合 + 评测指标
├── runnable/      # 医疗增强 Runnable：租户隔离、Token 裁剪、LLM 摘要、并发锁、降级熔断
├── api/           # FastAPI 会话管理接口
├── testing/       # 集成测试支撑：探针/开关、CI 前置守卫、分片计划、集群演练、JUnit 趋势、分片聚合与总账基线对比、夜间看板渲染（纯标准库）
├── config.py      # 全局配置（pydantic-settings）
└── exceptions.py  # 统一异常体系
```

---

## 安装

核心包仅依赖 `langchain-core`（1.x）/ `pydantic` / `protobuf`（内存与文件后端开箱可用），
其余后端与能力按需安装 extras：

```bash
pip install medmemory                  # 核心（memory / file 后端）
pip install "medmemory[redis]"         # + Redis 单机 / 集群
pip install "medmemory[mysql]"         # + MySQL 分表（含 pymysql 驱动）
pip install "medmemory[es]"            # + Elasticsearch 归档
pip install "medmemory[api]"           # + FastAPI 接口层
pip install "medmemory[mcp]"           # + MCP stdio 服务
pip install "medmemory[token]"         # + tiktoken Token 计数
pip install "medmemory[dev]"           # 开发/测试全套（含测试替身与 lint 工具）
```

> 也可组合安装：`pip install "medmemory[redis,api,token]"`。

### 从源码构建与安装

打包由 hatchling 承载，产物落在 `dist/`：

```bash
python -m build                                           # sdist + wheel
pip install dist/medmemory-0.1.0-py3-none-any.whl          # 核心
pip install "dist/medmemory-0.1.0-py3-none-any.whl[api,mcp]"   # 带 REST / MCP
```

验证安装时用干净虚拟环境，并离开源码目录，避免 `src/` 抢先命中：

```bash
python -m venv /tmp/medmemory-check
/tmp/medmemory-check/bin/pip install "dist/medmemory-0.1.0-py3-none-any.whl[api,mcp]"
cd /tmp && /tmp/medmemory-check/bin/python -c "import medmemory; print(medmemory.__version__)"
```

`medmemory-api` 会真实监听端口，只检查入口是否就位时用
`python -c "from medmemory.api.__main__ import main"`；`medmemory-mcp` 是 stdio 服务，
stdin 关闭即退出，可安全冒烟。

> `@observe` 的成本上报需要 `httpx`；未安装时只记告警，记忆写入与业务返回值不受影响。

### Docker 镜像

仓库根目录的 `Dockerfile` 把 `dist/*.whl` 装进 `python:3.12-slim`（含 `api,mcp` extras），
默认**不启动常驻服务**，只做导入自检。镜像暴露 REST 端口 `8000`；MCP 走 stdio，不占端口：

```bash
python -m build
docker build -t medmemory:0.1.0 .
docker run --rm medmemory:0.1.0                                     # 自检：打印版本
docker run --rm -p 8000:8000 medmemory:0.1.0 python -m medmemory.api  # REST
docker run --rm -i medmemory:0.1.0 medmemory-mcp                    # MCP（stdio）
```

---

## 快速开始

### 最简接入：一行装饰器

```python
from medmemory import remember


@remember(session_id="s-001", tenant_id="hospital-a", dept_id="cardiology", patient_id="p-001")
def diagnose(symptom: str) -> str:
    return llm.chat(symptom)  # 入参自动记为患者消息，返回值记为助手消息
```

`@remember` 从函数入参/返回值里按约定键名（`question` / `symptom` / `answer` / `response` 等）
自动抽取文本落库；读不到则返回原样字符。记忆写入失败只记日志，绝不影响业务返回。

多轮对话用上下文管理器把多次发言归到同一会话：

```python
from medmemory import MedMemoryContext

with MedMemoryContext(session_id="s-001", tenant_id="hospital-a") as memory:
    memory.say_patient("最近头痛")
    memory.say_assistant("建议测血压")
    snapshot = memory.snapshot()
```

存储后端换成 Redis/MySQL/ES 只需加 `backend="redis"` 等参数（其余代码不变）。

### 王炸：一次接入，记忆 + 成本双写（`@observe`）

前面两种只解决记忆。加上 `@observe`，**同一个装饰器同时把对话写进 medmemory、把 token/成本上报 ai-billing**——
业务侧从"写两套代码"降到"加一行注解"：

```python
from medmemory import observe


@observe(
    session_id="s-001",
    tenant_id="hospital-a",
    dept_id="cardiology",
    patient_id="p-001",
    feature="tcm-qc",
    model="gpt-4o",
    # 地址也支持环境变量 AI_BILLING_REPORT_URL / AI_BILLING_TOKEN
    billing_url="http://localhost:8080/api/usage/report",
)
def diagnose(symptom: str) -> str:
    return llm.chat(symptom)
```

一次调用自动完成：

1. 入参 `symptom` → medmemory 的 `patient` 消息
2. 返回答案 → medmemory 的 `assistant` 消息
3. 异常 → medmemory 的 `system` 消息（复盘用）
4. 从返回值读 `promptTokens`/`completionTokens`（读不到按字符粗估）→ 异步 POST 到 ai-billing 的 `/api/usage/report`，
   **cost 不传**，由 ai-billing 按模型单价服务端计算

铁律：观测失败只记 WARN，绝不影响业务返回值——和 ai-billing 的 `@AiMetered` 一致。
异步上报走独立 daemon 线程池，不阻塞业务线程。

This is 「项目互相消费」的第一次落地：medmemory 的产物（对话）与 ai-billing 的产物（成本）由同一个接入点产生，不再需要业务侧 glue code。

### 手动接入（完全控制）

```python
from medmemory.stores import StoreFactory

history = StoreFactory.create(
    "memory",
    session_id="s-20261005-001",
    tenant_id="hospital-a",
    dept_id="cardiology",
    patient_id="p-0001",
)

history.add_med_messages([...])  # 写入医疗消息（校验命名空间归属）
for msg in history.get_med_messages():  # 按时序读取
    print(msg.role.value, msg.content)
```

### 启动 HTTP API / MCP 服务

```bash
pip install "medmemory[api,mcp]"

python -m medmemory.api                 # 等价于 medmemory-api；默认 0.0.0.0:8000
MED_MEMORY_HOST=127.0.0.1 MED_MEMORY_PORT=8765 python -m medmemory.api

medmemory-mcp                           # MCP stdio 服务（remember/recall/forget/consolidate + session://memory 资源）
```

HTTP 端点（命名空间走查询参数 `tenant_id` / `dept_id`）：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/sessions` | 创建会话（`session_id` 可省略，服务端生成） |
| GET | `/sessions` | 分页列出会话 |
| POST | `/sessions/{id}/messages` | 批量追加消息（1..100 条） |
| GET | `/sessions/{id}/messages` | 游标分页查询，`mask=true` 字段级脱敏 |
| GET | `/health` | 健康检查 |

启动后打开 `http://127.0.0.1:8000/docs` 查看 Swagger。

LCEL 上下文工程（时序裁剪 → 摘要压缩 → Token 预算）：

```python
from medmemory.runnable import (
    ContextWindowPolicy,
    MedRunnableWithMessageHistory,
    SummaryPolicy,
    TokenBudgetPolicy,
)

runnable = MedRunnableWithMessageHistory(
    store_factory=StoreFactory,
    window_policy=ContextWindowPolicy(max_messages=40),
    summary_policy=SummaryPolicy(trigger_messages=30),
    token_budget=TokenBudgetPolicy(max_tokens=4000),
)
```

启动 API 服务：

```bash
uvicorn medmemory.api.app:create_app --factory
```

### 接入 springai-med-qa

`springai-med-qa`（Spring AI 医疗问答后端）把本服务当作记忆层，有两种接入方式：

| 方式 | 适用场景 | 入口 |
|---|---|---|
| MCP（stdio） | Spring AI 经 MCP client 调用 `remember` / `recall` / `forget` / `consolidate` | `medmemory-mcp` |
| REST | 需要会话管理端点，或已有 HTTP 客户端 | `python -m medmemory.api` |

MCP 客户端配置示例（命令路径与后端按部署环境替换）：

```json
{
  "mcpServers": {
    "medmemory": {
      "command": "medmemory-mcp",
      "env": {
        "MEDMEMORY_BACKEND": "redis",
        "MEDMEMORY_TENANT_ID": "hospital-a",
        "MEDMEMORY_DEPT_ID": "cardiology"
      }
    }
  }
}
```

REST 方式的最小调用序列（命名空间走查询参数）：

```bash
# 1. 建会话（session_id 可省略，由服务端生成）
curl -X POST "http://127.0.0.1:8000/sessions?tenant_id=hospital-a&dept_id=cardiology" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "s-001", "patient_id": "p-001"}'

# 2. 追加消息
curl -X POST "http://127.0.0.1:8000/sessions/s-001/messages?tenant_id=hospital-a&dept_id=cardiology" \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "patient", "content": "最近头痛"}]}'

# 3. 读取消息（mask=true 走字段级脱敏）
curl "http://127.0.0.1:8000/sessions/s-001/messages?tenant_id=hospital-a&dept_id=cardiology&mask=true"
```

若 Java 侧不经本服务、而是直接读写同一套 Redis / MySQL / ES，则双方必须遵循同一份
存储规范（键名、分表、字段、Protobuf 序列化），见
[统一存储对接规范](#统一存储对接规范与-springai-med-qa-互通) 与 [docs/storage-spec.md](./docs/storage-spec.md)。

---

## API 端点

应用工厂：`create_app(...)`；交互式文档：`/docs`（Swagger UI）与 `/openapi.json`。

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET /health` | 存活检查 | 进程级探针，恒返回 `ok` |
| `GET /health/ready` | 就绪检查 | 执行已注册探针，返回各组件状态 |
| `POST /sessions` | 创建会话 | 建立会话元数据（DTO 校验） |
| `GET /sessions` | 分页查询会话 | 按命名空间分页列出会话 |
| `GET /sessions/{session_id}` | 查询会话详情 | 不存在或不可见返回 404 |
| `POST /sessions/{session_id}/close` | 关闭会话 | `ACTIVE -> CLOSED` |
| `POST /sessions/{session_id}/archive` | 归档会话 | `ACTIVE/CLOSED -> ARCHIVED` |
| `DELETE /sessions/{session_id}` | 软删除会话 | `ARCHIVED -> DELETED`，不物理清除 |
| `POST /sessions/{session_id}/messages` | 追加消息 | 批量追加 + 可选脱敏，非活跃会话返回 409 |
| `GET /sessions/{session_id}/messages` | 游标分页查询消息 | 支持脱敏开关参数 |
| `GET /admin/stats` | 归档/会话统计 | 按命名空间聚合统计（自动翻页） |
| `POST /admin/sessions/{session_id}/migrate` | 跨存储迁移 | 触发源→目标后端迁移 |
| `POST /admin/sessions/{session_id}/snapshot` | 快照导出 | 内联返回 `payload_base64` + `sha256` + `size_bytes` |

**鉴权**：不注入认证器时，命名空间由查询参数（`tenant_id` / `dept_id`）给出；
注入 `ApiKeyAuthenticator` 后，请求须携带 API Key 请求头，并校验其科室 scope（支持 `"*"` 通配）。
缺失/无效密钥返回 401，越权访问返回 403。

---

## MCP 集成

安装可选依赖后，可把记忆能力作为 MCP server 暴露给任意 MCP 客户端（stdio）：

```bash
pip install "medmemory[mcp]"
python -m medmemory.mcp.server
```

命名空间由 `MEDMEMORY_TENANT_ID` / `MEDMEMORY_DEPT_ID` / `MEDMEMORY_PATIENT_ID` 指定，
存储后端由 `MEDMEMORY_BACKEND` 指定（默认 `memory`）。

**工具**

| 名称 | 说明 |
|---|---|
| `remember` | 写入一条医疗消息（`session_id` / `content` / `role` / 可选 `memory_type`） |
| `recall` | 读取会话消息；给出 `query`（可选 `entities`）且启用混合召回时按相关度返回，否则返回最近 `limit` 条；`memory_types` 可按类型多选过滤 |
| `forget` | 清空会话消息 |
| `consolidate` | 生成结构化摘要；启用分层整合后按 `window` / `threshold` 写入摘要记忆并提炼语义反思（`dry_run` / `reflect` 可控） |

**资源**

| URI | 说明 |
|---|---|
| `session://memory/{session_id}` | 会话记忆快照（JSON）：会话命名空间、消息总数，以及最近 5 条消息的角色与内容摘要（单条正文超过 80 字符时截断） |

---

## 混合召回（RRF）

`MemoryTools.recall` 在给出查询文本且启用混合召回时，会把会话内全部消息交给
`medmemory.retrieval` 做多通道排序，再用 RRF 融合：

| 通道 | 依据 | 不可用时 |
|---|---|---|
| `vector` | 查询与消息的向量余弦相似度 | 未注入嵌入函数，或候选没有向量 |
| `keyword` | BM25（文本字段） | 查询没有有效词元 |
| `entity` | 查询实体与消息实体标签的重合数 | 调用方没有给出查询实体 |
| `recency` | `created_at` 从新到旧 | 消息全都没有时间戳 |

融合公式 `score(doc) = Σ 1/(k + rank_i)`，`k` 默认 60。任一通道抛异常或返回空列表时
只跳过该通道，其余通道照常融合。开关关闭（默认）时 `recall` 仍返回最近 `limit` 条、
时序升序，结果与原来完全一致。

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `MED_MEMORY_HYBRID_RECALL` | `false` | 混合召回总开关 |
| `MED_MEMORY_RRF_K` | `60` | RRF 融合常数 k |

MCP 工具的签名相应扩展为 `recall(session_id, limit=10, query="", entities="")`
（`entities` 为逗号分隔字符串）。Python 侧可直接装配自定义通道：

```python
from medmemory.mcp.tools import MemoryTools
from medmemory.retrieval import HybridRecall, HybridRecallConfig, default_channels

hybrid = HybridRecall(
    default_channels(embed_query=my_embedder),  # 注入后多一个 vector 通道
    HybridRecallConfig(enabled=True, rrf_k=60),
)
tools = MemoryTools(history_factory, hybrid)
```

消息的实体标签来自元数据约定键：`entities`（逗号分隔）与 `entity:*`；本库不做实体抽取。

离线对比脚本（固定医疗记忆集，基线 = 仅新近度，混合 = 关键词 + 实体 + 新近度）：

```bash
python scripts/hybrid_recall_benchmark.py          # 逐查询 recall@3 / MRR 对比表
python scripts/hybrid_recall_benchmark.py --check  # 混合 MRR 不高于基线时退出码 1
```

---

## 记忆冲突消解（时间有效期 + 失效标记）

开启 `MED_MEMORY_CONFLICT_RESOLUTION` 后，记忆可以携带时间有效期；写入与已有有效记忆
**共享主题或实体**的新记忆时，新记忆的 `supersedes` 记录被取代的旧记忆 ID。旧记忆
**保留在历史中**，只是默认不再被召回——不做物理删除。

| 元数据键 | 含义 |
|---|---|
| `valid_from` | 生效时间（UTC epoch 毫秒）；缺省取消息的 `created_at` |
| `valid_to` / `expired_at` | 失效时间；到达后不再召回（`valid_to` 优先） |
| `invalidated_at` / `invalidated_by` | 显式失效标记与发起失效的记忆 ID |
| `supersedes` | 本条记忆取代的旧记忆 ID（逗号分隔） |
| `topic` / `subject` | 冲突判定主题（两者等价） |
| `entities` / `entity:*` | 冲突判定实体标签（与混合召回共用约定） |

两条记忆只要主题相同或任一实体重合即视为冲突；冲突只在**同一会话内**判定。
这些字段都落在 `MedMessage.metadata` 里，经 protobuf 序列化，六种存储后端行为一致。

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `MED_MEMORY_CONFLICT_RESOLUTION` | `false` | 冲突消解总开关；关闭时写入与召回行为完全不变 |
| `MED_MEMORY_INCLUDE_INVALIDATED` | `false` | 开启后召回同时返回已失效 / 已过期的记忆（尚未生效的仍不返回） |

```python
from medmemory.mcp.tools import MemoryTools

tools.remember("s-1", "患者血压 150/95", metadata={"topic": "血压"})
second = tools.remember("s-1", "患者血压 120/80", metadata={"topic": "血压"})
# second["invalidated"] == [第一条的 message_id]

tools.recall("s-1")  # 只返回 120/80；150/95 仍在历史里
```

底层过滤入口是 `MedChatMessageHistory.get_effective_med_messages(
include_invalidated=False, now_ms=None)`，自定义读写路径可直接复用。

---

## 记忆类型（工作 / 语义 / 情景 / 程序性）

记忆可带一个可选的 `memory_type` 标签，落在 `MedMessage.metadata` 里，经 protobuf
序列化，六种存储后端行为一致：

| 类型 | 取值 | 典型用途 |
|---|---|---|
| 工作记忆 | `working` | 当前任务内的临时状态（待办、当前问诊焦点） |
| 语义记忆 | `semantic` | 稳定事实与知识（诊断、过敏史、用药禁忌） |
| 情景记忆 | `episodic` | 按时间发生的具体事件（某次问诊、某条主诉） |
| 程序性记忆 | `procedural` | 做法与流程（复诊流程、检查开单习惯） |

未写 `memory_type` 的条目（包括历史数据）按默认类型 **`episodic`** 处理：会话消息
本身就是按时间发生的情景记忆，因此默认值不改变既有召回结果。

```python
tools.remember("s-1", "患者对青霉素过敏", memory_type="semantic")
tools.remember("s-1", "头晕三天", memory_type="episodic")

tools.recall("s-1", memory_types=["semantic"])  # 只取语义记忆
tools.recall("s-1", memory_types=["semantic", "working"])  # 可多选
```

**过滤顺序**：类型过滤先于截断与排序。时序路径先筛类型再取最近 `limit` 条
（不会因为最近几条类型不符而挤掉更早的匹配项）；混合召回路径先筛类型再交给
RRF 融合（其它类型的强关键词命中不进入候选）。不传 `memory_types` 时两条路径
都与原行为完全一致。

MCP 工具签名：`remember(session_id, content, role, metadata, memory_type)`、
`recall(session_id, limit, query, entities, memory_types)`，`memory_types` 为
逗号分隔字符串。类型名大小写不敏感，非法取值抛 `ValueError`。

---

## 分层整合（摘要 / 反思）

`MED_MEMORY_CONSOLIDATION=1` 时，`consolidate` 从「结构化统计」升级为两层整合；
默认关闭时返回的字典与原来完全一致，也不写库。

| 层 | 做什么 | `memory_type` | 关键元数据 |
|---|---|---|---|
| 摘要层 | 把最近 `window` 条之外的旧、低价值消息折叠成一条摘要记忆 | `episodic` | `consolidation=summary`、`sources`、`source_count`、`valid_from`、`supersedes` |
| 反思层 | 按主题 / 实体分组，把组内最新结论提炼成稳定语义记忆 | `semantic` | `consolidation=reflection`、`sources`、`source_count`、`valid_from`、`supersedes`、`topic` / `entities` |

- **窗口与阈值**：最近 `window` 条（默认 6）对话消息保留原文；窗口之外至少 `threshold` 条
  （默认 2）候选才触发摘要。已整合的记忆、已被整合收录的来源、语义 / 程序性记忆不参与折叠。
- **确定性摘要**：摘要正文是「角色 + 截断原文」的结构化拼接，不调用 LLM、不做文本理解。
- **分组依据**：反思只按消息已有的 `topic` / `subject` / `entities` / `entity:*` 标签分组，
  没有标签的消息不参与（本库不做实体抽取）。
- **来源可回看**：`sources` 是逗号分隔的来源消息 ID，原文始终保留在会话历史里。
- **反思去重**：同一主题下内容相同且来源已被覆盖时不重复写入；证据更新时新反思在
  `supersedes` 里登记旧反思。
- **dry-run**：`dry_run=True` 只返回将要写入的内容（`message_id` 为 `None`），不改会话。
- **默认召回不变**：整合记忆就是普通消息，和原文一样参与时序召回 / 混合召回；
  只有开启冲突消解后，`supersedes` 才会让被取代的条目默认不可见。

MCP 工具签名：`consolidate(session_id, window=6, threshold=2, dry_run=False, reflect=True)`。

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `MED_MEMORY_CONSOLIDATION` | `false` | 分层整合总开关；关闭时 `consolidate` 只返回结构化统计 |

```python
tools.consolidate("s-1", window=6, dry_run=True)  # 先看会写入什么
tools.consolidate("s-1")  # 真正写入摘要 + 反思
```

---

## 记忆评测（LongMemEval 式基准 + 医疗记忆集）

`scripts/memory_eval.py` 在自建的小型医疗记忆集上对比四种召回模式，全部为**合成数据**
（虚构患者与对话），不含真实患者信息，也不需要任何中间件或模型服务。

**数据集**：`scripts/data/medical_memory_eval.jsonl`，每行一个场景（12 个场景 / 96 条
记忆 / 25 个带标注问题），覆盖高血压、糖尿病、药物过敏、抗凝、孕期、术后、小儿发热、
中医辨证、慢性肾病、哮喘、抑郁随访与痛风。字段：

| 字段 | 说明 |
| --- | --- |
| `scenario_id` / `description` | 场景标识与说明 |
| `memories[].id` / `content` | 场景内唯一的记忆 ID 与合成医疗文本 |
| `memories[].entities` / `topic` | 实体标签与冲突主题（与召回 / 冲突消解共用约定） |
| `memories[].memory_type` | `working` / `semantic` / `episodic` / `procedural` |
| `memories[].created_at` | 场景内 1 起的时序序号；落库时映射为固定 epoch 毫秒 |
| `questions[].query` / `entities` | 查询文本与查询实体 |
| `questions[].memory_types` | 类型标注；只有「混合 + 类型过滤」模式使用 |
| `questions[].relevant` | 人工标注的应召回记忆 ID（证据集合） |

**四种模式**：时序召回（仅新近度，基线）· 混合召回（关键词 + 实体 + 新近度 RRF）·
混合 + 类型过滤（召回前按标注类型筛选）· 混合 + 冲突消解（召回前按有效期 / 取代关系
只保留有效记忆）。会话装配走真实的内存存储与 `MemoryTools.recall` 读路径。

**指标**（`k` 默认 3）：

| 指标 | 定义 |
| --- | --- |
| `recall@k` | 前 k 个结果命中的标注记忆占全部标注记忆的比例 |
| `MRR` | 第一个标注记忆排名的倒数 |
| `nDCG@k` | 二元相关性下的归一化折损累计增益（`medmemory.retrieval.ndcg_at_k`） |
| `evidence coverage@k` | 前 k 个结果覆盖标注证据的比例（默认 k=5） |

> **关于「答案忠实度」**：本仓库不调用真实 LLM，无法评测生成答案是否忠于证据。
> `evidence coverage` 是它的**可评估替代口径**——只回答「召回的证据有没有覆盖标注
> 证据」，**不是**语义忠实度，也不评价答案正确性或幻觉。

```bash
python scripts/memory_eval.py                       # 指标表格
python scripts/memory_eval.py --json report.json    # 另存完整 JSON 报告（含逐题明细）
python scripts/memory_eval.py --check               # 回归门禁，不达标退出码 1
```

**门禁阈值**（`--check`，k=3、证据预算=5；按当前数据集实测值留约 0.02~0.05 回归余量）：

| 模式 | recall@3 | MRR | nDCG@3 | evidence coverage@5 |
| --- | --- | --- | --- | --- |
| 混合召回 | ≥ 0.90 | ≥ 0.88 | ≥ 0.87 | ≥ 0.92 |
| 混合 + 类型过滤 | ≥ 0.97 | ≥ 0.95 | ≥ 0.95 | ≥ 0.97 |
| 混合 + 冲突消解 | ≥ 0.90 | ≥ 0.89 | ≥ 0.88 | ≥ 0.92 |

另外要求混合召回的 MRR 与 nDCG 都**严格高于**时序基线。改动召回、类型过滤或冲突消解
逻辑后跑一次 `--check`，低于阈值即视为回归。

**本地实测结果**（k=3、证据预算=5，数据集 `scripts/data/medical_memory_eval.jsonl`，复现命令
`python scripts/memory_eval.py`）：

| 模式 | recall@3 | MRR | nDCG@3 | evidence coverage@5 |
| --- | --- | --- | --- | --- |
| 时序召回（基线） | 0.380 | 0.397 | 0.283 | 0.800 |
| 混合召回 | 0.940 | 0.927 | 0.917 | 0.960 |
| 混合 + 类型过滤 | 1.000 | 0.980 | 0.985 | 1.000 |
| 混合 + 冲突消解 | 0.940 | 0.933 | 0.923 | 0.960 |

---

## 统一存储对接规范（与 springai-med-qa 互通）

为保证异构系统数据互通，两仓库严格遵循同一套规范（完整版见 [docs/storage-spec.md](./docs/storage-spec.md)）：

| 项 | 规则 |
|---|---|
| Redis 键 | `med:chat:{tenant_id}:{dept_id}:{session_id}`（`:messages` 列表 + `:meta` 哈希，hash tag 用 `{session_id}`） |
| MySQL 分表 | `med_message_{crc32(session_id) % 16}`（共 16 张表，编号补零 `med_message_00`~`med_message_15`） |
| ES 归档索引 | `med-chat-archive-{yyyy.MM}`（按月滚动，UTC） |
| 消息字段 | `message_id` / `session_id` / `tenant_id` / `dept_id` / `patient_id` / `role` / `content` / `token_count` / `masked` / `created_at` / `metadata` |
| 主键 | `message_id` 为 UUIDv7（RFC 9562），时序有序 |
| 时间单位 | 一律 UTC epoch 毫秒（`int64`） |
| 序列化 | Protobuf 二进制（`protos/med_session.proto`），存储层禁止 JSON |

---

## 本地开发与测试

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows；Linux/macOS 用 source .venv/bin/activate
pip install -e ".[dev]"

python -m pytest -q              # 全量单测（fakeredis / sqlite 内存库替身，无需真实中间件）
ruff check . && ruff format --check .
mypy
```

需要接入真实中间件的集成测试见下一节。

---

## 集成测试（真实中间件，可选）

默认 `pytest` **不需要任何真实中间件**。真实后端用例单独放在 `tests/test_integration/`，
统一打 `integration` 标记，并且需要同时满足两个条件才会真正执行：

1. 环境变量 `MED_MEMORY_IT=1`（显式开关）；
2. 目标服务端口可连（Redis Cluster 还要求 `cluster_state:ok`，见下）。

任一条件不满足时用例自动 `skip`，跳过原因里带可复制的启动命令。

```bash
docker compose -f docker-compose.integration.yml up -d      # Redis + MySQL + ES + Redis Cluster(3主3从)
MED_MEMORY_IT=1 pytest -m integration                       # 只跑真实后端用例
docker compose -f docker-compose.integration.yml down -v
```

> **本机已有中间件容器时不必再起一套**：直接覆盖地址指向现有容器即可，
> 见 [`docs/integration-tests.md`](./docs/integration-tests.md)（含 PowerShell 命令与最近一次 83 passed 的结果）。

| 项 | 说明 |
|---|---|
| 服务地址 | 默认 `redis://localhost:16379/15` · `mysql+pymysql://root:med@localhost:13306/med_memory` · `http://localhost:19200` · `redis://localhost:17001/0`（集群种子节点） |
| 端口约定 | 宿主端口刻意避开标准端口（6379 / 3306 / 9200），避免与本机既有中间件抢占 |
| 地址覆盖 | `MED_MEMORY_IT_REDIS_URL` / `MED_MEMORY_IT_MYSQL_URL` / `MED_MEMORY_IT_ELASTICSEARCH_URL` / `MED_MEMORY_IT_REDIS_CLUSTER_URL` |
| 用例范围 | 复用 `tests/test_stores/behavior.py` 跨后端行为基准套件，再补服务端特有断言（键类型、原生 TTL、分表落表、按月索引、hash tag 同 slot、集群 pipeline 语义、集群故障转移） |
| MySQL 前置 | DBAPI 驱动 `pymysql` 随 `[mysql]` / `[dev]` extras 一起装，缺失时 MySQL 用例跳过 |
| CI | 可选工作流 `.github/workflows/integration.yml`（手动触发 + **每日夜间定时**），不阻塞 `ci.yml` 必过门禁；按服务**分片并行**，跑之前先过分片前置守卫，五个分片只产出各自的 JUnit 报告，趋势与总账统一由汇总作业基于**同一份滚动基线**渲染，由看板作业发布为 GitHub Pages 页面，并由汇总作业把整轮结论回写为 commit status 徽章（context: `integration/nightly`，见下） |

探针与开关逻辑在 `medmemory/testing/services.py`，只用标准库，
因此「能不能跑」的判断本身不依赖任何中间件客户端。

### 前置守卫：把「集体跳过」变成红灯

集成用例在服务不可达时会 `skip`（本地开发的正确行为），但在 CI 上表现为
**全绿却一条真机断言都没跑**的假绿灯。守卫用 `MED_MEMORY_IT_REQUIRED`
声明「必须可用」的服务清单，逐个探针，任一不可用即退出码 1：

```bash
# 本地：服务起好后先自检，再跑用例
docker compose -f docker-compose.integration.yml up -d
MED_MEMORY_IT=1 MED_MEMORY_IT_REQUIRED=redis,mysql,elasticsearch,redis-cluster \
  python -m medmemory.testing.preflight
MED_MEMORY_IT=1 pytest -m integration
```

| 项 | 说明 |
|---|---|
| 变量 | `MED_MEMORY_IT_REQUIRED`（逗号分隔，去空白去重）；未声明任何服务时守卫直接通过 |
| 入口 | `python -m medmemory.testing.preflight`，可选 `--wait SECONDS` 轮询等待容器冷启动 |
| 退出码 | 全部就绪（或未声明）为 `0`；存在未就绪 / 拼错的服务为 `1` |
| 边界 | 只判 TCP 可达，不握手；「集群是否已收敛」由用例自己的夹具（`CLUSTER INFO`）兜底 |

### 分片并行与分片解析

真机套件按服务切成五个**互不依赖**的分片，每个分片在自己的 CI runner 上只拉起
自己需要的容器，墙钟时间由「最慢的那个分片」决定，而不是「全部服务串行之和」。
破坏性演练（停主节点 → 从节点晋升）单独成片：它自己起一套集群，不污染只读套件：

| 分片 | 用例 | 需要的服务 | 额外步骤 | 超时预算 |
|---|---|---|---|---|
| `redis` | `test_redis_live.py` | `redis` | — | 15m |
| `mysql` | `test_mysql_live.py` | `mysql` | — | 20m |
| `elasticsearch` | `test_es_live.py` | `elasticsearch` | — | 30m |
| `redis-cluster` | `test_redis_cluster_live.py` | `redis-cluster` | 6 节点 + `redis-cluster-init` 一次性组集群 | 30m |
| `redis-cluster-failover` | `test_redis_cluster_failover.py` | `redis-cluster` | 6 节点 + `redis-cluster-init` 一次性组集群 | 25m |

分片表（用例路径 / 必需服务 / compose 服务名 / 初始化容器 / 环境变量 / 超时预算）是
**单一真值来源**，由 `medmemory/testing/shards.py` 生成（纯标准库），
工作流里不出现任何服务地址字面量，也不硬编码分片名、容器名与分片数量——新增分片只需改那个模块：

```bash
python -m medmemory.testing.shards                                   # 列出全部分片
python -m medmemory.testing.shards --format matrix                   # GitHub Actions 矩阵 JSON（分片名 + 超时预算）
python -m medmemory.testing.shards --shard mysql --format required   # redis,mysql… 里本分片那几项
python -m medmemory.testing.shards --shard redis --format paths      # 可直接拼在 pytest 后面
python -m medmemory.testing.shards --shard redis-cluster --format compose
python -m medmemory.testing.shards --shard redis-cluster --format init
python -m medmemory.testing.shards --shard redis --format env        # KEY=VALUE，可 >> $GITHUB_ENV
```

| 项 | 说明 |
|---|---|
| `--shard` | 可重复；省略或传 `all` 表示全部分片；分片名拼错时退出码 `2` 并把合法取值写进 stderr |
| `--format` | `table`（默认）/ `paths` / `required` / `compose` / `init` / `env` / `matrix` |
| 墙钟预算 | 分片表逐片声明 `timeout_minutes`（未声明时落到 `DEFAULT_TIMEOUT_MINUTES`），`--format matrix` 一并输出，工作流 `timeout-minutes: ${{ matrix.timeout_minutes }}` 逐片生效——卡死的 compose 或 pytest 会被及时掐掉，而不是耗光 runner 的 6 小时上限 |
| 环境透传 | `--format env` 会读本机环境变量：本地覆盖了某个服务地址时原样透传，本地与 CI 行为一致 |

本地按分片跑单个后端（只起该分片的容器）：

```bash
docker compose -f docker-compose.integration.yml up -d --wait mysql
MED_MEMORY_IT=1 MED_MEMORY_IT_REQUIRED=mysql pytest -m integration \
  $(python -m medmemory.testing.shards --shard mysql --format paths)
docker compose -f docker-compose.integration.yml down -v
```

### 夜间 CI 与趋势上报

`integration.yml` 每日 18:00 UTC（北京时间次日 02:00）跑一次，五个分片并行。
矩阵本身也是数据：`plan` 作业先用 `--format matrix` 把分片表渲染成单行 JSON
（分片名 + 逐片超时预算）写进 `$GITHUB_OUTPUT`，`integration` 作业 `needs: plan`
并用 `fromJSON` 消费，`timeout-minutes` 逐片生效。每个分片除了执行用例还做四件事：

| 步骤 | 动作 |
|---|---|
| 服务 | `docker compose -f docker-compose.integration.yml up -d --wait <本分片服务>`：中间件统一走 compose（`services:` 无法按矩阵分片），`--wait` 等健康检查通过；集群分片再多一步 `run --rm redis-cluster-init` |
| 环境 | `python -m medmemory.testing.shards --shard <分片> --format env >> "$GITHUB_ENV"`：总开关、本分片必需服务清单与地址全部由模块给出 |
| 守卫 | `python -m medmemory.testing.preflight` 在用例之前跑：本分片的必需服务任一不可用即整步失败（见上） |
| 报告 | `pytest -m integration --junit-xml=reports/<分片>/integration.xml`，失败也照常出报告，随后按分片上传为 artifact 供汇总作业下载 |

`fail-fast: false`：一个分片红不代表其它分片没有价值，五个分片各自出结论。

汇总与趋势口径在 `medmemory/testing/trend.py` 与 `testing/aggregate.py`，
**纯标准库**（`xml.etree.ElementTree`），汇总口径一律从 `<testcase>` 子节点推导，
不信任 `<testsuite>` 上的 `tests=` / `failures=` 属性。

**两套基线合一（D47）**：分片粒度的用例级趋势（新增失败 / 已修复 / 通过率变化）
原先由各分片作业用 trend CLI 各自维护、各滚一份缓存；现在趋势整体上收汇总作业
的总账对比小节，与整轮趋势共享**同一份** `baseline/` 滚动基线——整套夜间报告只有
一份缓存、一套口径。trend CLI 本身保留，本地单报告仍可直接复现：

```bash
MED_MEMORY_IT=1 pytest -m integration --junit-xml=reports/redis/integration.xml
python -m medmemory.testing.trend reports/redis/integration.xml --output reports/redis/trend.md
```

首次运行（没有基线）时基线列显示 `—`，不会报错。

### 分片结果聚合（汇总作业）

五个分片跑完后，`aggregate` 作业（`needs: integration` + `if: always()`）把五份 JUnit
报告合成一份总账贴进 Job Summary，并给出**整轮唯一的结论退出码**——不必点开五个作业
才知道今晚绿没绿：

| 内容 | 说明 |
|---|---|
| 分片明细表 | 每个分片一行：用例数 / 通过 / 失败 / 跳过 / 通过率 / 耗时；缺报告的分片标 `⚠️ 无报告`，不伪造 0 数据 |
| 合计行 | 只统计已解析的报告，通过率分母排除跳过用例 |
| 与上一轮对比 | 整轮合计的**用例数 / 通过 / 失败 / 跳过 / 通过率 / 耗时**变化 + 逐分片状态表（`持平` / `✅ 改善` / `⚠️ 回退` / `新增` / `⚠️ 缺报告`）+ **逐分片趋势**（每片的用例级新增失败 / 已修复 / 通过率变化，口径与 trend CLI 一致）+ 跨分片的**本轮新增失败 / 已修复**清单 |
| 缺失报告 | 逐片列出原因与期望路径（`reports/<分片>/integration.xml`） |
| 失败用例 | 跨分片清单，带 `分片 · classname::name` 前缀，同名用例不会混淆 |
| 最慢用例 | 跨分片排序的前 N 条（`--slowest`，默认 5） |

聚合逻辑在 `medmemory/testing/aggregate.py`，**纯标准库**；用例明细的解析
直接复用 `testing/trend.py`，不重复实现一遍 XML 解析：

```bash
# 只看本轮总账
python -m medmemory.testing.aggregate --reports-dir reports \
  --output reports/integration-aggregate.md

# 与上一轮对比：--baseline-dir 指向上一轮的报告，--snapshot-dir 把本轮存给下一轮
python -m medmemory.testing.aggregate --reports-dir reports \
  --baseline-dir baseline --snapshot-dir baseline \
  --output reports/integration-aggregate.md
```

**总账基线怎么滚动**：`aggregate` 作业用 `actions/cache`（`path: baseline`，key 带
`run_id`、`restore-keys` 前缀命中上一次）恢复上一轮的分片报告；聚合时 `--baseline-dir baseline`
据此渲染对比小节，`--snapshot-dir baseline` 把本轮报告按规范布局
`baseline/<分片>/integration.xml` 存一份，随缓存滚动给下一次运行。于是整轮对比
**不需要任何外部存储**；首次运行（缓存未命中）时对比小节不出现。
D47 起**两套基线合一**：逐分片的用例级趋势（新增失败 / 已修复）也由这份同一基线
渲染，分片作业不再各自滚动缓存——整套夜间报告一份缓存、一套口径。基线本身不齐
（上一轮有分片在 pytest 之前就挂了）时对比仍然可用，但会显式列出缺哪几片，
避免把「少了一片」误读成「用例变少了」。

| 退出码 | 含义 |
|---|---|
| `0` | 所有分片报告齐备且没有失败 / 错误用例 |
| `1` | 有分片报告缺失或无法解析（CI 基础设施问题，禁止静默绿灯） |
| `2` | 报告齐备但存在失败 / 错误用例 |
| `3` | `--shard` 传了未知分片名（用法错误） |

无论退出码是多少，汇总 Markdown 都会**先写出来**：工作流里「聚合」与「贴摘要」是两步，
后者带 `if: always()`，所以聚合失败时最需要看的那份总账反而不会丢。
`--snapshot-dir` 的快照同样在返回退出码之前完成，一次基础设施故障不会把基线链断掉。

报告目录两种布局都认：本地跑出来的 `reports/<分片>/integration.xml`，以及
`actions/download-artifact` 解出来的 `reports/integration-report-<分片>/integration.xml`
（目录名即 artifact 名）。期望聚合哪些分片由分片表决定，与上面的矩阵取值同源，
工作流不重复声明一份分片清单。

### 夜间看板（GitHub Pages）

总账此前只活在 Job Summary 里：要么登进 GitHub 点开当次运行，要么在 artifact 里翻
JUnit XML。`dashboard` 作业把**同一份总账**渲染成一份自包含 HTML 页面（内联 CSS、
零外部资源、零 JS，浅色主题），发布到仓库的 `gh-pages` 分支——于是「今晚绿没绿、
哪一片退化了、新增了哪些失败」有一个固定 URL 的日常入口：

| 项 | 说明 |
|---|---|
| 渲染 | `python -m medmemory.testing.dashboard --reports-dir ledger/reports --baseline-dir ledger/baseline --output site/index.html`，纯标准库；页面数据与 Job Summary **同源同口径**（直接消费 `aggregate` 模块的聚合结果，不重新解析 XML、不重新定义通过率口径） |
| 数据来源 | `aggregate` 作业在**聚合之前**上传的 `integration-ledger` artifact：既有本轮分片报告，也有刚恢复出来的上一轮基线——聚合的 `--snapshot-dir` 会把 `baseline/` 覆盖成本轮快照，所以上传必须发生在聚合之前，否则看板只能「本轮 vs 本轮」 |
| 发布 | `peaceiris/actions-gh-pages@v4`（`publish_dir: ./site`、`keep_files: true`，每轮只覆盖 `index.html`）；`contents: write` 权限只授予这一个作业 |
| 门禁 | 看板**不是门禁**：作业 `if: always()`，矩阵或汇总红了也发布；退出码 `0/1/2/3` 与聚合 CLI 一致，仅供本地排查 |
| 页面内容 | 结论徽章（全部通过 / 存在失败 / 报告不齐）、分片明细表（缺报告的分片整行标注，不伪造 0）、与上一轮对比（合计变化 + 逐分片状态，任一侧缺报告显示 `—`）、失败用例清单、耗时最长用例 |
| 安全 | 所有动态文本（用例名、分片名、运行链接）一律 `html.escape`，页面无表单、无 JS，不存在注入面 |

本地复现（不起容器，拿已有的报告目录即可）：

```bash
python -m medmemory.testing.dashboard \
  --reports-dir reports --baseline-dir baseline \
  --run-url "https://github.com/<owner>/<repo>/actions/runs/<run_id>" \
  --output site/index.html
```

开启方式：仓库 **Settings → Pages → Source** 选择 `gh-pages` 分支根目录即可
（工作流只负责推送页面，不代管 Pages 设置）。离线单测在
`tests/test_integration/test_dashboard.py`，工作流契约在
`tests/test_ci/test_integration_workflow.py::TestDashboardJob`。

### 状态徽章（commit status）

看板是「打开才看」的视图，徽章是「一眼就看」的视图：`aggregate` 作业末尾把
**同一份总账的结论**回写成 commit status（context: `integration/nightly`），
于是 README 顶部徽章与提交页 / 检查列表都有「最近一轮夜间集成绿没绿」的一眼结论。
发布逻辑在 `medmemory/testing/notifier.py`，**纯标准库**
（`urllib.request` + `json`）：

| 项 | 说明 |
|---|---|
| 状态映射 | 全绿 → `success`；齐备但有失败用例 → `failure`；报告缺失或其它退出码 → `error`（基础设施故障禁止伪装成绿灯）。口径与聚合 CLI 的退出码逐字同源（`aggregate.verdict_exit_code`，两处不可能漂移） |
| 内容 | `description` 是一句话结论（`12/12 passed across 5 shards` / `1 failing of 12 across 5 shards` / `1/5 shards missing reports`，超 140 字符截断）；`target_url` 指向当次运行 |
| 结论现算 | 发布步骤直接读同一份 `reports/` 现算结论，不依赖上一步的退出码传递——上一步挂了（缺报告）照样能发布 `error`，而不是静默跳过 |
| 为什么不是 PR 评论 | 集成工作流只挂 `workflow_dispatch` + 夜间 cron：重型 docker 套件不该随每个 PR 运行，因此没有 PR 可评论；commit status 是同一信息在「提交维度」的正确载体 |
| 容错 | 步骤带 `continue-on-error`：token 失效或网络故障只是「徽章没更新」，不把作业染红；`statuses: write` 权限只授予 `aggregate` 作业（最小权限） |
| 安全 | token 只经 `GITHUB_TOKEN` 环境变量传入，不出现在命令行；POST 经可注入 opener 完成，离线单测不碰网络 |

本地生成本仓库的徽章片段（或换成自己的 `owner/name` 粘进 README）：

```bash
python -m medmemory.testing.notifier --repo xxinjie21/medmemory --print-badge
```

离线单测在 `tests/test_integration/test_notifier.py`（假 opener 替身 + 子进程级
`python -m` 入口校验），工作流契约在
`tests/test_ci/test_integration_workflow.py::TestStatusNotification`。


### Redis Cluster（三主三从）

编排会起 6 个节点（宿主端口 17001–17006 + 集群总线端口 27001–27006），
再由一次性容器 `redis-cluster-init` 组装成 3 主 3 从、16384 槽全覆盖的集群。

集群节点必须向客户端与对端广播一个**双向可达**的地址（`--cluster-announce-ip`），
否则客户端会拿到不可达的容器内网 IP，集群也永远停在 `cluster_state:fail`：

| 环境 | 广播地址 |
|---|---|
| Linux（含 GitHub Actions runner） | 默认 `172.31.240.1`（编排固定子网的网关），双向可达，**无需设置** |
| Docker Desktop（Windows / macOS） | 容器 IP 与子网网关都不可从宿主机访问，**必须**显式指定宿主机局域网 IP |

```bash
# Docker Desktop 用户：先探测本机局域网 IP，再起服务
export MED_MEMORY_IT_CLUSTER_IP=$(python -c "import socket;s=socket.socket(2,2);s.connect(('192.0.2.1',9));print(s.getsockname()[0])")
docker compose -f docker-compose.integration.yml up -d
```

> 该变量只影响「怎么起集群」，不影响用例本身：用例侧只需 `MED_MEMORY_IT_REDIS_CLUSTER_URL`。

集群用例还覆盖了一条**替身测不出**的真机约束：redis-py 的集群客户端弃用了 `MULTI`
（`pipeline(transaction=True)` 抛 `RedisClusterException`），因此 `RedisClusterMedHistory`
必须覆写 `_pipeline()` 使用非事务 pipeline。详见 `docs/architecture.md` ADR-11。

### 故障转移演练（破坏性用例）

`tests/test_integration/test_redis_cluster_failover.py` 是唯一会**主动破坏环境**的用例：
它用 `docker stop` 停掉一个主节点，验证集群自动把其从节点晋升为新主、读写仍可用，
再 `docker start` 把节点拉回并等到集群重新收敛为 3 主 16384 槽全覆盖。
无论断言成败都会在 `finally` 里恢复环境，避免把降级集群留给后续用例。

演练依赖两个前提：

| 前提 | 说明 |
|---|---|
| 显式容器名 | 6 个节点在编排里固定为 `med-memory-integration-redis-cluster-N`，演练据此定位目标节点（默认命名会漂移） |
| `docker` CLI | 宿主机需有可用的 `docker` 命令；缺失时该模块整体跳过 |

拓扑解析与目标选择（`CLUSTER NODES` 文本解析、主/从配对、容器名映射、可注入时钟的轮询）
全部抽在 `medmemory/testing/cluster.py` 里，**纯标准库**，
因此这部分逻辑在没有 Docker 与 Redis 的机器上也有完整的离线单测。

---

## 发布与版本

**版本单一事实源**：`pyproject.toml` 的 `[project].version` 与包内
`medmemory.__version__` 必须逐字一致（由 `tests/test_package.py` 守住），
发布 tag 也必须与之逐字一致。

发布流程由 `.github/workflows/release.yml` 承载，只由 `v*` 形态的 tag 触发
（如 `v0.1.0`），分支推送与 PR **不会**触发发布：

```bash
git tag v0.1.0
git push origin v0.1.0        # 触发 release.yml
```

工作流分三个作业，逐级卡关：

| 作业 | 动作 |
|---|---|
| `verify` | ① 版本守卫：tag ↔ pyproject ↔ `__version__` 三方比对；② 全量 `pytest`；③ `python -m build` 产出 sdist + wheel；④ 产物校验：sdist/wheel 齐全、wheel 内必需成员与元数据版本正确；⑤ 上传 `distributions` artifact |
| `github-release` | 先按 Conventional Commits 渲染发布说明（`changelog.py`：范围为上一个 tag..HEAD，首次发布取全历史），再用官方 `gh release create` 建 Release，附上 sdist/wheel 与说明文件（`--verify-tag` 保证 tag 真实存在） |
| `publish-pypi` | **默认关闭**；仅当仓库变量 `PUBLISH_TO_PYPI` 设为 `true` 时执行，走 PyPI Trusted Publishing（OIDC），不需要任何 token secret |

权限按最小化授予：顶层 `contents: read`，只有建 Release 的作业提升为
`contents: write`，只有 PyPI 作业持有 `id-token: write`。

守卫本身是一个纯标准库模块，可在本地预演同样的检查：

```bash
python -m medmemory.release --tag v0.1.0                     # 版本一致性
python -m medmemory.release --dist dist --expected-version v0.1.0   # 产物完整性
```

两条命令通过返回 `0`，失败返回 `1` 并逐条打印差异（CI 日志里可直接定位）。

**发布说明**不再依赖 GitHub 的 `--generate-notes`：`changelog.py`（纯标准库）
解析 `git log` 里符合 Conventional Commits 规范的提交，按 type 分组渲染
Markdown（Breaking Changes 章节置顶，未知 type 也有兜底标题），本地即可预演：

```bash
python -m medmemory.changelog --tag v0.1.0 --rev-range v0.0.9..HEAD
python -m medmemory.changelog --log-file commits.txt --output notes.md  # 离线渲染
```

---

## 每日迭代节奏

项目按 [ROADMAP.md](./ROADMAP.md) 的分阶段任务表，由每日自动化任务完成「编码 → 单测 → 提交 → 推送 GitHub」闭环，每个迭代点 30–60 分钟可独立提交。当前已完成阶段 0–4（D1–D35），以及阶段 5 的存储补齐与发布工程（D36 MySQL 适配器、D37 真实中间件集成测试、D38 发布流水线、D39 Redis Cluster 真机用例、D40 集群故障转移演练、D41 夜间 CI 与趋势上报、D42 MySQL 真机用例入 CI 与前置守卫、D43 集成套件按服务分片并行、D44 分片结果聚合汇总作业、D45 汇总总账与上一轮基线对比、D46 故障转移演练独立分片与超时预算、D47 两套基线合一：分片粒度趋势上收汇总作业、D48 夜间看板：总账渲染为自包含 HTML 发布到 GitHub Pages、D49 状态徽章：夜间集成结论回写 commit status、D50 发布说明：Conventional Commits 渲染替代 GitHub 自动生成、D51 提交信息守门：pre-commit commit-msg 钩子 + ci.yml PR 作业按同一套 Conventional Commits 字段级规则拦截不合规提交）。

---

## License

MIT
