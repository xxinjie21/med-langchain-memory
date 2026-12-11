# medmemory 存储后端实连测试（Windows 本地，复用已有中间件容器）

默认 `pytest` 只跑离线套件；实连测试需要**显式开关 + 真实服务**。本机已有
`windows-mysql`、`windows-redis`、`windows-es` 容器，因此不需要再起一套 compose。

## 前提

- 容器在跑：`windows-mysql`(3306)、`windows-redis`(6379, 密码 123456)、`windows-es`(9200)
- venv 已装 extras：`.venv\Scripts\python.exe -m pip install -e ".[dev]"`

## 跑法（PowerShell）

```powershell
$env:MED_MEMORY_IT = '1'
$env:MED_MEMORY_IT_REDIS_URL = 'redis://:123456@localhost:6379/15'
$env:MED_MEMORY_IT_MYSQL_URL = 'mysql+pymysql://root:123456@localhost:3306/med_memory'
$env:MED_MEMORY_IT_ELASTICSEARCH_URL = 'http://localhost:9200'

.venv\Scripts\python.exe -m pytest -m integration `
  tests/test_integration/test_redis_live.py `
  tests/test_integration/test_mysql_live.py `
  tests/test_integration/test_es_live.py -q
```

## 覆盖内容

| 套件 | 验证的服务端事实 |
| --- | --- |
| `test_redis_live.py` | 键布局（List / Hash）、Redis 原生 TTL、protobuf 载荷字节级往返、`clear()` 删双键 |
| `test_mysql_live.py` | 分表 DDL、hash 路由命中正确物理表、会话索引与消息仓储、软删除与保留期 |
| `test_es_live.py` | 按月滚动索引命名、bulk 写入、`clear()` 删除归档文档 |

三套都复用 `tests/test_stores/behavior.py` 的跨后端行为基准，因此实连结果与
`fakeredis` / SQLite / fake ES 单测**共享同一份语义契约**——替身通过不代表实连通过，
实连通过才证明存储语义没有偏差。

## 最近一次结果（2026-12-11）

```
83 passed, 2 skipped
```

2 个跳过是 Redis Cluster 用例（本机未起 6 节点集群），其余全部在真实中间件上执行。

## 隔离

- Redis 走 DB 15（集成专用库），夹具在每个用例前后 `flushdb()`
- MySQL 用独立库 `med_memory`
- ES 索引用测试前缀，收尾删除

所以不会污染业务数据。

## AI-billing @observe live e2e

`tests/test_observe_ai_billing_live.py` verifies medmemory `@observe` against a
real ai-billing server + MySQL:

1. memory dual-write (patient + assistant)
2. ai-billing `ai_usage` report
3. `ai_usage_daily` aggregation

```powershell
$env:MED_MEMORY_IT = '1'
$env:AI_BILLING_REPORT_URL = 'http://localhost:8080/api/usage/report'
$env:AI_BILLING_TOKEN = '<ai-billing login token>'
$env:AI_BILLING_DB_URL = 'mysql+pymysql://root:123456@localhost:3306/ai_billing'

.venv\Scripts\python.exe -m pytest tests/test_observe_ai_billing_live.py -m integration -q
```

The test uses a unique `feature`, sends `model=gpt-4o`,
`promptTokens=1000`, `completionTokens=500`, verifies `deptId` / `userId` /
`feature` / `model`, and cleans up the `ai_usage` + `ai_usage_daily` rows it
creates. `request_id` is shortened to fit ai-billing `request_id varchar(64)`.
Skipped unless `MED_MEMORY_IT=1` + `AI_BILLING_REPORT_URL` are set.
