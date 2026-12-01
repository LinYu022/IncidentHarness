# IncidentHarness

面向分布式微服务故障定位与受控自愈场景的**轻量化、可观测、可恢复 Agent 执行运行时**。项目脱离重型编排框架，基于原生 `Python asyncio` 自研核心执行循环、静态前缀上下文压缩引擎、多 Agent 有界并发调度、进程级断点续跑与 7 层 Docker 隔离沙箱，解决遥测日志超窗、多路排查状态冲突及进程异常导致的重复变更问题。

## 核心特性

- **静态前缀上下文引擎与按需分页**：通过 `StaticFirstCompactor` 保持静态前缀结构以稳定复用服务端 Prompt Cache；大体积遥测结果落盘返回紧凑句柄，由 Agent 通过 `read_handle` 按关键词与偏移分页读取；内置两阶段预算预留与硬熔断（`TaskBudget`）。
- **多 Agent 隔离并发取证与乐观锁仲裁**：采用“协调器 + 指标 / 日志 / 调用链三路专职子 Agent”协作架构，各子路独立上下文通过 `asyncio.Queue` 与信号量有界并发取证；协调器基于 SQLite 乐观版本锁合并证据并在分歧时触发串行复核。
- **进程级断点续跑与跨服务幂等**：基于 SQLite 租约与异步心跳（`Lease` / `holding`）防止多实例并发抢占；结合事件回放（`ReplayState`）与跨服务两阶段幂等回执校验（`ActionReceipt`），支持进程异常中断后自动续跑并避免重复恢复。
- **7 层 Docker 只读断网沙箱与分级审批**：`DockerSandbox` 强制执行 `read_only`、`network_mode=none`、`cap_drop=ALL`、`no-new-privileges`、非特权用户（`65534:65534`）、`pids_limit=32` 及内存/CPU 配额限制，超时后强制回收容器杜绝残留；配合 `PolicyGuard` 分级鉴权与人工审批实现受控自愈。
- **OpenTelemetry 三层追踪与事件账本**：内置 `OTelTracer` 贯通 Run / Agent / Tool 三层 Span 轨迹，并与 SQLite WAL 事件及费用账本对齐，支持端到端链路回放与排障定位。

## 系统架构

![三路遥测取证、证据合并、审批恢复与 SQLite WAL 回放](src/incident_harness/architecture.png)

## 快速开始

### 1. 环境准备

要求 **Python 3.11+**（如需运行隔离沙箱与本地微服务集群，需安装 **Docker**），推荐使用 [`uv`](https://docs.astral.sh/uv/) 管理环境：

```bash
git clone https://github.com/LinYu022/IncidentHarness.git
cd IncidentHarness
uv sync --no-dev
```

配置兼容 OpenAI 协议的模型 API Key：

```bash
export DEEPSEEK_API_KEY="your-api-key"
```

### 2. 启动本地微服务集群与构建沙箱镜像（可选）

```bash
cd target_cluster
docker compose build
docker compose up -d
```

该命令将拉起 `inventory`、`order`、`gateway` 三个受限微服务容器，并构建 `DockerSandbox` 使用的基础镜像 `incident-harness-target:chunk5`。

### 3. 调用核心运行时示例

```python
import asyncio
import os
from decimal import Decimal
from pathlib import Path
from openai import AsyncOpenAI

from incident_harness.config import BudgetLimits, DeepSeekConfig, Pricing
from incident_harness.core.compaction import StaticFirstCompactor
from incident_harness.core.loop import AgentLoop
from incident_harness.plugins.deepseek_model import DeepSeekModelBackend
from incident_harness.plugins.sqlite_store import SQLiteEventStore
from incident_harness.tools.telemetry import Telemetry, V1_TOOLS

async def main() -> None:
    store = SQLiteEventStore(Path("./harness.sqlite"))
    model = DeepSeekModelBackend(
        DeepSeekConfig(
            model="deepseek-flash",
            context_window=65536,
            max_tokens=1024,
            pricing=Pricing(hit=Decimal("0.04"), miss=Decimal("2"), output=Decimal("8")),
            disable_thinking=True,
        ),
        AsyncOpenAI(api_key=os.environ["DEEPSEEK_API_KEY"]),
    )
    telemetry = Telemetry(folder=Path("./case_data"), onset=0, handles=True)
    loop = AgentLoop(
        store=store,
        model=model,
        execute_tool=telemetry.execute,
        compactor=StaticFirstCompactor(),
    )
    run = await loop.start(
        run_id="inc-001",
        task_id="demo-incident",
        messages=[
            {"role": "system", "content": "You are an SRE root-cause diagnosis agent."},
            {"role": "user", "content": "Investigate the telemetry and identify the root cause."},
        ],
        limits=BudgetLimits(max_steps=8, max_cny=Decimal("0.50")),
        tools=V1_TOOLS,
    )
    print(run.status, run.step_count, run.budget_spent_cny)

asyncio.run(main())
```
