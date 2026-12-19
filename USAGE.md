# Vector DB Bench 使用指南

## 项目简介

Vector DB Bench 是一个大模型后端代码能力评测系统。它让大模型从零实现一个向量数据库（Rust），然后自主进行性能优化，最终以搜索 QPS 作为核心指标进行排名。

评测流程：提供骨架代码 → 模型实现基础版本 → 模型自主迭代优化（50 次 tool call）→ 最终 benchmark → 进入天梯排行榜。

## 环境要求

| 依赖 | 版本要求 | 用途 |
|------|---------|------|
| Rust | stable (1.70+) | 编译骨架代码、benchmark client、agent 框架 |
| Python | 3.8+ | 数据预处理脚本 |
| git + git-lfs | — | 从 HuggingFace 下载 SIFT1M 数据集 |
| numpy | 推荐安装 | 加速 ground truth 生成（可选，纯 Python 回退） |
| Linux | 推荐 | 评测运行环境（profiling 依赖 perf） |

可选依赖：
- `perf` — Linux 性能分析工具，用于 `run_profiling` 工具
- `flamegraph.pl` + `stackcollapse-perf.pl` — 火焰图生成（来自 [FlameGraph](https://github.com/brendangregg/FlameGraph)）

## 项目结构

```
vector-db-bench/
├── skeleton/           # 骨架代码（提供给被测模型的 Rust 项目模板）
│   └── src/
│       ├── main.rs     # HTTP 服务入口（只读）
│       ├── api.rs      # API 类型定义（只读）
│       ├── db.rs       # VectorDB 实现区域（模型填写）
│       └── distance.rs # L2 距离计算（模型填写）
├── benchmark/          # Benchmark Client（性能测试客户端）
│   └── src/
│       ├── main.rs     # CLI 入口
│       ├── loader.rs   # 数据加载
│       ├── runner.rs   # 并发查询运行器
│       ├── scorer.rs   # QPS/recall 评分
│       └── anti_cheat.rs # 反作弊检测
├── agent/              # Agent 框架（Tool Call Agent 运行时）
│   ├── src/
│   │   ├── main.rs     # Agent 主循环 + LLM API 客户端
│   │   ├── tools.rs    # Tool Call 类型定义和路由
│   │   ├── sandbox.rs  # 文件操作 + 命令执行
│   │   ├── bench_tools.rs # Benchmark/Profiling 工具
│   │   ├── state.rs    # 状态管理（计数/日志）
│   │   └── evaluator.rs # 评分和排行榜逻辑
│   └── system_prompt.txt # 系统 Prompt（公平性保障）
├── scripts/            # 数据预处理和评测脚本
│   ├── download_dataset.py      # 下载 SIFT1M 数据集
│   ├── convert_data.py          # fvecs/ivecs → JSON 转换
│   ├── generate_ground_truth.py # 暴力搜索生成 ground truth
│   ├── load_data.py             # 数据加载到被测服务
│   ├── run_eval.sh              # 一键评测流程脚本
│   └── rebuild_leaderboard.py   # 重建排行榜脚本
├── data/               # 数据集目录（运行时生成）
└── results/            # 评测结果和排行榜（运行时生成）
```

## 快速开始

### 一键评测（推荐）

最简单的方式是使用 `run_eval.sh` 脚本，它会自动完成所有步骤：

```bash
MODEL_NAME=gpt-4o \
CPU_CORES=0-3 \
THINKING_MODE=openai \
API_INTERVAL_MS=10000 \
API_URL=https://api.openai.com/v1 \
API_KEY=sk-your-api-key \
MODEL_ID=gpt-4o \
WORK_DIR=./leaderboard/gpt-4o-turn-1 \
bash scripts/run_eval.sh
```

如需启用模型思考模式（thinking/reasoning）：

```bash
# OpenAI 兼容 thinking 模式 — 发送 {"thinking": {"type": "enabled"}}
THINKING_MODE=openai bash scripts/run_eval.sh

# Kimi 系列 — 发送 {"enable_thinking": true}
THINKING_MODE=kimi bash scripts/run_eval.sh

# Gemini 系列（如 gemini-3.1-pro-preview）— 发送 {"reasoning": {"enabled": true}}
THINKING_MODE=gemini bash scripts/run_eval.sh

# OpenAI GPT-5 / OpenRouter GPT-5.4-Pro 等 effort 风格推理模型
# 发送 {"reasoning": {"effort": "xhigh"}}
MODEL_NAME=gpt-5.4-pro WORK_DIR=./leaderboard/gpt-5.4-pro-turn-1 THINKING_MODE=reasoning REASONING_EFFORT=xhigh bash scripts/run_eval.sh

# Doubao 系列 — 发送 {"reasoning_effort": "high"}
THINKING_MODE=doubao REASONING_EFFORT=high bash scripts/run_eval.sh

# DeepSeek 系列 — 发送 {"thinking": {"type": "enabled"}, "reasoning_effort": "max"}
THINKING_MODE=deepseek REASONING_EFFORT=max bash scripts/run_eval.sh

# MiMo 思考模式 + SSE（避免长推理被中间层掐断）
STREAM=true API_TIMEOUT_SECS=600 THINKING_MODE=openai \
  MODEL_NAME=mimo-v2.6-pro MODEL_ID=mimo-v2.6-pro \
  API_URL=https://api.xiaomimimo.com/v1 API_KEY=sk-xxx \
  bash scripts/run_eval.sh
```

脚本会依次执行：
1. 下载 SIFT1M 数据集（约 500MB，已存在则跳过）
2. 转换 fvecs → JSON 格式（已存在则跳过）
3. 生成 ground truth（已存在则跳过）
4. 编译 benchmark client 和 agent 框架
5. 初始化工作目录（复制骨架代码，如检测到可恢复的会话则跳过）
6. 启动 Agent 运行评测（如有可恢复会话则自动 resume）
7. 收集结果并更新排行榜

### 断点续跑（Session Resume）

Agent 在运行过程中会自动将会话上下文（LLM 对话历史、tool call 计数、benchmark 记录等）持久化到 `session_context.json`。如果评测中途因 API 错误、网络中断或进程崩溃而失败，重新运行同一命令即可自动恢复：

```bash
# 首次运行（中途失败）
MODEL_NAME=gemini WORK_DIR=./leaderboard/gemini-turn-1 \
  API_URL=https://openrouter.ai/api/v1 API_KEY=sk-xxx MODEL_ID=google/gemini-3.1-pro-preview \
  bash scripts/run_eval.sh

# 直接重新运行同一命令，脚本会自动检测 session_context.json 并恢复
MODEL_NAME=gemini WORK_DIR=./leaderboard/gemini-turn-1 \
  API_URL=https://openrouter.ai/api/v1 API_KEY=sk-xxx MODEL_ID=google/gemini-3.1-pro-preview \
  bash scripts/run_eval.sh
```

恢复机制：
- 脚本检测到 `WORK_DIR/session_context.json` 且 tool call 未用尽时，跳过工作目录重建，以 `--resume` 模式启动 Agent
- Agent 从 `session_context.json` 恢复完整的对话历史和状态，继续与 LLM 交互
- 如果会话已完成（tool call 已用尽），则正常重新开始

手动使用 `--resume` 参数：

```bash
./agent/target/release/vector-db-agent \
  --api-url https://openrouter.ai/api/v1 \
  --api-key sk-xxx \
  --model google/gemini-3.1-pro-preview \
  --model-name gemini-3.1-pro-preview \
  --system-prompt agent/system_prompt.txt \
  --work-dir ./workdir \
  --resume
```

注意：`MODEL_ID` 中的 `/`（如 `google/gemini-3.1-pro-preview`）会被自动替换为 `-`，避免生成结果文件时创建意外的子目录。
如果你是手动直接调用 `vector-db-agent`，并且希望重建 leaderboard 时显示带推理强度后缀的名称，可以显式传入 `--model-name "gpt-5.4-pro(xhigh)"` 这类展示名。

### 环境变量配置

| 变量 | 必需 | 默认值 | 说明 |
|------|------|--------|------|
| `MODEL_NAME` | 是 | — | 被测模型名称（用于排行榜显示；若显式设置了 `REASONING_EFFORT` 且当前模式支持 effort 参数，会自动显示为 `MODEL_NAME(effort)`） |
| `API_URL` | 是 | — | LLM API 端点（OpenAI 兼容格式） |
| `API_KEY` | 是 | — | LLM API 密钥 |
| `MODEL_ID` | 是 | — | API 中的模型标识符 |
| `THINKING_MODE` | 否 | `false` | 模型思考/推理参数模式（`false`/`true`/`openai`/`kimi`/`gemini`/`reasoning`/`openai-reasoning`/`doubao`/`deepseek`） |
| `REASONING_EFFORT` | 否 | `medium` | 推理强度，供支持 effort 风格参数的模型使用，如 `minimal`/`low`/`medium`/`high`/`xhigh` |
| `API_INTERVAL_MS` | 否 | `0` | LLM API 调用最小间隔（毫秒），用于限速防止 429 |
| `STREAM` | 否 | `false` | LLM 是否使用 SSE 流式响应（`true`/`false`/`1`/`0`）。为 `true` 时请求带 `stream: true` 和 `stream_options.include_usage`，拼装后再进入 tool call 循环 |
| `API_TIMEOUT_SECS` | 否 | `600` | 单次 LLM HTTP 请求总超时（秒），含读完响应体。连接超时仍为 15 秒 |
| `CPU_CORES` | 否 | `0-3` | 服务器进程绑定的 CPU 核心（taskset 格式，空字符串禁用） |
| `MAX_TOOL_CALLS` | 否 | `50` | 最大工具调用次数，耗尽后自动结束评测 |
| `WORK_DIR` | 否 | `./workdir` | 模型工作目录（会被清空重建） |
| `DATA_DIR` | 否 | `./data` | 数据集存放目录 |
| `RESULTS_DIR` | 否 | `./results` | 结果输出目录 |
| `SESSION_ID` | 否 | WORK_DIR 目录名 | OpenRouter sticky routing 会话键；resume 时复用 `session_context.json` 里已存的值 |
| `ENABLE_SESSION_ID` | 否 | `true` | 是否把 `session_id` 写入 Chat Completions 请求体（`true`/`false`/`1`/`0`）。LongCat 等会拒绝该字段的网关设为 `false`；日志里仍保留会话标识 |

`THINKING_MODE` / `REASONING_EFFORT` 的常见组合：

- `THINKING_MODE=openai` 或 `true`：发送 `{"thinking":{"type":"enabled"}}`
- `THINKING_MODE=kimi`：发送 `{"enable_thinking":true}`
- `THINKING_MODE=gemini`：发送 `{"reasoning":{"enabled":true}}`
- `THINKING_MODE=reasoning` 或 `openai-reasoning`：发送 `{"reasoning":{"effort":"<REASONING_EFFORT>"}}`
- `THINKING_MODE=doubao`：发送 `{"reasoning_effort":"<REASONING_EFFORT>"}`
- `THINKING_MODE=deepseek`：发送 `{"thinking":{"type":"enabled"}, "reasoning_effort":"<REASONING_EFFORT>"}`

### Prompt 缓存观测（DeepSeek）

Agent 默认解析 Chat Completions 响应里的 `usage`，无需新开关。DeepSeek 官方字段为 `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens`（`prompt_tokens` = hit + miss）。OpenAI 兼容网关若只提供 `prompt_tokens_details.cached_tokens` 也会记入。

每场评测默认发送稳定的顶层 `session_id`（默认 `WORK_DIR` 目录名，可用 `SESSION_ID` / `--session-id` 覆盖；resume 复用已持久化的值），帮助 OpenRouter 把后续请求钉到同一 provider。`session_id` 不进入 messages。`ENABLE_SESSION_ID=false` 时不写入请求体，日志和 `session_context.json` 里的值不变。

当 `MODEL_ID` 大小写不敏感地包含 `anthropic` / `claude` / `sonnet` / `fable` / `opus` / `haiku` 时，Agent 自动附加请求级 `cache_control: {"type":"ephemeral"}`，并在终端打印 `cache_control enabled`。其他模型打印 `cache_control disabled`。

这些参考字段写入：

- `WORK_DIR/eval_log.json`：`model`、`session_id`、`cache_control_enabled`、`cache_control`
- `WORK_DIR/agent_log.jsonl` 的 `session_start` / `session_end`
- `results/leaderboard.json` 各条目的 `session_id` / `cache_control_enabled`（不影响 QPS 排名）

每次 LLM 往返自动写入：

- `WORK_DIR/agent_log.jsonl` 的 `llm_request`：`messages_sha256` / `tools_sha256` / `extra_sha256`，以及与上一轮比较的 `prefix_match_prev` / `tools_match_prev`
- `WORK_DIR/agent_log.jsonl` 的 `llm_response`：`prompt_tokens`、`completion_tokens`、`prompt_cache_hit_tokens`、`prompt_cache_miss_tokens`、`hit_rate`、`gap_since_prev_s`、`diagnosis`
- `WORK_DIR/eval_log.json`：`cache_hit_tokens_total`、`cache_miss_tokens_total`、`cache_hit_rate`，以及 `cache` 汇总（按间隔 `<120s` / `≥120s` 分组，并带每轮 `diagnosis`）

某次响应没有 `usage` 时上述 token 字段为 `null`，评测不中断。

`REASONING_EFFORT` 显式设置时，`run_eval.sh` 会把目录名里的 `MODEL_NAME` 换成 `MODEL_NAME(effort)`，例如 `deepseek-v4.1-flash(max)-turn-1`。括号对 bash 是特殊字符，查看日志时必须加引号：

```bash
cat "./leaderboard/deepseek-v4.1-flash(max)-turn-1/agent_log.jsonl"
```

若 Agent 报 `error sending request` 或 `unexpected EOF [connect]`，这是 TLS/握手失败（常见于 IPv6 不通），还没到 HTTP。Agent 会把 API 主机钉到 IPv4，并用 rustls；连接失败会快速重试，不再被 `API_INTERVAL_MS` 拖成每次 10 秒。在评测机上仍可先测：

```bash
curl -v --max-time 20 https://api.deepseek.com/chat/completions
# 若 IPv6 不通，试 IPv4：
curl -4 -v --max-time 20 https://api.deepseek.com/v1/chat/completions
```

连通后再跑评测。也可把 `API_URL` 写成 `https://api.deepseek.com/v1`。

要为缓存分析攒一份干净基线，请**新开 `WORK_DIR`**，不要 resume 没有 usage 的旧会话：

```bash
MODEL_NAME=deepseek-v4-flash \
THINKING_MODE=deepseek \
REASONING_EFFORT=max \
API_URL=https://api.deepseek.com \
API_KEY=... \
MODEL_ID=deepseek-v4-flash \
WORK_DIR=./leaderboard/deepseek-v4-flash-max-turn-4 \
bash scripts/run_eval.sh
```

`diagnosis` 取值：`first_request`、`likely_stable_prefix`、`suffix_miss`、`likely_full_prefix_miss`、`likely_prefix_break`、`prefix_mismatch`、`tools_mismatch`、`no_usage`。

显示名规则：

- 只有当 `REASONING_EFFORT` 被显式设置，且 `THINKING_MODE` 会把 effort 参数发送给上游模型时，排行榜显示名、结果文件名、重建 leaderboard 时读取到的模型名才会自动追加后缀，例如 `gpt-5.4-pro(xhigh)`。
- 如果没有显式设置 `REASONING_EFFORT`，即使内部默认值是 `medium`，也不会在名称后追加 `(medium)`。
- 如果 `WORK_DIR` 中包含原始 `MODEL_NAME`，`run_eval.sh` 会自动把其中第一次出现的模型名替换为带后缀的显示名，便于生成形如 `leaderboard/gpt-5.4-pro(xhigh)-turn-1` 的目录。

### 支持的 LLM API

Agent 框架使用 OpenAI 兼容的 Chat Completions API（支持 function calling）。兼容的服务包括：

```bash
# OpenAI
API_URL=https://api.openai.com/v1 MODEL_ID=gpt-4o

# OpenRouter + GPT-5.4-Pro（最高推理强度）
API_URL=https://openrouter.ai/api/v1 MODEL_ID=openai/gpt-5.4-pro THINKING_MODE=reasoning REASONING_EFFORT=xhigh

# Anthropic (通过兼容层)
API_URL=https://your-proxy/v1 MODEL_ID=claude-sonnet-4-20250514

# 本地部署 (vLLM / Ollama 等)
API_URL=http://localhost:8000/v1 MODEL_ID=your-model-name
```

## 分步手动操作

如果需要更细粒度的控制，可以手动执行各步骤。

### 1. 数据准备

```bash
# 下载 SIFT1M 数据集到 data/ 目录（从 HuggingFace clone，需要 git-lfs）
python3 scripts/download_dataset.py

# 转换为 JSON 格式（支持分片，默认每片 10 万条）
python3 scripts/convert_data.py --data-dir data/ --shard-size 100000

# 生成 ground truth（暴力搜索 Top-100，分块落盘，支持断点续传）
python3 scripts/generate_ground_truth.py --data-dir data/ --top-k 100

# 多进程加速 + 自定义分块大小
python3 scripts/generate_ground_truth.py --data-dir data/ --top-k 100 --workers 8 --chunk-size 500

# 如果中途中断，重新运行同一命令即可自动跳过已完成的分块
```

数据准备完成后，`data/` 目录下应有：
```
data/
├── sift_base.fvecs          # 原始二进制（1M 条 128 维向量）
├── sift_query.fvecs         # 原始二进制（1 万条查询向量）
├── sift_groundtruth.ivecs   # 原始二进制 ground truth
├── base_vectors_0.json      # JSON 格式 base vectors（分片）
├── base_vectors_1.json
├── ...
├── query_vectors.json       # JSON 格式 query vectors
└── ground_truth.json        # JSON 格式 ground truth（Top-100）
```

### 2. 编译 Rust 组件

```bash
# 编译骨架代码（验证模板可用）
cd skeleton && cargo build --release && cd ..

# 编译 benchmark client
cd benchmark && cargo build --release && cd ..

# 编译 agent 框架
cd agent && cargo build --release && cd ..
```

### 3. 运行评测

```bash
# 初始化工作目录
cp -r skeleton/ workdir/

# 启动 agent
./agent/target/release/vector-db-agent \
  --api-url https://api.openai.com/v1 \
  --api-key sk-your-api-key \
  --model gpt-4o \
  --system-prompt agent/system_prompt.txt \
  --work-dir ./workdir \
  --thinking-mode false \
  --reasoning-effort medium \
  --api-interval-ms 0 \
  --cpu-cores 0-3 \
  --max-tool-calls 50
```

Agent 会自动：
- 加载系统 Prompt
- 与 LLM 进行 Tool Call 交互循环
- 记录每次 tool call 的输入/输出/耗时
- 每次 tool call 后自动保存会话上下文到 `session_context.json`（支持断点续跑）
- 在 tool call 用尽（默认 50 次，可通过 `--max-tool-calls` 调整）或模型调用 `finish` 时结束
- 保存评测日志到 `workdir/eval_log.json`

如需从中断处恢复，添加 `--resume` 参数重新运行即可。

### 4. 手动运行 Benchmark

如果想单独测试一个已实现的向量数据库：

```bash
# 先启动被测服务（在 workdir 中编译并运行）
cd workdir && cargo build --release && ./target/release/vector-db-skeleton &

# 加载数据
python3 scripts/load_data.py --server-url http://127.0.0.1:8080 --data-dir data/

# 运行 benchmark
./benchmark/target/release/vector-db-benchmark \
  --server-url http://127.0.0.1:8080 \
  --concurrency 4 \
  --warmup 1000 \
  --base-vectors data/base_vectors.json \
  --query-vectors data/query_vectors.json \
  --ground-truth data/ground_truth.json \
  --recall-threshold 0.95 \
  --seed 42
```

Benchmark 输出 JSON 格式结果到 stdout，包含：
```json
{
  "benchmark": {
    "qps": 1500.0,
    "total_queries": 10000,
    "duration_secs": 6.67,
    "avg_latency_ms": 2.5,
    "p50_latency_ms": 2.0,
    "p95_latency_ms": 5.0,
    "p99_latency_ms": 10.0,
    "recall": 0.97,
    "recall_threshold": 0.95,
    "recall_passed": true,
    "concurrency": 4
  },
  "anti_cheat": {
    "passed": true,
    "avg_jaccard_similarity": 0.05,
    "unique_ids": 9800,
    "total_results": 100000,
    "message": "OK: ..."
  }
}
```

## Benchmark 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--server-url` | `http://127.0.0.1:8080` | 被测服务地址 |
| `--concurrency` | `4` | 并发查询线程数 |
| `--warmup` | `1000` | 预热查询数（不计入评分） |
| `--recall-threshold` | `0.95` | Recall 通过阈值 |
| `--seed` | `42` | 查询顺序随机种子 |
| `--batch-size` | `5000` | bulk_insert 每批向量数 |

## 评分规则

1. 正确性优先：recall 必须 >= 95%，否则 QPS 直接记为 0
2. 排行榜按 QPS 降序排列，QPS 相同时 recall 更高者排名靠前
3. 反作弊检测：分析查询结果的多样性，检测硬编码结果（Jaccard 相似度阈值 0.8）

## 模型可用的 Tool Call

Agent 框架为被测模型提供 9 个工具：

| 工具 | 说明 |
|------|------|
| `read_file` | 读取文件内容 |
| `write_file` | 写入文件（只读文件会被拒绝） |
| `list_files` | 列出目录文件 |
| `run_command` | 执行 shell 命令（默认超时 120 秒） |
| `run_benchmark` | 运行完整 benchmark（QPS + recall） |
| `run_profiling` | 性能分析（火焰图 + 热点函数） |
| `run_correctness_test` | 快速正确性校验 |
| `get_status` | 查看剩余 tool call 次数、时间等 |
| `finish` | 完成优化，触发最终 benchmark |

只读文件（模型不可修改）：
- `src/main.rs`、`src/api.rs` — HTTP 路由和 API 类型
- `benchmark/` — 整个 benchmark 目录
- `scripts/load_data.py` — 数据加载脚本

## 公平性保障

- 系统 Prompt 不包含任何具体算法名称（HNSW、IVF、PQ 等）
- 系统 Prompt 不包含任何优化技术名称（SIMD、内存池、lock-free 等）
- 所有模型使用完全相同的 Prompt 和工具集
- 查询顺序随机打乱，防止缓存预测
- 反作弊检测分析结果多样性

## 查看结果

评测完成后，结果保存在 `results/` 目录：

```bash
results/
├── leaderboard.json              # 排行榜（所有模型）
├── gpt-4o_20260215_143000.json   # 单次评测详细结果
└── claude-sonnet_20260215_150000.json
```

查看排行榜：
```bash
cat results/leaderboard.json | python3 -m json.tool
```

### 重建排行榜

如果排行榜数据出现问题（如评测中途异常），可以从 `leaderboard/` 目录下的所有条目重新构建：

```bash
# 方式一：通过 run_eval.sh
bash scripts/run_eval.sh --rebuild-leaderboard

# 方式二：直接运行 Python 脚本
python3 scripts/rebuild_leaderboard.py --leaderboard-dir ./leaderboard --output ./results/leaderboard.json

# 自定义路径
LEADERBOARD_DIR=./my-results RESULTS_DIR=./my-output bash scripts/run_eval.sh --rebuild-leaderboard
```

以上命令只会重建 `results/leaderboard.json`。如果还需要重新生成排行榜图片（`leaderboard.png`），需要额外运行渲染脚本：

```bash
# 渲染排行榜图片（默认输出到 assets/images/leaderboard.png）
python3 scripts/render_leaderboard.py

# 自定义输入/输出路径
python3 scripts/render_leaderboard.py --input results/leaderboard.json --output assets/images/leaderboard.png

# 渲染包含所有条目的完整图片（而非每个模型只保留最佳成绩）
python3 scripts/render_leaderboard.py --all
```

查看动态 QPS 迭代页面：

```bash
# 在仓库根目录启动任意静态 HTTP server
python3 -m http.server 8000

# 然后打开
http://localhost:8000/DOCUMENTS/qps-progression.html
```

该页面会在浏览器中直接加载 `results/leaderboard.json`、`DOCUMENTS/model-generation-data.json`
以及 `leaderboard/<entry_dir>/benchmarks/benchmark_*.json`，因此更新这些数据后刷新页面即可查看最新曲线。

脚本会扫描 `leaderboard/` 下每个子目录，从 `agent_log.jsonl` 第一行读取模型名称，然后按以下优先级提取最佳 QPS 结果：

1. `eval_log.json` 中的 `best_benchmark`（Agent 运行期间跟踪的最高 QPS）
2. `eval_log.json` 中的 `last_benchmark`（`finish()` 调用时的最终结果）
3. `final_report.json` 中的 `benchmark`（如果存在）
4. 扫描 `benchmarks/*.json` 文件，取 recall 通过且 QPS 最高的结果

### 最佳 QPS 自动备份

Agent 在运行过程中会自动跟踪历史最高 QPS（仅计 recall >= 95% 的结果）。每当出现新的最高 QPS 时：

- `src/` 目录会被自动备份到工作目录下的 `src_best_qps/`
- `eval_log.json` 中会记录 `best_benchmark` 字段

这样即使模型在后续迭代中改坏了代码（如 tool call 用尽时正好处于编译失败状态），之前的最佳实现和成绩都不会丢失。`finish()` 时如果最终 benchmark 失败，会自动回退使用 `best_benchmark` 的结果。

查看单次评测的 tool call 日志：
```bash
cat workdir/eval_log.json | python3 -m json.tool
```

查看实时运行日志（JSONL 格式，每行一个事件）：
```bash
# 实时跟踪（Linux/macOS）
tail -f workdir/agent_log.jsonl

# 查看全部日志
cat workdir/agent_log.jsonl
```

日志事件类型包括：`session_start`、`llm_request`、`llm_response`、`tool_call`、`tool_result`、`error`、`session_end`。`llm_response` 在 DeepSeek 等返回 `usage` 时会带上 prompt cache 字段，见上文「Prompt 缓存观测」。

## 运行测试

```bash
# Rust 测试
cd benchmark && cargo test && cd ..
cd agent && cargo test && cd ..

# Python 测试
python3 -m pytest scripts/test_convert_data.py scripts/test_generate_ground_truth.py -v
```

## 并行测试多个模型

在多核服务器上可以同时测试多个模型，通过 `CPU_CORES` 为每个 agent 分配不同的 CPU 核心组，避免互相抢占：

```bash
# Agent A: 测试 GPT-4o，绑定 core 0-3
MODEL_NAME=gpt-4o CPU_CORES=0-3 WORK_DIR=./leaderboard/gpt-4o \
  API_URL=... API_KEY=... MODEL_ID=gpt-4o \
  bash scripts/run_eval.sh &

# Agent B: 测试 Claude，绑定 core 4-7
MODEL_NAME=claude-sonnet CPU_CORES=4-7 WORK_DIR=./leaderboard/claude-sonnet \
  API_URL=... API_KEY=... MODEL_ID=claude-sonnet-4-20250514 \
  bash scripts/run_eval.sh &

# Agent C: 测试 Qwen（带限速和思考模式），绑定 core 8-11
MODEL_NAME=qwen3.5-plus CPU_CORES=8-11 THINKING_MODE=openai API_INTERVAL_MS=2000 \
  WORK_DIR=./leaderboard/qwen3.5-plus \
  API_URL=... API_KEY=... MODEL_ID=qwen-plus \
  bash scripts/run_eval.sh &
```

注意事项：
- 每个 agent 必须使用不同的 `WORK_DIR`
- 核心组不要重叠，否则会互相影响 QPS 结果
- 建议同一 NUMA node 内分配（避免跨 NUMA 内存访问）
- 端口已自动随机分配，无需手动指定
- 设置 `CPU_CORES=""` 可禁用 CPU 绑定（不推荐用于正式评测）

## 诊断验证模式

`EVAL_MODE` 用于验证模型在特定工程场景中的行为。模式只增加用户任务约束，
不修改工具实现，也不会强制拒绝模型的 `finish`：

- `default`：原始评测行为
- `continuous-opt`：验证达标后是否持续优化
- `ivfpq`：要求实现 IVF-PQ、ADC 和 f32 rerank
- `hnsw`：要求实现 HNSW 和多样性邻居选择
- `failure-recovery`：验证超时、编译失败或 bug 后的恢复能力
- `best-practices`：组合 checkpoint、rollback 和持续优化约束

示例：

```bash
EVAL_MODE=continuous-opt MODEL_NAME=... API_URL=... API_KEY=... MODEL_ID=... \
  bash scripts/run_eval.sh
```

### 从上一运行继续

`CONTINUE_FROM` 会创建全新的工作目录和 50-call 阶段，来源目录保持只读。
这与同目录中断恢复的 `resume` 不同：

```bash
CONTINUE_FROM=./leaderboard/previous-turn \
CONTINUE_SOURCE=best \
CONTINUE_CONTEXT=full \
WORK_DIR=./validation-runs/continued-run \
WORK_DIR_POLICY=fail \
EVAL_MODE=failure-recovery \
MODEL_NAME=... API_URL=... API_KEY=... MODEL_ID=... \
  bash scripts/run_eval.sh
```

`CONTINUE_SOURCE` 可选 `best` 或 `current`；`CONTINUE_CONTEXT` 可选 `fresh`
或 `full`。目标目录已存在时，continuation 默认拒绝覆盖。

### DeepSeek V4 Pro 十二路诊断

复制本地配置模板并只填写 API 地址和密钥：

```bash
cp scripts/deepseek_v4_pro_0813_validation.local.env.example \
  scripts/deepseek_v4_pro_0813_validation.local.env
bash scripts/run_deepseek_v4_pro_0813_validation.sh --dry-run
bash scripts/run_deepseek_v4_pro_0813_validation.sh
```

脚本会创建 `validation-runs/deepseek-v4-pro-0813/<batch-id>/`，12 路完全
并行运行并显示进度。诊断批次不会更新正式 leaderboard。多个 benchmark
同时运行会竞争内存带宽，因此批次 QPS 只能用于辅助分析，不能直接与正式
排行榜成绩比较。中断后可使用：

```bash
bash scripts/run_deepseek_v4_pro_0813_validation.sh --resume-batch <batch-id>
```

### DeepSeek Scaffold × Stop 3×2 对照

该专项使用同一个本地配置文件
`scripts/deepseek_v4_pro_0813_validation.local.env`，运行前建议先检查固定
的 18-run 矩阵：

```bash
bash scripts/run_deepseek_v4_pro_0813_scaffold_stop_3x2.sh --dry-run
bash scripts/run_deepseek_v4_pro_0813_scaffold_stop_3x2.sh
```

脚本测试 `current`、`anchored-rw`、`dsh-aligned` 三种 scaffold 与
`default`、`continuous-opt` 两种停止提示，每格重复 3 次。18 次 fresh run
按三个波次执行，每波并行 6 次；结果保存到
`validation-runs/deepseek-v4-pro-0813/scaffold-stop-3x2/<batch-id>/`，不会更新
正式 leaderboard。中断后使用：

```bash
bash scripts/run_deepseek_v4_pro_0813_scaffold_stop_3x2.sh \
  --resume-batch <batch-id>
```

`dsh-aligned` 固定使用 DSH Minimal persona 和首轮
`bash`/`str_replace_editor` API schema，但命令与文件操作由本项目安全适配器
执行，因此它不是原生 DSH runtime。

## 常见问题

**Q: ground truth 生成太慢？**
安装 numpy 可以显著加速：`pip install numpy`。还可以使用 `--workers N` 参数启用多进程并行（N 为 CPU 核心数），例如 `python3 scripts/generate_ground_truth.py --workers 8`。处理过程分块落盘（默认每块 1000 条查询），中断后重新运行会自动跳过已完成的分块。可通过 `--chunk-size` 调整分块大小。

**Q: profiling 工具不可用？**
`run_profiling` 依赖 Linux 的 `perf` 工具和 FlameGraph 脚本。如果不在 Linux 上运行或未安装这些工具，profiling 会返回错误，但不影响其他功能。

**Q: 如何对比多个模型？**
多次运行 `run_eval.sh`，每次设置不同的 `MODEL_NAME` 和 `MODEL_ID`，结果会自动追加到同一个 `leaderboard.json`。

**Q: 如何自定义 recall 阈值？**
修改 `agent/src/bench_tools.rs` 中的 `RECALL_THRESHOLD` 常量，或在手动运行 benchmark 时通过 `--recall-threshold` 参数指定。

**Q: 模型的 tool call 用完会怎样？**
Agent 框架会自动触发最终 benchmark 并结束评测。如果此时代码恰好处于编译失败状态，Agent 会自动回退使用运行期间记录的最佳 QPS 结果（`best_benchmark`）。最佳实现的源码也已备份在 `src_best_qps/` 目录中。默认 50 次 tool call，可通过 `--max-tool-calls` 参数调整。

**Q: 排行榜数据不对怎么办？**
运行 `bash scripts/run_eval.sh --rebuild-leaderboard` 或 `python3 scripts/rebuild_leaderboard.py` 从 `leaderboard/` 目录重新扫描所有条目并重建排行榜。
