# 豆包 Reasoning Effort 使用指南

## 概述

现在支持豆包模型的 `reasoning_effort` 参数，可以控制模型的推理深度。

## 使用方法

### 命令行参数

添加了两个新参数：

1. `--thinking-mode doubao` - 启用豆包的推理模式
2. `--reasoning-effort <level>` - 设置推理强度（可选值：`low`, `medium`, `high`，默认：`medium`）

### 示例命令

```bash
# 使用 medium 推理强度（默认）
MODEL_NAME=doubao-seed-2-0-pro-260215 \
TURN=1 \
CPU_CORES=10-13 \
THINKING_MODE=doubao \
API_INTERVAL_MS=10000 \
WORK_DIR=./leaderboard/doubao-seed-2-0-pro-260215-turn-1 \
DATA_DIR=./data \
API_URL=https://ark.cn-beijing.volces.com/api/v3 \
API_KEY=your-api-key \
MODEL_ID=doubao-seed-2-0-pro-260215 \
REASONING_EFFORT=medium \
bash scripts/run_eval.sh

# 使用 high 推理强度
MODEL_NAME=doubao-seed-2-0-pro-260215 \
TURN=1 \
CPU_CORES=10-13 \
THINKING_MODE=doubao \
API_INTERVAL_MS=10000 \
WORK_DIR=./leaderboard/doubao-seed-2-0-pro-260215-turn-1 \
DATA_DIR=./data \
API_URL=https://ark.cn-beijing.volces.com/api/v3 \
API_KEY=your-api-key \
MODEL_ID=doubao-seed-2-0-pro-260215 \
REASONING_EFFORT=high \
bash scripts/run_eval.sh

# 使用 low 推理强度
MODEL_NAME=doubao-seed-2-0-pro-260215 \
TURN=1 \
CPU_CORES=10-13 \
THINKING_MODE=doubao \
API_INTERVAL_MS=10000 \
WORK_DIR=./leaderboard/doubao-seed-2-0-pro-260215-turn-1 \
DATA_DIR=./data \
API_URL=https://ark.cn-beijing.volces.com/api/v3 \
API_KEY=your-api-key \
MODEL_ID=doubao-seed-2-0-pro-260215 \
REASONING_EFFORT=low \
bash scripts/run_eval.sh
```

### 直接调用 agent

```bash
cargo run --release -- \
  --api-url https://ark.cn-beijing.volces.com/api/v3 \
  --api-key your-api-key \
  --model doubao-seed-2-0-pro-260215 \
  --system-prompt ./prompts/system.txt \
  --work-dir ./workspace \
  --thinking-mode doubao \
  --reasoning-effort high \
  --data-dir ./data \
  --benchmark-bin ./benchmark
```

## API 请求格式

当使用 `--thinking-mode doubao` 时，发送到 API 的请求会包含 `reasoning_effort` 参数：

```json
{
  "model": "doubao-seed-2-0-pro-260215",
  "messages": [...],
  "tools": [...],
  "tool_choice": "auto",
  "reasoning_effort": "medium"
}
```

## 推理强度说明

- `low` - 快速推理，适合简单任务
- `medium` - 平衡推理深度和速度（默认）
- `high` - 深度推理，适合复杂任务

## 注意事项

1. `reasoning_effort` 参数仅在 `--thinking-mode doubao` 时生效
2. 如果使用其他 thinking mode（如 `openai`, `kimi`, `gemini`），该参数会被忽略
3. 默认值为 `medium`，即使不指定也会使用此值
