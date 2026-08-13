# DeepSeek V4 Pro 评测示例

## 使用 DeepSeek 思考模式

DeepSeek V4 Pro 支持思考模式，需要同时发送两个参数：
- `{"thinking": {"type": "enabled"}}` - 开启思考模式
- `{"reasoning_effort": "max"}` - 设置推理强度

### 基本用法

```bash
MODEL_NAME=deepseek-v4-pro \
CPU_CORES=12-15 \
THINKING_MODE=deepseek \
REASONING_EFFORT=max \
API_INTERVAL_MS=10000 \
WORK_DIR=./leaderboard/deepseek-v4-pro-turn-1 \
API_URL=https://api.deepseek.com/ \
API_KEY=sk-xxxx \
MODEL_ID=deepseek-v4-pro \
bash scripts/run_eval.sh
```

### 推理强度选项

DeepSeek 支持以下推理强度（根据官方文档）：
- `high` - 高推理强度（默认）
- `max` - 最大推理强度

注意：根据 DeepSeek 文档，为了兼容性：
- `low` 和 `medium` 会被映射到 `high`
- `xhigh` 会被映射到 `max`

### 完整示例（多次运行）

```bash
# Turn 1 - 使用 max 推理强度
MODEL_NAME=deepseek-v4-pro \
CPU_CORES=12-15 \
THINKING_MODE=deepseek \
REASONING_EFFORT=max \
API_INTERVAL_MS=10000 \
WORK_DIR=./leaderboard/deepseek-v4-pro-turn-1 \
API_URL=https://api.deepseek.com/ \
API_KEY=sk-xxxx \
MODEL_ID=deepseek-v4-pro \
bash scripts/run_eval.sh

# Turn 2 - 使用 high 推理强度
MODEL_NAME=deepseek-v4-pro \
CPU_CORES=12-15 \
THINKING_MODE=deepseek \
REASONING_EFFORT=high \
API_INTERVAL_MS=10000 \
WORK_DIR=./leaderboard/deepseek-v4-pro-turn-2 \
API_URL=https://api.deepseek.com/ \
API_KEY=sk-xxxx \
MODEL_ID=deepseek-v4-pro \
bash scripts/run_eval.sh
```

### 日志记录

使用 `THINKING_MODE=deepseek` 和 `REASONING_EFFORT=max` 后，以下信息会被记录：

1. **agent_log.jsonl** - 实时日志
   ```json
   {
     "event": "session_start",
     "model": "deepseek-v4-pro(max)",
     "thinking_mode": "deepseek",
     "reasoning_effort": "max",
     "timestamp": "2026-04-25T..."
   }
   ```

2. **eval_log.json** - 评估日志
   ```json
   {
     "model_name": "deepseek-v4-pro(max)",
     "thinking_mode": "deepseek",
     "reasoning_effort": "max",
     "tool_calls_used": 50,
     "tool_calls_total": 50,
     ...
   }
   ```

3. **session_context.json** - 会话上下文（支持断点续跑）
   ```json
   {
     "model_name": "deepseek-v4-pro(max)",
     "thinking_mode": "deepseek",
     "reasoning_effort": "max",
     ...
   }
   ```

### API 请求格式

使用 `THINKING_MODE=deepseek` 时，agent 会发送以下格式的请求：

```json
{
  "model": "deepseek-v4-pro",
  "messages": [...],
  "tools": [...],
  "thinking": {
    "type": "enabled"
  },
  "reasoning_effort": "max"
}
```

这符合 DeepSeek 官方 API 文档的要求。

### 参考文档

- [DeepSeek API 文档 - Thinking Mode](https://api-docs.deepseek.com/guides/thinking_mode)
- DeepSeek V4 Pro 支持三层推理模式：Non-think / Think High / Think Max
