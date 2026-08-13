# 豆包模型快速开始

## 快速运行示例

```bash
# 基础运行（使用默认 medium 推理强度）
MODEL_NAME=doubao-seed-2-0-pro-260215 \
TURN=1 \
CPU_CORES=10-13 \
THINKING_MODE=doubao \
API_INTERVAL_MS=10000 \
WORK_DIR=./leaderboard/doubao-seed-2-0-pro-260215-turn-1 \
DATA_DIR=./data \
API_URL=https://ark.cn-beijing.volces.com/api/v3 \
API_KEY=your-api-key-here \
MODEL_ID=doubao-seed-2-0-pro-260215 \
bash scripts/run_eval.sh

# 使用高推理强度
MODEL_NAME=doubao-seed-2-0-pro-260215 \
TURN=1 \
CPU_CORES=10-13 \
THINKING_MODE=doubao \
REASONING_EFFORT=high \
API_INTERVAL_MS=10000 \
WORK_DIR=./leaderboard/doubao-seed-2-0-pro-260215-turn-1 \
DATA_DIR=./data \
API_URL=https://ark.cn-beijing.volces.com/api/v3 \
API_KEY=your-api-key-here \
MODEL_ID=doubao-seed-2-0-pro-260215 \
bash scripts/run_eval.sh
```

## 关键参数说明

- `THINKING_MODE=doubao` - 必须设置为 doubao 才能启用推理功能
- `REASONING_EFFORT` - 可选值：`low`, `medium`, `high`（默认：`medium`）
  - `low` - 快速推理，适合简单任务
  - `medium` - 平衡推理深度和速度
  - `high` - 深度推理，适合复杂任务

## 生成的 API 请求格式

当设置 `THINKING_MODE=doubao` 时，发送到豆包 API 的请求会自动包含 `reasoning_effort` 参数：

```json
{
  "model": "doubao-seed-2-0-pro-260215",
  "messages": [...],
  "tools": [...],
  "tool_choice": "auto",
  "reasoning_effort": "medium"
}
```

## 与其他模型的区别

- OpenAI 模式：`THINKING_MODE=openai` 或 `THINKING_MODE=true`
  - 添加 `"thinking": {"type": "enabled"}`
  
- Kimi 模式：`THINKING_MODE=kimi`
  - 添加 `"enable_thinking": true`
  
- Gemini 模式：`THINKING_MODE=gemini`
  - 添加 `"reasoning": {"enabled": true}`
  
- 豆包模式：`THINKING_MODE=doubao`
  - 添加 `"reasoning_effort": "low|medium|high"`

## 注意事项

1. 确保 API_KEY 有效
2. API_URL 应该是豆包的 API 端点
3. MODEL_ID 必须是支持 reasoning_effort 的模型
4. 如果不设置 REASONING_EFFORT，默认使用 `medium`
