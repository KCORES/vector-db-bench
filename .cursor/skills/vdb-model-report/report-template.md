# Report template

File: `leaderboard/<best-run>/final-report-<model-name>.md`, UTF-8, Chinese prose. Reference examples: `leaderboard/Kimi-K3-turn-1/final-report-kimi-k3.md` (original format) and `leaderboard/glm-5.3-flash-turn-3/final-report-glm-5.3-flash.md` (with 1.3–1.5).

```markdown
# <Model> 向量数据库基准测试分析报告

## 一、总览

<1 段：哪一轮最佳、算法路线一句话、成绩来自几条查询的测试>

| 指标 | 数值 |
|------|------|
| QPS | **<qps>** |
| Recall | **<recall>**（门槛 0.95，余量 x 个百分点） |
| 平均延迟 | <avg> ms |
| P50 / P95 / P99 | ... |
| 并发 | 4 |
| 查询数 | <total_queries> |
| 工具调用 | <used> / 50 |

<排名表：snapshot.py 的前若干名 + 本模型所在位置；列：排名/模型/轮次/QPS/Recall/平均延迟/P99/核心算法>

> 排名仅表示 <N> 个模型的去重快照。

<1 段：与上下相邻模型、同家族模型的比例>

### 1.1 核心论点
<算法路线分解为 3～4 条编号要点；它与头部方案的关键差距>

### 1.2 QPS 迭代过程
| Benchmark | QPS | Recall | 查询数 | 关键配置/变化 |
<每个 benchmark 一行，最佳行加粗；finish 行注明>
<几次决定性变化，编号列出；src/ 与 src_best_qps/ 的关系>

### 1.3 Agent Loop 完整时间线
<1 段：调用次数拆分（写/读/编译(失败)/正确性(失败)/benchmark/profiling），首次通过正确性、首次 benchmark 的调用编号>

| 调用 | 动作 | 结果 | 说明 |
|------|------|------|------|
<12～20 行，合并相邻调用；以 finish 行结尾（若有）>

可以把整轮分成 N 个阶段：
1. **<阶段名>（a-b）**：...

<1 段：这一轮最突出的习惯或风险>

### 1.4 QPS 迭代曲线
<loop_timeline.py 生成的 mermaid xychart-beta 块，原样复制>

> 横轴为 benchmark 编号，`F` 表示 finish 阶段的 10K 长测。<列出 Recall 不合格、不同并发或不同查询数的点>

<1 段：曲线形状（单调 / 倒 V / 平台 / 锯齿）及原因>

### 1.5 三轮运行对比
| 轮次 | 最佳 QPS | Recall | 查询数 | benchmark 次数 | 工具调用 | 算法路线 | 关键失误/备注 |
<三行（加上任何额外失败运行），最佳行加粗；无有效成绩写 —>

<最佳轮是其他轮的几倍；三轮差距来自算法选型还是参数/调试>

## 二、核心架构分析
### 2.1 整体流程（树状文本图）
### 2.2 关键参数（表格）
### 2.3+ 各关键模块：代码引用 + 解释

## 三、性能瓶颈分析
<profiling 结果，注明对应哪个版本；用延迟、带宽、扫描量估算瓶颈>

## 四、Recall 与 QPS 的权衡
<余量、参数-召回关系、哪些 benchmark 越界>

## 五、与 <对照模型> 的关键差异
<与排名相邻或同路线的模型对比表>

## 六、实现优劣总结
### 优势
### 劣势与正确性风险

## 七、进一步优化空间分析
### 7.x <方向>（优先级：P0/P1/P2，收益：高/中/低）
### 7.y 优化优先级建议（表格）

## 八、结论
<2～3 段：成绩、路线、最大的问题与提升空间>
```

## Wording rules

- Every number must come from `eval_log.json`, a benchmark file, or a computed ratio. Use 2 decimals for QPS, 4 for recall.
- State the test size whenever you compare QPS (1K vs 10K, concurrency 1 vs 4).
- Code references: ```` ```start:end:leaderboard/<run>/src/db.rs ````; elided parts as `// ...` comment lines.
- Use full sentences; no arrow chains like `A → B → fails` in prose. Arrows are fine inside tables for parameter changes (`ef 256 → 128`).
- When the best result comes from the finish run, say that the last change was never validated interactively.
