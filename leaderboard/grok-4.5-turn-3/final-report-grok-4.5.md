# Grok-4.5 向量数据库基准测试分析报告

## 一、总览

本报告分析 KCores LLM Arena 向量数据库基准测试中 Grok-4.5 的最佳实现（turn-3），并将四份并行报告的数据交叉合并到同一排行榜快照中：

| 排名 | 模型 | 轮次 | QPS | Recall | 平均延迟 (ms) | P99 延迟 (ms) | 核心算法 |
|------|------|------|-----|--------|---------------|---------------|---------|
| 1 | Kimi-K3 | turn-1 | 8583.88 | 0.9683 | 0.44 | 0.72 | HNSW + AVX-512 精确距离 |
| 2 | claude-fable-5 | turn-1 | 7998.93 | 0.9559 | 0.48 | 0.74 | 两级 IVF + SQ8 + AVX-512 VNNI + f32 rerank |
| 3 | qwen3.7-max-preview | turn-1 | 6947.80 | 0.9594 | 0.54 | 0.89 | IVF + Product Quantization (ADC) |
| **4** | **Grok-4.5** | **turn-3** | **6217.59** | **0.9521** | **0.61** | **1.40** | **IVF + Product Quantization (ADC) + f32 rerank** |
| 5 | GLM-5.2-preview | turn-2 | 5385.26 | 0.9505 | 0.71 | 1.45 | IVF + u8 标量量化 + f32 rerank |
| 6 | gpt-5.5-pro | turn-2 | 4356.70 | 0.9552 | 0.90 | 1.84 | IVF + u8 量化 + f32 rerank |
| 7 | GLM-5.1 | turn-2 | 3989.01 | 0.9548 | 0.98 | 2.08 | IVF + i8 标量量化两趟 |
| 8 | claude-opus-4.6 | turn-1 | 3547.70 | 0.9590 | 1.11 | 1.84 | IVF（16384 聚类，单趟 f32） |
| 9 | gpt-5.6-sol-pro | turn-2 | 3336.44 | 0.9980 | 1.18 | 2.05 | HNSW + u8 精确距离 + AVX2 |
| 10 | gpt-5.4-pro | turn-1 | 3090.54 | 0.9597 | — | — | IVF |
| 11 | gemini-3-pro-preview | turn-3 | 1970.50 | 0.9534 | — | — | IVF |
| 12 | pony-alpha-2 (GLM-5-Turbo) | turn-3 | 923.72 | 0.9846 | 4.28 | 7.50 | IVF（单趟 f32） |
| 13 | gpt-5.3-codex | turn-1 | 860.31 | 0.9569 | — | — | IVF |
| 14 | kimi-k2.5 | turn-2 | 290.13 | 0.9643 | 13.70 | 36.80 | — |
| 15 | GLM-5 | turn-3 | 54.69 | 0.9994 | 72.94 | 160.96 | Brute Force |

**Grok-4.5-turn-3 以 6217.59 QPS 位列合并排行榜快照第四名**，达到 Kimi-K3 的 **72.4%**、claude-fable-5 的 **77.7%** 和 qwen3.7-max-preview 的 **89.5%**；同时是 gpt-5.6-sol-pro 的 **1.86 倍**、gpt-5.5-pro 的 **1.43 倍**。

需要先澄清成绩口径：本轮确实出现过 **7573.27 QPS**，但 Recall 仅 **0.9418**，未达到 0.95 阈值；6685.74 和 6870.75 QPS 两次高吞吐尝试也分别只有 0.9348、0.9262 Recall。评测器在 `eval_log.json` 中认定的最佳合格结果是 **6217.59 QPS / 0.9521 Recall**，因此本报告以该成绩为正式成绩，而不是采用 Recall 越界的峰值。

### 1.1 核心论点

Grok-4.5 在第三轮中完成了从普通 IVF 到 **IVF + Product Quantization + ADC + 精确重排**的算法跃迁。它将每个 128 维 f32 向量从 512 字节压缩成 16 字节 PQ 编码，第一趟候选扫描只做 16 次查表与加法，再对 160 个候选读取原始 f32 向量精确重排。

这条路线与 IVFPQ 参照模型 qwen3.7-max-preview 的核心算法属于同一代：两者都是 16 个子空间、每子空间 256 个码字的 IVFPQ。Grok 的突出之处不是发现了不同算法，而是在有限迭代内独立完成了完整的 PQ 训练、ADC 扫描、AVX-512/AVX2 精确距离、多轮参数回调和长测验证，最终进入 6000+ QPS 梯队。

### 1.2 QPS 迭代过程

turn-3 共保存 12 次 benchmark，50 次工具调用全部用满，优化过程可分为「基础 IVF」「SIMD IVF」「IVFPQ」「参数收敛」四个阶段：

| Benchmark | QPS | Recall | 查询数 | 关键配置 | 结果与变化 |
|-----------|-----|--------|--------|---------|-----------|
| #001 | 1287.64 | 0.9760 | 1K | IVF，1024 lists，nprobe=32 | 初始合格实现 |
| #002 | 2693.04 | 0.9485 ✗ | 1K | IVF，4096/48 + AVX-512 | QPS +109.1%，Recall 略低于门槛 |
| #003 | 2022.03 | 0.9683 | 1K | IVF，4096/64 | 增加 nprobe 修复 Recall |
| **#004** | **5556.09** | **0.9684** | **1K** | **IVFPQ，2048/48，rerank=200** | **引入 PQ 后 QPS +174.8%** |
| #005 | 5522.44 | 0.8799 ✗ | 1K | Residual PQ，4096/24，rerank=200 | 残差 PQ 实验失败，Recall 大幅下降 |
| #006 | 6039.69 | 0.9538 | 1K | IVFPQ，2048/40，rerank=150 | 首次突破 6000 QPS |
| #007 | 6870.75 | 0.9262 ✗ | 1K | IVFPQ，2048/32，rerank=100 | 参数过激，Recall 越界 |
| #008 | 4448.99 | 0.9790 | 1K | IVFPQ，1024/40，rerank=200 | 高 Recall 保守配置 |
| **#009** | **6217.59** | **0.9521** | **1K** | **IVFPQ，2048/36，rerank=160 + prefetch** | **评测器认定的最佳合格成绩** |
| #010 | 6123.89 | 0.9547 | 10K | 与 #009 相同 | 长测复验，吞吐仅下降 1.5% |
| #011 | 6685.74 | 0.9348 ✗ | 1K | IVFPQ，2560/32，rerank=180 | 增加 lists、减少 nprobe 后越界 |
| #012 | 7573.27 | 0.9418 ✗ | 10K | #011 配置的最终长测 | 吞吐峰值，但不构成有效成绩 |

从 #001 的 1287.64 QPS 到正式最佳 #009 的 6217.59 QPS，单轮提升 **4.83 倍**。最大的单步提升发生在 #004：切换到 IVFPQ 后，QPS 从 2022.03 升至 5556.09，Recall 还从 0.9683 微升至 0.9684，说明算法变化而非单纯牺牲精度是性能跃迁的主要来源。

仓库中的 `src_best_qps/` 正确保存了 #009 配置（NLIST=2048、NPROBE=36、RERANK_K=160）；根目录 `src/` 则保留了后来 2560/32/180 的越界实验版本。这个区别很重要：复现正式成绩应使用 `src_best_qps/`。

## 二、核心架构分析

### 2.1 索引结构：IVF + Product Quantization

最佳版本的索引构建流程如下：

```
1M 个 128-dim f32 向量
    │
    ├─ IVF 粗量化
    │    从 120K 样本训练 2048 个中心，K-Means 迭代 15 次
    │    全量向量分配到最近中心
    │
    ├─ PQ 细量化
    │    128 维切为 16 个子空间，每个子空间 8 维
    │    每个子空间训练 256 个码字，迭代 10 次
    │    每个向量编码为 16 个 u8，即 16 字节
    │
    └─ 每个倒排链同时保存
         list_ids + list_codes + list_data（原始 f32）
```

搜索流程：

```
查询向量 q
    │
    ├─ 扫描 2048 个 IVF 中心，选最近 36 个倒排链
    ├─ 构建 16 × 256 的 PQ 距离查找表（LUT）
    ├─ ADC 扫描约 1M × 36/2048 ≈ 17,578 个候选
    ├─ BinaryHeap 保留近似距离最小的 160 个候选
    ├─ 用原始 f32 + AVX-512/AVX2 精确计算 160 个距离
    └─ BinaryHeap 取最终 top-k，并按真实 L2 距离排序
```

### 2.2 PQ + ADC 为什么是决定性优化

普通 IVF 仍需对每个候选读取完整 512 字节向量并计算 128 维距离；PQ 把第一趟扫描变成读取 16 字节编码，再访问一个 16 KB 的查询专属 LUT：

| 对比维度 | 普通 f32 IVF | 8-bit 标量量化 | **Grok IVFPQ** |
|---------|-------------|---------------|----------------|
| 每候选第一趟数据量 | 512 bytes | 128 bytes | **16 bytes** |
| 压缩比 | 1× | 4× | **32×** |
| 第一趟距离 | 128 维浮点运算 | 128 维整数运算 | **16 次查表 + 加法** |
| 原始向量用途 | 每个候选 | rerank 候选 | **仅 160 个 rerank 候选** |

以最佳配置的平均均衡分布估算：

| 搜索阶段 | 数据规模 | 估算读取量 |
|---------|---------|-----------|
| IVF 中心扫描 | 2048 × 128 × 4 bytes | **1.00 MiB** |
| ADC 候选扫描 | 17,578 × 16 bytes | **0.27 MiB** |
| 精确重排 | 160 × 128 × 4 bytes | **80 KiB** |
| PQ LUT | 16 × 256 × 4 bytes | **16 KiB，可驻留 L1** |

PQ 把原本最重的候选向量扫描压缩到约 0.27 MiB。优化后，2048 个 IVF 中心的 1 MiB 线性扫描反而成为每查询最大的显式读取项。

### 2.3 ADC 查表实现

最佳实现为每个查询构造 4096 项距离表，然后用每条向量的 16 个编码进行非对称距离计算：

```162:183:leaderboard/grok-4.5-turn-3/src_best_qps/db.rs
let mut lut = [0.0f32; PQ_M * PQ_KS];
unsafe {
    let cbp = index.codebooks.as_ptr();
    let qp = vector.as_ptr();
    for m in 0..PQ_M {
        let q_base = qp.add(m * PQ_DS);
        let cb_base = cbp.add(m * PQ_KS * PQ_DS);
        for k in 0..PQ_KS {
            let cw = cb_base.add(k * PQ_DS);
            let d0 = *q_base - *cw;
            // ... d1 through d7 ...
            lut[m * PQ_KS + k] =
                d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
                + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
        }
    }
}
```

工程特点：

- LUT 构建的 8 维距离已完全展开，避免小循环控制开销。
- ADC 访问使用 `get_unchecked`，消除热循环中的边界检查。
- 每条编码恰好 16 字节，一条 64 字节 cache line 可容纳 4 条。
- 搜索倒排链前预取首地址，并在循环中提前 8 条编码进行 `_mm_prefetch`。

但 16 个 LUT 加法都累加到同一个 `d`，形成较长的浮点加法依赖链；相比 qwen 实现的多累加器展开，这里仍有指令级并行优化空间。

### 2.4 两阶段检索与 Recall 保障

PQ 是有损近似，Grok 使用固定 `RERANK_K=160` 的第二阶段精确重排：

```261:281:leaderboard/grok-4.5-turn-3/src_best_qps/db.rs
let mut exact_heap: BinaryHeap<ExactCand> = BinaryHeap::with_capacity(top_k + 1);
for cand in heap {
    let data = &index.list_data[cand.list_idx as usize];
    let i = cand.local_i as usize;
    let v = unsafe {
        std::slice::from_raw_parts(data.as_ptr().add(i * DIM), DIM)
    };
    let dist = l2_distance_sq_128(vector, v);
    if exact_heap.len() < top_k {
        exact_heap.push(ExactCand {
            distance: dist,
            id: cand.id,
        });
    } else if dist < exact_heap.peek().unwrap().distance {
        exact_heap.pop();
        exact_heap.push(ExactCand {
            distance: dist,
            id: cand.id,
        });
    }
}
```

`NPROBE` 控制候选覆盖面，`RERANK_K` 控制 PQ 误差能否被精确距离纠正。实验清楚显示了两者的敏感性：

- 2048/32/100：6870.75 QPS，但 Recall 只有 0.9262。
- 1024/40/200：Recall 0.9790，但 QPS 降到 4448.99。
- 2048/36/160：6217.59 QPS、Recall 0.9521，成为有效平衡点。

### 2.5 AVX-512、AVX2 与标量回退

128 维精确 L2 距离提供三条运行时路径：

```10:21:leaderboard/grok-4.5-turn-3/src_best_qps/distance.rs
#[inline(always)]
pub fn l2_distance_sq_128(a: &[f32], b: &[f32]) -> f32 {
    debug_assert!(a.len() >= 128 && b.len() >= 128);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return unsafe { l2_distance_sq_128_avx512(a.as_ptr(), b.as_ptr()) };
        }
        if is_x86_feature_detected!("avx2") {
            return unsafe { l2_distance_sq_128_avx2(a.as_ptr(), b.as_ptr()) };
        }
    }
    l2_distance_sq_128_scalar(a, b)
}
```

- AVX-512 路径用 8 次 512-bit load 覆盖 128 个 f32，并用双累加器打断依赖链。
- AVX2 路径使用四累加器，每轮处理 32 个 f32。
- 标量路径使用四累加器回退，保证非 x86 或无 SIMD 环境仍可运行。
- 运行时特性检测增强了可移植性，但热路径每次调用都会执行分支；可在初始化时缓存函数指针，进一步降低开销。

### 2.6 数据布局与内存占用

| 内容 | 结构 | 约占用 |
|------|------|--------|
| 原始输入数据 | `VectorDB.data: Vec<f32>` | 512 MB |
| 原始输入 ID | `VectorDB.ids: Vec<u64>` | 8 MB |
| 倒排链原始向量副本 | `list_data: Vec<Vec<f32>>` | 512 MB |
| 倒排链 ID 副本 | `list_ids: Vec<Vec<u64>>` | 8 MB |
| PQ 编码 | `list_codes: Vec<Vec<u8>>` | 16 MB |
| IVF 中心 | 2048 × 128 × f32 | 1 MB |
| PQ codebooks | 16 × 256 × 8 × f32 | 0.125 MB |
| **持久数据合计** | 不含容器和分配器开销 | **约 1.06 GB（0.98 GiB）** |

Grok 的 `Vec<Vec<_>>` 倒排链保证单个 list 内连续，但 2048 个 list 分别分配，存在额外元数据、碎片和指针跳转。更重要的是，建索引后仍保留 `ids/data` 原始存储，同时又把它们复制到 `list_ids/list_data`，使原始 f32 数据和 ID 各保存两份。这个设计用约 500 MB 额外内存换取按倒排链连续读取，但并非必要；构建完成后可释放原始存储，或直接重排为单一 CSR 平铺数组。

### 2.7 候选选择策略

| 阶段 | 实现 |
|------|------|
| IVF 中心筛选 | 对 2048 项执行 `select_nth_unstable_by`，再排序前 36 项 |
| ADC top-160 | 固定容量 `BinaryHeap`，扫描中用阈值提前拒绝 |
| 精确 top-k | 第二个固定容量 `BinaryHeap` |
| 最终输出 | 对 top-k 结果 `sort_unstable_by` |

先按中心距离排序 36 个 list，使更可能产生优质候选的 list 先进入 heap，可以更早收紧 `threshold`。不过 ADC 阶段对约 17.6K 个候选逐个维护 heap；批量计算后使用 `select_nth_unstable` 通常能减少分支和 `O(log 160)` 调整成本，是值得实测的替代方案。

### 2.8 并发与编译优化

| 特性 | Grok-4.5 |
|------|----------|
| 服务并发 | Axum/Tokio；评测并发度 4 |
| 索引锁 | `parking_lot::RwLock` + `Mutex` 双重检查惰性构建 |
| Rayon 线程数 | 全局线程池固定为 4 |
| 索引训练 | IVF 样本分配、PQ 子空间训练、全量分配与编码并行 |
| 单查询搜索 | 顺序执行，不在查询内部启动 Rayon |
| Release 配置 | `opt-level=3`、LTO、`codegen-units=1`、保留 debug symbols |

查询级并发交给服务端，单次查询内部保持顺序执行，避免细粒度 Rayon 调度开销；重计算的索引构建阶段才使用并行，是合理的并发分层。

## 三、性能瓶颈分析

### 3.1 Profiling 演进

| 阶段 | 主要热点 | 采样占比 | 解读 |
|------|---------|---------|------|
| Profiling #001（普通 IVF） | 两组 Rayon/FnMut 回调 | 36.66% + 30.96% | 采样包含索引构建中的并行聚类工作 |
| | `VectorDB::search` | 24.58% | 普通 IVF 候选扫描仍然昂贵 |
| Profiling #002（IVFPQ） | AVX-512 L2 距离（两条符号记录合计） | 49.16% | 中心训练/分配、中心扫描和精确重排共用该函数 |
| | `VectorDB::search` | 17.86% | PQ 后搜索主体占比下降 |
| | Rayon/FnMut 回调合计 | 27.15% | 索引构建并行任务仍占明显比例 |
| Profiling #003（参数优化后） | AVX-512 L2 距离合计 | 49.63% | 与 #002 基本一致 |
| | `VectorDB::search` | 17.60% | 搜索占比稳定 |
| | Rayon/FnMut 回调合计 | 26.92% | 构建阶段仍是采样的重要组成 |

这些 profiling 同时覆盖一次性索引构建和查询阶段，因此不能把约 50% 的 AVX-512 样本全部归因于线上搜索。它既服务于 K-Means/全量分配，也服务于每次查询的中心扫描和精确重排。能够确定的是：PQ 引入后，普通候选的全维 f32 距离已不再是主要搜索路径，瓶颈转向中心距离、LUT/ADC、heap 维护和服务序列化等固定成本。

### 3.2 最佳配置的每查询工作量

- **中心扫描**：2048 × 128 维，约 26.2 万维差值平方，读取约 1 MiB。
- **LUT 构建**：16 × 256 × 8，约 3.28 万维差值平方，生成 16 KiB 表。
- **ADC 扫描**：平均约 17,578 候选 × 16 次查表加法，读取约 0.27 MiB PQ 编码。
- **近似 top-160**：逐候选阈值判断，命中时维护最大堆。
- **精确重排**：160 × 128 维，约 2.05 万维差值平方，离散读取约 80 KiB。
- **响应阶段**：对最终 top-k 开平方、排序并由 serde_json 序列化。

正式长测 #010 达到 6123.89 QPS，较 1K 查询的 #009 仅低 **1.51%**，同时 Recall 从 0.9521 上升到 0.95469，说明 6000+ QPS 并非短样本偶然波动。但正式最佳的 Recall 只比阈值高 0.0021，安全余量仍偏薄。

## 四、Recall 与 QPS 的权衡

| 配置/模型 | QPS | Recall | 状态 | 策略 |
|-----------|-----|--------|------|------|
| Grok #012 | 7573.27 | 0.9418 | 不合格 | 2560/32/180，最终 10K 长测 |
| Grok #007 | 6870.75 | 0.9262 | 不合格 | 2048/32/100，重排过浅 |
| **Grok #009** | **6217.59** | **0.9521** | **最佳合格** | **2048/36/160 + prefetch** |
| Grok #010 | 6123.89 | 0.9547 | 合格 | #009 的 10K 长测 |
| Grok #006 | 6039.69 | 0.9538 | 合格 | 2048/40/150 |
| Grok #008 | 4448.99 | 0.9790 | 合格 | 1024/40/200，保守高召回 |

Grok 最佳成绩的 Recall 余量仅 **0.21 个百分点**。从 #006 到 #009，nprobe 从 40 降到 36、rerank 从 150 增到 160，在减少倒排链扫描量的同时用更深精排补偿 PQ 误差，是一次有效的参数重分配。后续把 nprobe 降到 32 即使增加 lists 或 rerank，也未恢复到阈值，说明当前训练质量下 IVF 覆盖不足已成为主要召回损失，不能只靠更深的 PQ rerank 修复。

## 五、与 IVFPQ 参照模型 qwen3.7-max-preview 的关键差异

两者都采用 IVFPQ-ADC，不存在算法代际差异；6217.59 与 6947.80 QPS 的差距主要来自实现细节、候选预算和参数收敛程度：

| 优化维度 | Grok-4.5 turn-3 | qwen3.7-max-preview turn-1 |
|---------|------------------|----------------------------|
| PQ 参数 | M=16，KS=256，8 维/子空间 | M=16，KS=256，8 维/子空间 |
| IVF 参数 | 2048 lists / nprobe=36 | 2048 lists / nprobe=36（峰值） |
| 精确重排 | 固定 160 候选 | 约 300 候选（峰值配置） |
| PQ 编码 | 16 bytes/vector | 16 bytes/vector |
| ADC 累加 | 单累加器、16 项顺序依赖 | 多累加器展开，提高 ILP |
| 倒排布局 | `Vec<Vec<_>>` 分 list 分配 | CSR 式连续平铺 |
| SIMD 选择 | 每次距离调用运行时检测 | 编译期 target feature |
| 软件预取 | PQ 编码提前 8 条 | 报告版本未使用 |
| 正式 QPS | 6217.59 | 6947.80 |
| Recall | 0.9521 | 0.9594 |

Grok 已经完成最重要的算法选择，但仍比 qwen 慢约 **10.5%**（以 qwen 为基准），Recall 也低 0.73 个百分点。最可能的差距来源是 ADC 单依赖链、分散的 list 容器、每次 SIMD 特性检测、heap 式候选维护，以及 Grok 尚未把参数调到既高 Recall 又高吞吐的更优区域。

## 六、实现优劣总结

### 优势

- **完整实现 IVFPQ + ADC + f32 精排**：不是伪量化或仅存储压缩，而是真正用查表替代第一趟全维距离。
- **32× 候选编码压缩**：每候选从 512 字节降到 16 字节，最佳配置 ADC 扫描流量约 0.27 MiB。
- **SIMD 路径完整**：AVX-512、AVX2、标量三级回退，兼顾性能与可移植性。
- **LUT 与热循环手工展开**：LUT 仅 16 KiB，ADC 使用 unchecked 访问和软件预取。
- **二阶段精确重排**：160 个 f32 候选将 PQ 近似结果拉回到合格 Recall。
- **索引构建充分并行**：16 个 PQ 子空间独立训练，全量 IVF 分配和 PQ 编码也使用 Rayon。
- **正式最佳版本留档正确**：`src_best_qps/` 与评测器 `best_benchmark` 配置一致。
- **10K 查询复验稳定**：同一配置长测 6123.89 QPS / 0.95469 Recall，验证 1K 成绩的可重复性。

### 劣势

- **Recall 安全余量偏薄**：最佳仅 0.9521，距离阈值只有 0.0021。
- **内存重复约 520 MB**：原始 `ids/data` 与倒排链 `list_ids/list_data` 同时保留，总持久占用约 1.06 GB（0.98 GiB）。
- **倒排链不是全局 CSR**：2048 组 `Vec` 带来分散分配、元数据和指针跳转。
- **ADC 使用单累加器**：16 次加法形成长依赖链，限制 ILP。
- **逐候选 BinaryHeap**：近似 top-160 维护存在分支和 `log K` 成本。
- **运行时 SIMD 检测位于热调用内**：中心扫描和 rerank 每次距离调用均重复检测。
- **中心扫描已成主要流量项**：每查询扫描 1 MiB 中心数据，未做层次化 coarse quantizer。
- **索引训练成本很高**：K-Means++ 初始化、15 次 IVF 训练、10 次 PQ 训练及全量编码都较重。
- **根目录最终源码不合格**：`src/` 是 Recall 越界实验，使用者若忽略 `src_best_qps/` 会复现错误版本。
- **Residual PQ 实验实现未成功**：#005 Recall 降至 0.8799，说明残差编码/查询距离的一致性或训练质量存在问题。

## 七、进一步优化空间分析

### 7.1 ADC 多累加器展开（收益：中，风险：低）

把 16 次 LUT 加法拆成 4 个独立累加器，最后树形归并，可缩短浮点依赖链。这是改动最小、最应优先验证的热循环优化。

### 7.2 CSR 平铺并释放原始副本（收益：中，风险：低）

将 `list_ids/list_codes/list_data` 改成单一连续数组，使用 `list_offsets` 定位每个倒排链；索引完成后释放 `VectorDB.ids/data`。这可减少约 520 MB 持久内存，并改善跨 list 的局部性和分配开销。

### 7.3 批量候选选择替代 BinaryHeap（收益：中，风险：低）

将 ADC 距离写入预分配缓冲区，扫描后用 `select_nth_unstable_by` 一次选出 top-160。当前平均只有约 17.6K 候选，线性选择可能比大量 heap 分支更快；需要基准测试确认缓冲写入成本。

### 7.4 缓存 SIMD 函数分派（收益：低-中，风险：低）

在 `VectorDB::new` 或 `OnceLock` 中完成一次 CPU 特性检测，缓存距离函数指针。这样中心扫描的 2048 次调用与 160 次 rerank 不再反复执行 `is_x86_feature_detected!`。

### 7.5 分层 IVF 或中心量化（收益：中-高，风险：中）

当前每查询先读取并计算全部 2048 个中心，约 1 MiB，已大于 ADC 候选编码流量。两级 coarse quantizer、中心 HNSW 或中心 PQ 都可降低这部分固定成本，但必须控制新的召回损失。

### 7.6 PQ Fast Scan / 4-bit SIMD 查表（收益：高，风险：高）

当前 ADC 仍是标量 gather 式 LUT 访问。可研究 4-bit PQ Fast Scan，使用 AVX-512 shuffle 在寄存器内批量查表，显著提升第一趟吞吐；代价是码本精度下降，需要重新平衡 nprobe 和 rerank。

### 7.7 改进量化质量（收益：中，风险：中）

可采用正确实现的 residual PQ、OPQ 旋转或更强的训练采样，降低 PQ 排序误差。目标不是直接加速训练，而是在相同 Recall 下减少 nprobe 或 rerank。#005 的失败表明 residual PQ 不能只改存储编码，还必须保证查询 LUT 使用与 list centroid 一致的残差定义。

### 7.8 优化优先级建议

| 优先级 | 优化项 | 预期影响 | 实现难度 | 风险 |
|--------|--------|----------|---------|------|
| P0 | ADC 四累加器展开 | 降低热循环依赖 | 低 | 低 |
| P0 | CSR 平铺 + 释放原始副本 | 降内存、改善局部性 | 中 | 低 |
| P1 | 缓存 SIMD 分派 | 降中心/rerank 固定开销 | 低 | 低 |
| P1 | `select_nth` 替代近似 heap | 降候选维护成本 | 中 | 低 |
| P1 | 分层中心筛选 | 降约 1 MiB/查询中心扫描 | 中-高 | 中 |
| P2 | OPQ / 正确 residual PQ | 用更低预算保持 Recall | 高 | 中 |
| P2 | PQ Fast Scan | 大幅加速 ADC | 高 | 高 |

优先完成 P0/P1 的低风险工程优化，并把 10K 查询 Recall 稳定到 0.96 左右，再尝试减少 nprobe；比直接追逐 7000+ QPS 但反复跌破 Recall 门槛更可靠。

## 八、结论

Grok-4.5 turn-3 的正式最佳成绩是 **6217.59 QPS、0.9521 Recall、0.61 ms 平均延迟、1.40 ms P99**，在四份并行报告合并后的排行榜快照中位列第四，排在 Kimi-K3、claude-fable-5 和 qwen3.7-max-preview 之后。相同配置的 10K 查询复验为 **6123.89 QPS / 0.95469 Recall**，证明其 6000+ QPS 水平具有稳定性。

其成功可归纳为三点：

1. **算法跃迁是决定性因素**：从普通 IVF 切换到 IVFPQ 后，单步 QPS 从 2022.03 提升到 5556.09（+174.8%），同时 Recall 保持在 0.9684。16 字节 PQ 编码与 ADC 把候选扫描的数据量和运算量同时压低一个数量级。
2. **工程实现较完整**：AVX-512/AVX2/标量回退、16 KiB LUT、循环展开、unchecked 查表、软件预取、查询级并发与构建级 Rayon 并行共同把性能推到 6000+ QPS。
3. **参数回调找到了有效但偏紧的平衡点**：2048 lists、nprobe=36、rerank=160 达到 6217.59 QPS，但 Recall 余量仅 0.21 个百分点；更激进的 6685~7573 QPS 尝试全部未通过 Recall 门槛，不能计为正式成绩。

与 qwen 相比，Grok 已处于同一 IVFPQ 算法层级，差距主要在 ADC 指令级并行、CSR 数据布局、候选选择、SIMD 分派和参数余量。若先修复内存双份存储和 ADC 单依赖链，再优化中心筛选与量化质量，Grok 的实现有现实机会在保持 Recall 合格的前提下逼近或超过 7000 QPS。