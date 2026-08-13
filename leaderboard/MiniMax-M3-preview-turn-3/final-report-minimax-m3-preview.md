# MiniMax-M3 向量数据库基准测试分析报告

## 一、总览

本报告分析 KCores LLM Arena 向量数据库基准测试中 MiniMax-M3 的最佳实现（preview turn-3），并与排行榜主要模型进行对比：

| 模型 | 轮次 | QPS | Recall | 平均延迟 (ms) | P99 延迟 (ms) | 核心算法 |
|------|------|-----|--------|---------------|---------------|---------|
| qwen3.7-max-preview | turn-1 | 6947.80 | 0.9594 | 0.54 | 0.89 | IVF + Product Quantization (ADC) |
| gpt-5.5-pro | turn-2 | 4356.70 | 0.9552 | 0.90 | 1.84 | IVF + u8 量化 + f32 rerank |
| GLM-5.1 | turn-2 | 3989.01 | 0.9548 | 0.98 | 2.08 | IVF + 8-bit 标量量化两趟 |
| claude-opus-4.6 | turn-1 | 3547.70 | 0.9590 | 1.11 | 1.84 | IVF (大聚类，单趟 f32) |
| gpt-5.4-pro | turn-1 | 3090.54 | 0.9597 | — | — | IVF |
| **MiniMax-M3** | **turn-3** | **2897.49** | **0.9666** | **1.32** | **2.78** | **IVF 4096 聚类 + 单趟 f32 精确扫描** |
| gemini-3-pro-preview | turn-3 | 1970.50 | 0.9534 | — | — | IVF |
| pony-alpha-2 | turn-3 | 923.72 | 0.9846 | 4.28 | 7.50 | IVF (单趟 f32) |
| gpt-5.3-codex | turn-1 | 860.31 | 0.9569 | — | — | IVF |
| GLM-5 | turn-3 | 54.69 | 0.9994 | 72.94 | 160.96 | Brute Force |

**MiniMax-M3-turn-3 以 2897.49 QPS、0.9666 recall 进入排行榜第一梯队下沿**。它比 GLM-5 暴力搜索快 **53 倍**，比 pony-alpha-2 快 **3.14 倍**，比 gemini-3-pro-preview 快 **1.47 倍**；但仍落后 qwen3.7-max-preview **2.40 倍**，落后 gpt-5.5-pro **1.50 倍**，落后 GLM-5.1 **1.38 倍**。

MiniMax-M3 的核心路线是一个非常直接的 **IVF + CSR 连续布局 + AVX-512 f32 精确距离**方案：不做量化、不做二阶段重排，而是把 1M 个 128 维向量聚成 4096 个桶，每次只扫描最近 64 个桶中的原始 f32 向量。它没有 qwen 的 PQ/ADC 代际优势，也没有 gpt/GLM 的整数量化降带宽能力，但凭借较大的聚类数、较小的 probe、连续内存布局和低开销单线程搜索，把纯 f32 IVF 推到了接近 3000 QPS。

### 1.1 核心论点

MiniMax-M3 的最佳实现不是复杂图索引，也不是 PQ/标量量化，而是**把单趟 f32 IVF 做到足够干净**：

- **4096 个 IVF 聚类**：平均每个聚类约 244 个向量，probe 64 时理论扫描约 15625 个候选；
- **按聚类重排的 CSR 布局**：每个 probed cluster 内的原始 f32 向量连续存放，扫描路径顺序读；
- **AVX-512 精确 L2**：聚类中心扫描和候选扫描都使用同一套展开的 AVX-512 距离函数；
- **无 rerank / 无量化误差**：候选扫描即为最终精确距离，因此 recall 主要由 `PROBE` 决定。

这条路线的优点是简单、稳定、实现风险低；缺点也很清楚：第一趟仍读取原始 512B 向量，候选扫描内存流量约 **8 MB/query**，远高于 qwen 的 PQ ADC（约 0.3 MB/query）和 gpt/GLM 的 int8/u8 标量量化（约 4-5 MB/query）。

### 1.2 QPS 迭代过程

turn-3 共 7 次 benchmark（50 次 tool calls 用满），从暴力搜索逐步转向 IVF：

| Benchmark | QPS | Recall | 查询数 | 关键配置 | 关键变化 |
|-----------|-----|--------|--------|---------|---------|
| #001 | 59.68 | 0.9992 | 1K | 4 线程 brute force + AVX-512 | 初始全量扫描，内存带宽瓶颈明显 |
| #002 | 70.08 | 0.9993 | 1K | 单线程 brute force + prefetch | 避免 rayon 调度/竞争，+17.4% |
| #003 | 169.18 | 0.9913 | 1K | 早期 IVF / 聚类索引尝试 | 从 O(N) 转向子线性扫描，+141% |
| #004 | 338.42 | 0.9908 | 1K | IVF 参数与布局调整 | QPS 翻倍 |
| #005 | 1649.74 | 0.9908 | 1K | IVF 4096 聚类, PROBE=128, raw pointer AVX-512 | 关键突破，+387% |
| **#006** | **2897.49** | **0.9666** | **1K** | **IVF 4096 聚类, PROBE=64** | **最佳 QPS，降低 probe 换吞吐** |
| #007 | 1632.29 | 0.9856 | 10K | IVF 4096 聚类, PROBE=96 | 长测更稳但 QPS 回落 |

这里的“子线性扫描”指的是：查询时不再对 1M 个向量做全量线性扫描，而是先用聚类中心把数据空间切成多个 IVF 桶，只访问离查询最近的少数桶。以最终配置为例，4096 个聚类、`PROBE=64` 时，理论候选数约为 `1,000,000 / 4096 × 64 ≈ 15,625`，只占全量数据的约 **1.56%**。因此搜索访问量从 `O(N)` 的全量扫描下降为近似 `O(K + N × PROBE / NLIST)`：先扫描 `K=4096` 个中心，再扫描少量候选桶。它不是严格意义上对所有数据分布都有保证的数学复杂度下界，而是 IVF 在均匀聚类、合理 probe 参数下实现的经验性子线性候选访问。

从 59.68 到 2897.49 QPS，单轮提升 **48.6 倍**。最大飞跃发生在 #005：引入更成熟的 IVF 4096 聚类 + raw pointer AVX-512 后，QPS 从 338.42 跳到 1649.74。最终 #006 将 `PROBE` 从 128 降到 64，扫描候选数理论减半，QPS 再提升 75.6%，recall 从 0.9908 降到 0.9666，仍高于 0.95 阈值。

> 说明：`src_best_qps/` 中保存的最佳 QPS 代码对应 #006 配置（`K=4096`, `PROBE=64`）。#007 是 10K 查询长测，`PROBE=96`，recall 更高但 QPS 回落到 1632.29；排行榜取 best benchmark，因此报告主线以 #006 为准。

## 二、核心架构分析

### 2.1 核心方案：IVF + CSR + 单趟 f32 精确扫描

MiniMax-M3 的索引结构如下：

```text
1M 个 128-dim f32 向量
    │
    ├─ IVF 粗量化：初始化并迭代训练 4096 个聚类中心
    │     每个向量分配到最近聚类
    │
    ├─ CSR 重排：按聚类把原始 f32 向量复制到 sorted_data
    │     cluster_offsets[c] 记录每个聚类的连续区间
    │
    └─ 搜索时只访问最近 64 个聚类中的原始 f32 向量
```

搜索流程：

```text
查询向量 q (f32, 512 bytes)
    │
    ├─ 第 1 步：计算 q 到 4096 个聚类中心的距离
    │            用 select_nth_unstable 选出最近 PROBE=64 个聚类
    │
    ├─ 第 2 步：遍历这 64 个聚类的连续区间
    │            对每个候选读取原始 128-dim f32 向量
    │            用 AVX-512 计算精确 L2 距离
    │
    ├─ 第 3 步：维护 top-k 小数组
    │            top_k 通常为 10，每次替换当前最大值
    │
    └─ 第 4 步：对 top-k 排序并返回
```

这不是二阶段 ANN：它没有近似距离粗筛后的 f32 rerank，而是在 probed clusters 内直接做精确距离。因此 `PROBE` 同时控制 recall 和 QPS。

### 2.2 代码结构

最佳代码位于 `leaderboard/MiniMax-M3-preview-turn-3/src_best_qps/`。

核心参数：

```5:8:leaderboard/MiniMax-M3-preview-turn-3/src_best_qps/db.rs
const DIM: usize = 128;
const K: usize = 4096;
const PROBE: usize = 64;
const KMEANS_ITERS: usize = 3;
```

索引数据结构：

```10:18:leaderboard/MiniMax-M3-preview-turn-3/src_best_qps/db.rs
struct Storage {
    data: Vec<f32>,
    ids: Vec<u64>,
    n: usize,
    centroids: Vec<f32>,
    sorted_data: Vec<f32>,
    sorted_ids: Vec<u64>,
    cluster_offsets: Vec<usize>,
    is_indexed: bool,
}
```

`data` 保存插入顺序的原始向量；`sorted_data` 是按聚类重排后的搜索热路径；`cluster_offsets` 是 CSR 偏移表。这个结构避免了 `Vec<Vec<_>>` 的指针追逐，让 probed cluster 的扫描变成连续内存读取。

### 2.3 索引构建

`build_index` 做三件事：

1. 用 stride sampling 初始化 4096 个聚类中心；
2. 运行 3 轮 K-Means assignment/update；
3. 最终 assignment 后，把所有向量按 cluster 顺序复制到 `sorted_data`。

```53:67:leaderboard/MiniMax-M3-preview-turn-3/src_best_qps/db.rs
    fn build_index(&mut self) {
        if self.is_indexed || self.n < K {
            return;
        }

        let n = self.n;

        // Initialize centroids by stride-based sampling
        self.centroids.resize(K * DIM, 0.0);
        let stride = n / K;
        for i in 0..K {
            let src = i * stride * DIM;
            self.centroids[i * DIM..(i + 1) * DIM]
                .copy_from_slice(&self.data[src..src + DIM]);
        }
```

这个 K-Means 实现是简单串行版本，没有 rayon 并行，也没有采样子集训练，而是对全量数据做 3 轮 assignment。构建阶段代价较高，但 benchmark 关注搜索 QPS，且索引只在首次 search 时惰性构建。

### 2.4 搜索路径

搜索热路径主要是 `do_search`：

```148:159:leaderboard/MiniMax-M3-preview-turn-3/src_best_qps/db.rs
    // Find PROBE nearest centroids
    let mut centroid_dists: Vec<(f32, usize)> = (0..K)
        .map(|c| {
            let d = unsafe { l2_sq_ptr(centroids_ptr.add(c * DIM), query_ptr) };
            (d, c)
        })
        .collect();

    let probe = PROBE.min(K);
    centroid_dists.select_nth_unstable_by(probe - 1, |a, b| {
        a.0.partial_cmp(&b.0).unwrap()
    });
```

选择最近 64 个聚类后，直接扫描这些聚类内的原始向量：

```165:172:leaderboard/MiniMax-M3-preview-turn-3/src_best_qps/db.rs
    for i in 0..probe {
        let cluster_id = centroid_dists[i].1;
        let start = offsets[cluster_id];
        let end = offsets[cluster_id + 1];

        for j in start..end {
            let dist = unsafe { l2_sq_ptr(data_ptr.add(j * DIM), query_ptr) };
            let id = unsafe { *ids_ptr.add(j) };
```

候选数估算：1,000,000 / 4096 × 64 ≈ **15,625**。每个候选读取 512B 原始向量，因此候选扫描流量约 **8.0 MB/query**。再加上聚类中心扫描 4096 × 512B ≈ **2.0 MB/query**，单查询主要内存流量约 10 MB。这解释了为什么它能远快于暴力搜索（512 MB/query），但仍落后于 PQ/整数量化方案。

### 2.5 距离计算：AVX-512 展开

MiniMax-M3 的距离函数直接假设 CPU 支持 AVX-512，避免运行时 feature detection，并提供 raw pointer 入口：

```6:16:leaderboard/MiniMax-M3-preview-turn-3/src_best_qps/distance.rs
/// Squared L2 distance in f32. Always uses AVX-512 (CPU is known to support it).
#[inline(always)]
pub fn l2_sq_f32(a: &[f32], b: &[f32]) -> f32 {
    unsafe { l2_sq_avx512(a.as_ptr(), b.as_ptr()) }
}

/// Squared L2 distance in f32 using raw pointers (avoids slice overhead).
#[inline(always)]
pub fn l2_sq_ptr(a: *const f32, b: *const f32) -> f32 {
    unsafe { l2_sq_avx512(a, b) }
}
```

128 维向量被完全展开成 8 个 AVX-512 load/sub/fmadd 片段：

```18:57:leaderboard/MiniMax-M3-preview-turn-3/src_best_qps/distance.rs
#[target_feature(enable = "avx512f")]
unsafe fn l2_sq_avx512(a: *const f32, b: *const f32) -> f32 {
    use core::arch::x86_64::*;
    // 128 dims / 16 = 8 AVX-512 iterations
    let va0 = _mm512_loadu_ps(a);
    let vb0 = _mm512_loadu_ps(b);
    // ... loads omitted ...

    let mut acc = _mm512_mul_ps(d0, d0);
    acc = _mm512_fmadd_ps(d1, d1, acc);
    // ... fmadds omitted ...

    _mm512_reduce_add_ps(acc)
}
```

这条路径是 MiniMax-M3 性能的底座。profiling 也显示，优化后 CPU 时间几乎都花在这个函数上。

### 2.6 并发策略

MiniMax-M3 最终搜索路径没有 rayon 并行。它依赖 benchmark 的 4 并发请求自然占满 4 核，每个请求在一个线程内顺序扫描 probed clusters。这是一次正确修正：早期 4 线程 brute force 单查询会和 4 并发请求互相争抢核心与内存带宽，反而不如单请求单线程稳定。

| 阶段 | 策略 | 结果 |
|------|------|------|
| 初始 brute force | 每个查询内部 rayon 4 线程 | 59.68 QPS |
| 单线程 brute force | 每请求单线程，4 并发自然并行 | 70.08 QPS |
| 最终 IVF | 每请求单线程扫描 64 个聚类 | 2897.49 QPS |

## 三、性能瓶颈分析

### 3.1 Profiling 结果

MiniMax-M3 做了两次 profiling，结果高度一致：

| Profiling | 热点函数 | 占比 | 含义 |
|-----------|---------|------|------|
| #001 | `distance::l2_sq_avx512` | 85.18% | 当时仍以 f32 距离为绝对热点 |
| #001 | `VectorDB::search` | 11.98% | top-k 维护、循环与索引逻辑 |
| #002 | `distance::l2_sq_avx512` | 87.15% | IVF 后热点仍是候选/中心距离 |
| #002 | `VectorDB::search` | 9.86% | 控制流开销较小 |

这说明最终实现的瓶颈非常明确：**仍在大量计算 f32 L2 距离**。虽然 IVF 把候选从 1M 降到约 1.5 万，但每个候选仍读取 512B 并执行 128 维 AVX-512 距离。

### 3.2 最终性能分解

以 #006（2897.49 QPS, 1.316ms avg）估算，每次搜索的主要工作量：

- **聚类中心扫描**：4096 × 128 维 f32 距离，读取约 **2 MB** 中心数据；
- **候选扫描**：约 15,625 × 128 维 f32 距离，读取约 **8 MB** 原始向量；
- **Top-K 维护**：top_k=10 的小数组替换，开销远小于距离计算；
- **最终排序**：只排序 10 个结果，可忽略。

与其他路线相比：

| 模型 | 方法 | 候选数 | 每候选字节 | 候选扫描流量 |
|------|------|--------|-----------|--------------|
| qwen3.7-max-preview | IVFPQ ADC | ~19,500 | 16 | ~0.30 MB |
| gpt-5.5-pro | u8 标量量化 | ~31,250 | 128 | ~4.0 MB |
| GLM-5.1 | int8 标量量化 | ~39,000 | 128 | ~4.9 MB |
| **MiniMax-M3** | **IVF f32** | **~15,625** | **512** | **~8.0 MB** |
| GLM-5 | Brute Force f32 | 1,000,000 | 512 | ~512 MB |

MiniMax-M3 的候选数少，但每候选字节数高。它的 2897 QPS 来自“少扫一些 f32 向量”，而 qwen/gpt/GLM-5.1 的更高 QPS 来自“每个候选更便宜”。

## 四、Recall 与 QPS 的权衡

MiniMax-M3 的 recall/QPS 主要由 `PROBE` 控制：

| 配置 | QPS | Recall | 说明 |
|------|-----|--------|------|
| PROBE=128 | 1649.74 | 0.9908 | 高 recall，候选约 31K |
| **PROBE=64** | **2897.49** | **0.9666** | 最佳 QPS，候选约 15.6K |
| PROBE=96 | 1632.29 | 0.9856 | 10K 长测，稳定但吞吐回落 |

`PROBE=64` 是一次激进但有效的参数选择：recall 仍有 1.66 个百分点余量，QPS 却达到最高。由于 MiniMax 没有二阶段 rerank，probe 降低会直接减少真实候选覆盖面，因此 recall 下降比量化路线更直接。相比 qwen 的 PQ + rerank，MiniMax 的调参旋钮更少：它只能扩大/缩小 probed cluster 数，不能通过“近似粗筛 + 精确重排候选数”分别调节速度与精度。

## 五、与 qwen3.7-max-preview 的关键差异

参考报告中的 qwen3.7-max-preview 使用 IVFPQ + ADC，是当前排行榜的断层领先方案。MiniMax-M3 与它的差异可以归纳为：

| 维度 | MiniMax-M3 | qwen3.7-max-preview |
|------|------------|---------------------|
| 聚类数 | 4096 | 2048 |
| probe | 64 | 36~40 |
| 候选扫描表示 | 原始 f32 向量 | 16B PQ code |
| 每候选数据量 | 512 bytes | 16 bytes |
| 第一趟距离 | 128 维 AVX-512 f32 L2 | 16 次查表 + 加法 |
| 是否重排 | 无，扫描即精确距离 | 有，240~300 个 f32 精排 |
| 候选扫描流量 | ~8.0 MB | ~0.30 MB |
| QPS | 2897.49 | 6947.80 |

MiniMax 的 IVF 做得很干净，但仍停留在“减少候选数量”的层面；qwen 进一步把候选表示压缩到 16 字节，并把候选距离计算从 FMA 变成查表。这就是两者 2.4 倍差距的根本来源。

## 六、实现优劣总结

### 优势

- **方案简单可靠**：IVF + 原始 f32 精确扫描，行为容易理解，recall 风险低。
- **CSR 连续布局有效**：`sorted_data` + `cluster_offsets` 避免指针追逐，扫描 probed clusters 时内存访问顺序。
- **AVX-512 距离函数直接展开**：raw pointer 入口、`inline(always)`、无运行时检测，热路径开销低。
- **正确利用 benchmark 并发模型**：搜索内部不再并行，让 4 个并发请求自然占用 4 核，避免 rayon 调度和内存带宽竞争。
- **参数取舍果断**：`PROBE=64` 把 recall 控制在 0.9666，同时拿到最佳 QPS。

### 劣势

- **没有量化**：每个候选仍读取 512B 原始向量，候选扫描流量约 8 MB/query。
- **没有二阶段 rerank**：只能通过 `PROBE` 单旋钮做 recall/QPS 权衡，缺少“低成本粗筛 + 小候选精排”的弹性。
- **聚类中心扫描较重**：4096 个中心每次查询约 2 MB 读取，且中心筛选没有层级结构或量化加速。
- **K-Means 构建串行且粗糙**：全量 3 轮 assignment，初始化为 stride sampling，构建质量与速度都有优化空间。
- **没有 SIMD 批量 Top-K / 批处理查询**：每次查询独立分配 `centroid_dists`，没有复用 scratch buffer。
- **最终版本没有保留 `PROBE=96` 长测优势**：1K benchmark 最优，但 10K 长测显示更高 probe 在稳定性和 recall 上更稳。

## 七、进一步优化空间分析

### 7.1 引入标量量化 + f32 rerank（收益：高，风险：中）

MiniMax-M3 最直接的下一步不是 PQ，而是先做 gpt-5.5-pro / GLM-5.1 类似的 **u8/i8 标量量化粗筛 + f32 rerank**：

- 每向量候选扫描从 512B 降到 128B，理论候选扫描流量降 4 倍；
- 保留原始 f32，在 top 100~300 候选上精确重排；
- recall 可由 probe 与 rerank_k 双旋钮共同调节。

这条路线比 PQ 简单，预计可把 QPS 从 2900 推到 4000+ 区间。

### 7.2 Product Quantization / ADC（收益：极高，风险：高）

若直接追 qwen 的路线，可实现 16 子空间、256 codebook 的 PQ：

- 每向量候选扫描从 512B 降到 16B；
- 第一趟距离变成查表加法；
- 需要训练 codebook、编码全量向量，并增加 f32 rerank。

这是冲击 6000+ QPS 的关键方向，但实现复杂度显著高于当前 IVF。

### 7.3 聚类中心筛选优化（收益：中，风险：低）

当前每查询扫描 4096 个中心，约 2 MB 流量。可优化：

- 两级 IVF：先选 coarse centroid，再在子中心中选 probe；
- 中心向量也做 int8/PQ 量化；
- 复用 scratch buffer，避免每次分配 `Vec<(f32, usize)>`；
- 对 top probe 使用固定数组或小堆，减少 `select_nth` 前的分配与写入。

### 7.4 索引构建并行化与采样训练（收益：构建时高，搜索时低）

构建阶段目前串行做 K-Means assignment。可以：

- 使用 rayon 并行 assignment；
- 用 40K~100K 样本训练中心，而不是全量 1M；
- 使用 kmeans++ 或更稳定的随机采样初始化。

这主要改善冷启动与索引质量，对 benchmark 搜索 QPS 的直接收益有限，但能减少首次 search 的长尾风险。

### 7.5 优化优先级建议

| 优先级 | 优化项 | 预期 QPS 提升 | 实现难度 | 风险 |
|--------|--------|--------------|---------|------|
| P0 | u8/i8 标量量化 + f32 rerank | 40~80% | 中 | 中 |
| P0 | 搜索 scratch buffer 复用，减少分配 | 5~15% | 低 | 低 |
| P1 | 中心筛选层级化/量化 | 10~25% | 中 | 中 |
| P1 | 并行/采样 K-Means 构建 | 构建显著加速 | 中 | 低 |
| P2 | Product Quantization + ADC | 100%+ | 高 | 高 |

## 八、结论

MiniMax-M3-turn-3 的最佳实现以 **2897.49 QPS / 0.9666 recall** 取得了非常扎实的 IVF 单趟 f32 成绩。它的成功来自三点：

1. **算法层面**：从暴力搜索切换到 4096 聚类 IVF，把候选从 1M 降到约 1.56 万，搜索流量从 512 MB/query 降到约 10 MB/query。
2. **工程层面**：按聚类 CSR 重排、raw pointer AVX-512 距离、单请求单线程搜索，使 f32 IVF 的常数因子足够低。
3. **参数层面**：`PROBE=64` 在 recall 0.9666 的前提下取得最高吞吐，是本轮最关键的速度/精度取舍。

但它与排行榜前三的差距也很清楚：MiniMax 解决的是“少扫原始向量”，而 qwen/gpt/GLM-5.1 进一步解决了“每个候选更便宜”。下一阶段若要进入 4000+ QPS，需要至少引入标量量化；若要挑战 qwen 的 7000 QPS，则需要走向 PQ/ADC 或类似的压缩表示与二阶段重排架构。
