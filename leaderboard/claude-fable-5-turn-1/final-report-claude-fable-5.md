# claude-fable-5 向量数据库基准测试分析报告

## 一、总览

本报告分析 KCores LLM Arena 向量数据库基准测试中 claude-fable-5 的最佳实现（turn-1），并将四份并行报告的数据交叉合并到同一排行榜快照中：

| 排名 | 模型 | 轮次 | QPS | Recall | 平均延迟 (ms) | P99 延迟 (ms) | 核心算法 |
|------|------|------|-----|--------|---------------|---------------|---------|
| 1 | Kimi-K3 | turn-1 | 8583.88 | 0.9683 | 0.44 | 0.72 | HNSW + AVX-512 精确距离 |
| **2** | **claude-fable-5** | **turn-1** | **7998.93** | **0.9559** | **0.48** | **0.74** | **两级 IVF + SQ8 + AVX-512 VNNI + f32 rerank** |
| 3 | qwen3.7-max-preview | turn-1 | 6947.80 | 0.9594 | 0.54 | 0.89 | IVF + Product Quantization (ADC) |
| 4 | Grok-4.5 | turn-3 | 6217.59 | 0.9521 | 0.61 | 1.40 | IVF + Product Quantization (ADC) + f32 rerank |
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

**claude-fable-5-turn-1 以 7998.93 QPS 位列合并排行榜快照第二名**，仅次于 Kimi-K3（8583.88 QPS）。它比 qwen3.7-max-preview 快 **15.13%**、比 Grok-4.5 快 **28.65%**，并达到 Kimi-K3 的 **93.19%**；吞吐是 gpt-5.6-sol-pro 的 **2.40 倍**。

其 Recall 为 0.9559，比 0.95 门槛高 **0.59 个百分点**。这个余量有效但不宽裕，说明最终配置明显偏向排行榜吞吐，而不是高 Recall 产品配置。

### 1.1 核心论点

claude-fable-5 的核心突破不是单一算法，而是把四层优化组合成一条完整搜索流水线：

1. **两级 IVF 粗筛**：先在 128 个 super-centroid 中选择 20 个，再只评估这些 super 下的细粒度 centroid，避免每次查询扫描全部 8192 个中心。
2. **SQ8 标量量化**：将候选向量从 512 字节 f32 压缩到 128 字节，第一趟扫描的内存流量降为约四分之一。
3. **AVX-512 VNNI 距离核**：把 128 维量化距离转化为两条 64 字节 VNNI 点积，并一次并行处理 4 个候选。
4. **f32 精确重排**：第一趟仅保留 40 个候选，再读取原始向量计算精确 L2，补偿量化排序误差。

这条路线与 qwen3.7-max-preview 的 IVFPQ 不同：qwen 用 16 字节 PQ 编码把扫描流量压到更低；claude-fable-5 仍使用 128 字节 SQ8 编码，但依靠 **更少的候选量、两级中心剪枝和 VNNI 整数点积**取得更高吞吐。

### 1.2 QPS 迭代过程

turn-1 共保存 11 次 benchmark，前 10 次为 1K 查询短测，最后一次为 10K 查询长测：

| Benchmark | QPS | Recall | 查询数 | 关键配置/变化 |
|-----------|-----|--------|--------|---------------|
| #001 | 1303.73 | 0.9812 | 1K | IVF：1024 聚类，nprobe=36，f32 扫描 |
| #002 | 2184.74 | 0.9669 | 1K | 聚类增至 4096，缩小候选列表 |
| #003 | 4377.38 | 0.9783 | 1K | 引入 SQ8 粗筛 + f32 rerank，QPS 翻倍 |
| #004 | 4950.27 | 0.9724 | 1K | 增加 64 个 super-centroid，两级粗筛 |
| #005 | 6162.69 | 0.9585 | 1K | nprobe=56、QSUPER=16，激进减少扫描量 |
| #006 | 5598.24 | 0.9619 | 1K | nprobe=60 并扩大重排集；Recall 上升但吞吐回落 |
| #007 | 6284.79 | 0.9608 | 1K | 8192 聚类、128 supers、nprobe=88、QSUPER=22 |
| #008 | 6927.48 | 0.9608 | 1K | 候选扫描改用 AVX-512 VNNI |
| #009 | 7555.23 | 0.9605 | 1K | centroid 评分也改用 SQ8/VNNI |
| #010 | 7647.72 | 0.9523 | 1K | nprobe=76、QSUPER=20；4 候选批处理 + 预取 |
| **#011** | **7998.93** | **0.9559** | **10K** | **与 #010 相同代码，最终长测确认** |

从 #001 到 #011，QPS 从 1303.73 提升到 7998.93，累计达到 **6.14 倍**。最大的单步提升出现在 #003：SQ8 粗筛 + f32 重排使 QPS 从 2184.74 提升到 4377.38（**+100.36%**），同时 Recall 还从 0.9669 上升到 0.9783。

另外两次关键跃迁是：

- #004 → #005：通过减少 `NPROBE` 和 `QSUPER`，QPS 提升 **24.49%**，代价是 Recall 降低 1.39 个百分点。
- #007 → #009：依次将候选扫描和 centroid 评分切换到 VNNI，QPS 从 6284.79 提升到 7555.23，累计提升 **20.22%**，Recall 基本不变。

> 需要特别说明：最后一个工具调用只在 `src/params_patch.txt` 中记录了“将 NPROBE 76 → 92、QSUPER 20 → 22”的意图，但源码并未实际修改。`src/` 与 `src_best_qps/` 均保持 `NPROBE=76、QSUPER=20`，所以最终 7998.93 QPS 应归属于 #010 的实际配置。#010 到 #011 没有代码变化，4.59% 的差异主要来自 1K 短测与 10K 长测的统计稳定性、热态和运行波动。

## 二、核心架构分析

### 2.1 索引结构：两级 IVF + SQ8

最终索引结构如下：

```text
1M 个 128-dim f32 向量
    │
    ├─ 训练 8192 个 IVF centroid
    │     训练样本 120K，Lloyd 迭代 6 次
    │
    ├─ 将 8192 个 centroid 再聚成 128 个 super-centroid
    │     每个 super 平均包含约 64 个 centroid
    │
    ├─ 全量向量分配到 IVF 列表
    │     使用 super 层剪枝，每次仅探测 10 个 super
    │
    ├─ Counting sort 重排为 CSR 连续布局
    │     offsets + ids + grouped f32 data
    │
    └─ 全局 min/max SQ8 量化
          每个向量：128 × f32（512B）→ 128 × i8（128B）
          同时保存每个向量的量化平方范数
```

`NLIST=8192` 时，每个倒排列表平均约有：

```text
1,000,000 / 8192 ≈ 122 个向量
```

查询探测 76 个列表，均匀分布下约扫描：

```text
76 × 122 ≈ 9277 个候选
```

实际列表并不完全均匀，但量级约为 9K～10K，显著少于 4096 聚类阶段的约 14K～18K 候选。

### 2.2 查询流程

最终查询路径可概括为：

```text
查询向量 q（128 × f32）
    │
    ├─ 1. 用全局 min/max 将 q 量化为 128 × u8
    │
    ├─ 2. 对全部 128 个 super-centroid 计算 f32 L2
    │      select_nth 选最近 20 个 super
    │
    ├─ 3. 仅对这 20 个 super 下约 1280 个 centroid
    │      使用 SQ8 + VNNI 评分
    │      select_nth 选最近 76 个 IVF 列表
    │
    ├─ 4. 扫描约 9K～10K 个 SQ8 候选
    │      每次批量处理 4 个向量，保留近似 top-40
    │
    ├─ 5. 对 40 个候选读取原始 f32 向量
    │      使用 AVX-512 精确 L2 重排
    │
    └─ 6. 排序并返回最终 top-10
```

这是一条典型的“**层级剪枝 → 低精度粗排 → 高精度精排**”流水线。每一级都只把很小一部分候选交给下一级，因此昂贵的 f32 精确距离最终只计算约 40 次。

### 2.3 SQ8 评分公式

实现使用全局 `vmin`/`vmax` 将数据量化到 `[0,255]`：

```text
u(x) = round((x - vmin) × qscale)
qscale = 255 / (vmax - vmin)
```

候选编码为了适配 VNNI 的 `u8 × i8` 输入，被保存为：

```text
b = u(x) - 128
```

同时预计算候选的未偏移平方范数 `||u(x)||²`。查询时使用：

```text
score(x) = ||u(x)||² - 2 × dot(u(q), u(x) - 128)
```

展开后：

```text
score(x)
= ||u(x)||² - 2u(q)·u(x) + 256Σu(q)
```

与量化 L2 距离相比，缺少的 `||u(q)||²` 和新增的 `256Σu(q)` 都只与查询有关，对所有候选是相同常数，因此**不改变候选排序**。

对于 SIFT1M 这类分量接近 0～255 整数的描述子，全局 SQ8 量化几乎保留原始数值；但该实现本身仍会对一般 f32 数据执行统一 min/max 量化，因此在不同数据分布上 Recall 表现可能不同。

### 2.4 AVX-512 VNNI 距离核

单候选点积将 128 维拆成两个 64 字节块：

```51:64:leaderboard/claude-fable-5-turn-1/src_best_qps/db.rs
#[target_feature(enable = "avx512vnni", enable = "avx512f", enable = "avx512bw")]
unsafe fn dot_u8i8_128(q: *const u8, b: *const i8) -> i32 {
    let q0 = _mm512_loadu_si512(q as *const __m512i);
    let q1 = _mm512_loadu_si512(q.add(64) as *const __m512i);
    let b0 = _mm512_loadu_si512(b as *const __m512i);
    let b1 = _mm512_loadu_si512(b.add(64) as *const __m512i);
    let acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q0, b0);
    let acc = _mm512_dpbusd_epi32(acc, q1, b1);
    _mm512_reduce_add_epi32(acc)
}
```

`_mm512_dpbusd_epi32` 在一条指令中完成 unsigned byte × signed byte 的点积累加。与逐维 f32 差值平方相比，它同时降低了：

- 数据读取量：512B → 128B；
- 指令数量：128 维浮点减法/乘加 → 两个 64B VNNI 块；
- 中间结果开销：直接累加到 i32 lane。

最终版本还一次计算 4 个候选，共享已经加载的两个查询寄存器，从而摊薄查询加载和循环控制成本。

### 2.5 四路候选批处理与软件预取

候选扫描每轮连续处理 4 个向量，并预取后续编码：

```599:621:leaderboard/claude-fable-5-turn-1/src_best_qps/db.rs
let mut i = start;
let mut dots = [0i32; 4];
while i + 4 <= end {
    if i + 8 < end {
        _mm_prefetch(
            codes_ptr.add((i + 8) * DIM) as *const i8,
            _MM_HINT_T0,
        );
        _mm_prefetch(
            codes_ptr.add((i + 8) * DIM + 256) as *const i8,
            _MM_HINT_T0,
        );
    }
    dot_u8i8_128_x4(qc.as_ptr(), codes_ptr.add(i * DIM), dots.as_mut_ptr());
    let w = cand.worst();
    for j in 0..4 {
        let score = (*norms.get_unchecked(i + j) - 2 * dots[j]) as f32;
        if score < w {
            cand.push(score, (i + j) as u64);
        }
    }
```

四路处理并不是向量间真正融合成一条 VNNI 指令，而是：

- 查询向量只加载一次；
- 建立 4 组独立累加器；
- 连续读取 4 × 128B 候选编码；
- 最后分别做 4 次水平归约。

这种设计减少了重复查询加载，但 `_mm512_reduce_add_epi32` 仍执行 4 次，水平归约仍是可继续优化的部分。

### 2.6 精确 f32 重排

SQ8 粗筛后仅保留 `(4 × top_k).max(40)` 个候选。基准的 `top_k=10`，因此固定重排 40 个向量：

```644:651:leaderboard/claude-fable-5-turn-1/src_best_qps/db.rs
let mut tk = TopK::new(k);
for (_, idx) in cand.into_vec() {
    let i = idx as usize;
    let d = dist128(q, &self.data[i * DIM..(i + 1) * DIM]);
    tk.push(d, self.ids[i]);
}
tk.into_sorted_results()
```

精排读取量约为：

```text
40 × 512B = 20 KB / query
```

相对于约 1.2 MB 的 SQ8 第一趟扫描很小，却能纠正量化距离造成的局部次序误差。

### 2.7 f32 AVX-512 距离核

精确重排、super-centroid 评分以及索引构建中的聚类距离使用完全展开的 AVX-512 L2 核：

```55:82:leaderboard/claude-fable-5-turn-1/src_best_qps/distance.rs
#[target_feature(enable = "avx512f")]
pub unsafe fn l2_sq_128_avx512(a: *const f32, b: *const f32) -> f32 {
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();

    let d0 = _mm512_sub_ps(_mm512_loadu_ps(a), _mm512_loadu_ps(b));
    acc0 = _mm512_fmadd_ps(d0, d0, acc0);
    // ... six more 16-float blocks ...
    let d7 = _mm512_sub_ps(_mm512_loadu_ps(a.add(112)), _mm512_loadu_ps(b.add(112)));
    acc3 = _mm512_fmadd_ps(d7, d7, acc3);

    let s01 = _mm512_add_ps(acc0, acc1);
    let s23 = _mm512_add_ps(acc2, acc3);
    _mm512_reduce_add_ps(_mm512_add_ps(s01, s23))
}
```

4 个独立累加器打断 FMA 依赖链；128 维固定长度完全展开，避免通用循环的边界检查和分支。

### 2.8 CSR 连续布局

全量向量按 IVF 列表重排到连续数组：

| 数据 | 作用 | 约占内存 |
|------|------|----------|
| `data: Vec<f32>` | 精确重排的原始向量 | 512 MB |
| `codes: Vec<i8>` | SQ8 第一趟扫描 | 128 MB |
| `ids: Vec<u64>` | 外部向量 ID | 8 MB |
| `norms: Vec<i32>` | SQ8 平方范数 | 4 MB |
| `cent_codes` | 8192 个量化 centroid | 1 MB |
| `offsets` / centroid norms / super 数据 | 列表边界与层级粗筛 | < 1 MB |

仅 `Ivf` 搜索索引约 **653 MB**。此外 `Store` 仍保留插入时的原始 f32 数据和 ID，约再占 520 MB，因此进程中核心向量数据合计约 **1.17 GB**。

这是一种明显以空间换吞吐的设计：重复保存原始向量避免了重排时的间接访问，也使每个 IVF 列表中的 f32 与 SQ8 数据都连续。

### 2.9 并发与索引生命周期

| 特性 | claude-fable-5 |
|------|-----------------|
| HTTP 查询并发 | benchmark 侧 concurrency=4 |
| 单查询内部并行 | 无 |
| 索引构建并行 | rayon，全局线程池固定 4 线程 |
| 索引建立时机 | 首次搜索惰性构建 |
| 并发控制 | `RwLock<Store>` + `RwLock<Option<Arc<Ivf>>>` |
| 更新策略 | insert/bulk_insert 后使索引失效，下次搜索重建 |
| SIMD 回退 | 运行时检测 VNNI；无 VNNI 时使用标量点积 |
| 编译优化 | `opt-level=3`、LTO、codegen-units=1 |

搜索本身保持单线程，让 4 个并发请求自然占用 4 个核心，避免在单查询内引入 rayon 调度和线程争用。这与基准的并发模型匹配。

## 三、性能瓶颈分析

### 3.1 Profiling 演进

| Profiling | 对应阶段 | 主要热点 |
|-----------|----------|----------|
| #001 | 1024 聚类、f32 IVF | `l2_sq_128_avx512` 两组样本合计约 56.8%；JSON 解析约 15% |
| #002 | SQ8 粗筛阶段 | f32 L2 54.99%，`pruned_nearest` 10.27%，u8 L2 1.27% |
| #003 | 两级中心粗筛 | f32 L2 54.71%，`pruned_nearest` 11.11% |
| #004 | 8192 聚类 | f32 L2 61.33%，`pruned_nearest` 11.32% |
| #005 | VNNI 候选扫描 | f32 L2 60.92%，`pruned_nearest` 11.21% |
| #006 | centroid VNNI | f32 L2 61.47%，`pruned_nearest` 11.38% |

这些 flamegraph **不能直接解释为在线查询中 f32 L2 占 61%**。`pruned_nearest` 明确出现在 profile 中，证明采样窗口包含首次查询触发的索引构建；而构建 8192 个 centroid、6 轮 K-Means 和 1M 向量分配会执行大量 f32 距离。因此最终 profile 的大部分 f32 热点很可能来自一次性建索引。

更可靠的在线查询工作量估算是：

- 128 次 super-centroid f32 L2；
- 约 1280 次 centroid SQ8/VNNI 评分；
- 约 9K～10K 次候选 SQ8/VNNI 评分；
- 40 次候选 f32 精排；
- 两次 `select_nth_unstable`；
- JSON 请求反序列化和响应序列化。

### 3.2 单查询内存流量估算

| 阶段 | 规模 | 主要数据量 |
|------|------|------------|
| Super 扫描 | 128 × 512B | ~64 KB |
| 细 centroid 评分 | ~1280 × 128B | ~160 KB |
| 候选 SQ8 扫描 | ~9277 × 128B | ~1.13 MB |
| 候选 norms | ~9277 × 4B | ~36 KB |
| f32 精排 | 40 × 512B | ~20 KB |
| **合计** | — | **约 1.4 MB/query** |

按 7998.93 QPS 粗略换算，核心扫描数据带宽约 11 GB/s，尚未计入缓存重复、ID、堆操作、HTTP/JSON 和索引结构访问。连续 CSR 布局与只有约 128 MB 的 SQ8 编码工作集，使缓存和预取能够发挥作用。

### 3.3 当前在线热点

在排除建索引采样污染后，最可能的在线瓶颈依次为：

1. **约 9K～10K 个 SQ8 候选扫描**：仍是最大内存流量与计算项。
2. **每候选四次候选中的水平归约**：x4 内核共享加载，但没有消除 4 次 `_mm512_reduce_add_epi32`。
3. **TopK 最大堆维护**：候选通过阈值后执行 O(log 40) 堆调整，存在分支和随机小数组访问。
4. **每查询临时分配**：centroid 候选 `Vec` 和两个 `TopK` 都会创建缓冲。
5. **JSON 解析**：早期 profile 中 serde 相关函数合计可达约 10%～15%，在搜索核加速后占比可能进一步上升。

## 四、Recall 与 QPS 的权衡

| 配置阶段 | QPS | Recall | 主要权衡 |
|----------|-----|--------|----------|
| 1024 IVF / f32 | 1303.73 | 0.9812 | 高 Recall，但扫描约 35K 原始向量 |
| 4096 IVF / SQ8 | 4377.38 | 0.9783 | 量化粗筛同时提升吞吐与 Recall |
| 4096 IVF / QSUPER=16 / nprobe=56 | 6162.69 | 0.9585 | 激进剪枝换取 24.5% QPS |
| 8192 IVF / QSUPER=22 / nprobe=88 | 7555.23 | 0.9605 | VNNI 后的稳健短测配置 |
| **8192 IVF / QSUPER=20 / nprobe=76** | **7998.93** | **0.9559** | **最终吞吐配置，Recall 余量 0.59pp** |

最终 Recall 损失主要可能来自两处：

1. super 层只选择 20/128 个分区，正确细 centroid 可能在第一层就被剪掉；
2. 只探测 76/8192 个 IVF 列表，约覆盖全量数据的 0.93%。

SQ8 本身不是主要损失来源，因为第一趟会保留 40 个候选并执行 f32 精排；只要真实 top-10 已进入这 40 个候选，最终距离就是精确的。

最终配置虽然通过门槛，但对数据分布和查询集变化较敏感。代码作者也意识到这一点，最后记录了将 `NPROBE` 提高到 92、`QSUPER` 提高到 22 的计划，只是由于工具调用耗尽并未落实。

## 五、与头部模型的关键差异

### 5.1 与 Kimi-K3：顺序扫描 vs 图导航

| 优化维度 | claude-fable-5 | Kimi-K3 |
|----------|-----------------|---------|
| 核心算法 | 两级 IVF | HNSW |
| 在线距离 | SQ8 VNNI 粗排 + f32 精排 | AVX-512 f32 精确距离 |
| 访问模式 | 连续扫描约 9K～10K 编码 | 随机访问少量图节点 |
| Recall | 0.9559 | 0.9683 |
| QPS | 7998.93 | 8583.88 |
| 主要代价 | 扫描带宽、量化与层级剪枝 | 建图成本、图内存、随机访问 |

Kimi-K3 比 claude-fable-5 快约 **7.31%**，同时 Recall 高 1.24 个百分点。这说明在当前数据集和硬件上，高质量 HNSW 图将访问节点数压得足够低，随机访问成本没有抵消其搜索范围优势。

### 5.2 与 qwen3.7-max-preview：SQ8 VNNI vs PQ ADC

| 优化维度 | claude-fable-5 | qwen3.7-max-preview |
|----------|-----------------|----------------------|
| 聚类结构 | 8192 centroid + 128 supers | 2048 centroid |
| 第一趟编码 | SQ8，128B/vector | PQ，16B/vector |
| 第一趟计算 | 128 维 VNNI 点积 | 16 次查表 + 加法 |
| 估算候选数 | ~9.3K | ~19.5K |
| 估算候选编码流量 | ~1.13 MB | ~0.30 MB |
| 精排候选 | 40 | 240～300 |
| QPS | **7998.93** | 6947.80 |
| Recall | 0.9559 | 0.9594 |

qwen 的单候选表示明显更紧凑，但 claude-fable-5 通过更细聚类将候选数压到约一半，并把精排规模从约 240 降到 40。再加上 VNNI 对 SIFT 字节型数据非常友好，最终吞吐反而高 15.13%。

两者的通用性也不同：

- PQ 对任意 f32 分布都可训练，但存在码本训练和近似误差；
- 当前 SQ8 使用全局 min/max，对值域均匀且接近字节整数的数据最有利；在异常值多或各维尺度差异大的数据上，量化分辨率可能下降。

### 5.3 与 GLM-5.2 / gpt-5.5-pro：同类 SQ8 路线的工程差异

claude-fable-5 与 GLM-5.2、gpt-5.5-pro 都采用“标量量化粗排 + f32 精排”，但进一步增加了：

- 8192 个细粒度 IVF centroid；
- 128 个 super-centroid 的层级粗筛；
- centroid 本身也使用 SQ8/VNNI 评分；
- 4 候选批量 VNNI；
- 软件预取；
- 仅 40 个精排候选。

因此它把同类路线从 4356～5385 QPS 推进到接近 8000 QPS。代价是结构更复杂、索引构建更重，且最终 Recall 参数更贴近门槛。

## 六、实现优劣总结

### 优势

- **两级 IVF 将 8192 centroid 的粗筛成本压到约 1280 个细中心**
- **SQ8 将第一趟候选数据从 512B 压到 128B**
- **候选向量和 centroid 均使用 AVX-512 VNNI**
- **x4 内核复用查询寄存器，并配合软件预取**
- **CSR 连续布局适合顺序扫描和硬件预取**
- **仅重排 40 个 f32 候选，精排开销约 20 KB/query**
- **单查询不启用内部并行，与 concurrency=4 的基准模型匹配**
- **保留无 VNNI 标量回退路径，功能上不锁死单一 CPU**
- **从 1303 到 7999 QPS 的优化路径连续且有 profile 驱动**

### 劣势

- **Recall 余量仅 0.59 个百分点**，参数对查询集和数据分布较敏感
- **全局 min/max SQ8 易受异常值影响**，跨数据集泛化风险高于逐维量化或 PQ
- **索引与原始 Store 重复保存 f32 数据**，核心向量内存约 1.17 GB
- **首次搜索同步构建索引**，会造成极高冷启动延迟
- **任意插入都会使整个索引失效**，不适合高频在线更新
- **profile 混入索引构建**，无法准确量化最终在线热点
- **每查询仍有多个 Vec/TopK 临时缓冲**
- **x4 VNNI 仍执行 4 次水平归约**，并未完全发挥跨向量批处理潜力
- `params_patch.txt` 记录的安全参数未真正应用，源码与意图存在不一致

## 七、进一步优化空间

### 7.1 分离构建与查询 profiling（优先级：P0）

当前 flamegraph 包含惰性索引构建，导致 `l2_sq_128_avx512` 占比被 K-Means 和全量分配严重放大。应先预热并确认索引已经构建，再单独采样 10K～100K 查询。

这是后续优化的前提，否则可能继续优化一次性构建热点，而不是 0.48 ms 的在线路径。

### 7.2 Thread-local 查询缓冲（优先级：P0）

为以下结构复用线程本地内存：

- 细 centroid 评分数组；
- top-40 候选堆；
- 最终 top-k 堆；
- 量化查询缓冲。

这可以减少每查询分配器调用和内存初始化。类似实现已在其他高性能 IVF 方案中证明有效，风险较低。

### 7.3 Block Top-K / 批量选择（优先级：P1）

当前每个可能进入 top-40 的候选都会执行分支和堆调整。可改为：

1. 每个 IVF 列表或固定大小 block 先写入连续 `(score, index)` 缓冲；
2. 使用 SIMD 阈值过滤；
3. 每处理若干 block 后用 `select_nth_unstable` 收缩到 top-40。

这能减少小堆的 O(log 40) 更新和分支失误，尤其适合约 10K 候选的固定规模扫描。

### 7.4 更深的跨向量 VNNI 批处理（优先级：P1）

当前 x4 内核主要复用查询加载，但每个候选仍独立水平归约。可尝试：

- 8～16 候选分块；
- 将数据重排为适合跨向量累加的 AoSoA；
- 延后水平归约；
- 使用多个独立 accumulator 隐藏 VNNI 延迟。

收益取决于归约与加载的实际占比，应在纯查询 profile 后决定。

### 7.5 更稳健的量化（优先级：P1）

全局单一 min/max 可替换为：

- 每维 min/max；
- 分组 scale；
- percentile clipping，避免少量异常值拉宽范围；
- residual SQ8，即量化 `x - centroid`。

Residual SQ8 尤其适合 IVF：同一列表内向量围绕 centroid 分布，残差值域通常更窄，可降低量化误差，从而减少 `NPROBE` 或精排候选数。

### 7.6 Recall 安全配置复测（优先级：P1）

应实际应用作者计划的 `NPROBE=92、QSUPER=22`，执行 10K 长测，并与当前 76/20 配置比较。预期 QPS 会下降，但 Recall 余量更适合稳定排行榜和真实部署。

还应进行多次重复测试，报告均值、标准差和最低 Recall，而不是只依赖单次峰值。

### 7.7 索引生命周期优化（优先级：P2）

若面向真实数据库而不只是只读 benchmark，应解决：

- 后台异步建索引；
- 构建完成后原子切换；
- 增量插入缓冲；
- 小增量 brute-force 与主索引结果合并；
- 避免每次 insert 使 1M 向量索引整体失效。

这类优化未必提高稳态 QPS，但会显著改善冷启动和在线更新可用性。

### 7.8 优化优先级建议

| 优先级 | 优化项 | 预期收益 | 风险 |
|--------|--------|----------|------|
| P0 | 纯查询 profiling | 定位真实瓶颈 | 低 |
| P0 | Thread-local 查询缓冲 | 3%～10% QPS | 低 |
| P1 | Block Top-K / 批量选择 | 5%～15% QPS | 中 |
| P1 | 跨向量 VNNI 深度批处理 | 5%～20% QPS | 中 |
| P1 | Residual / 分组 SQ8 | Recall 提升或减少 nprobe | 中 |
| P1 | 92/22 安全参数长测 | Recall 稳定性提升 | 低 |
| P2 | 异步与增量索引 | 改善可用性 | 高 |

上述收益为基于实现结构的工程估计，不应直接相加；实际结果需要纯查询 profile 和重复 benchmark 验证。

## 八、结论

claude-fable-5 在 turn-1 以 **7998.93 QPS、0.9559 Recall、0.477 ms 平均延迟和 0.742 ms P99 延迟**取得四份并行报告合并后排行榜快照的第二名，仅次于 Kimi-K3；它超过 qwen3.7-max-preview 15.13%、超过 Grok-4.5 28.65%，吞吐约为 gpt-5.6-sol-pro 的 2.40 倍。

其成功来自四个层次：

1. **算法层面**：用 8192 个细聚类减少单列表长度，再用 128 个 super-centroid 避免全量扫描细中心。
2. **数据层面**：用 SQ8 将第一趟候选从 512B 压缩到 128B，同时保留原始 f32 用于精排。
3. **指令层面**：候选与 centroid 统一使用 AVX-512 VNNI，候选扫描进一步采用 x4 批处理和预取。
4. **搜索策略**：仅探测 76 个列表并重排 40 个候选，把昂贵的精确计算压到很小范围。

整个优化轨迹中，最具决定性的变化是 #003 的 **SQ8 + f32 rerank**，单步将 QPS 翻倍；随后两级 IVF 和 VNNI 又把吞吐从 4377 推到接近 8000。与 qwen 的 PQ 路线相比，它没有追求最小编码，而是通过更细聚类、较少候选和更适合 SIFT 字节数据的 VNNI 内核取胜。

它目前最明显的问题不是吞吐，而是**稳健性**：Recall 只比门槛高 0.59 个百分点，最后计划提高探测参数却未真正写入源码；同时 profile 混入了索引构建，尚不能准确指出在线查询的剩余热点。下一步最合理的工作是先完成纯查询 profiling，再实际测试 92/22 安全参数、线程本地缓冲和 Block Top-K，在可重复的 Recall 余量下继续优化。