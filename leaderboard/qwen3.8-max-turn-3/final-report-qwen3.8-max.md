# Qwen3.8-Max 向量数据库基准测试分析报告

## 一、总览

本报告分析 KCores LLM Arena 向量数据库基准测试中 Qwen3.8-Max 正式版的最佳实现（turn-3），并沿用 qwen3.7-max-preview 详细报告的分析口径。

| 排名 | 模型 | 轮次 | QPS | Recall | 平均延迟 (ms) | P99 延迟 (ms) | 核心算法 |
|------|------|------|-----|--------|---------------|---------------|---------|
| 1 | **Kimi-K3** | **turn-1** | **8583.88** | **0.9683** | **0.44** | **0.72** | **HNSW + AVX-512 精确距离** |
| 2 | **claude-fable-5** | **turn-1** | **7998.93** | **0.9559** | **0.48** | **0.74** | **两级 IVF + SQ8 + AVX-512 VNNI + f32 rerank** |
| 3 | qwen3.7-max-preview | turn-1 | 6947.80 | 0.9594 | 0.54 | 0.89 | IVF + Product Quantization (ADC) |
| 4 | Grok-4.5 | turn-3 | 6217.59 | 0.9521 | 0.61 | 1.40 | IVF + Product Quantization (ADC) + f32 rerank |
| 5 | **Qwen3.8-Max** | **turn-3** | **6101.21** | **0.9630** | **0.64** | **1.09** | **HNSW + AVX-512 + diversity heuristic** |
| 6 | GLM-5.2-preview | turn-2 | 5385.26 | 0.9505 | 0.71 | 1.45 | IVF + u8 标量量化 + f32 rerank |
| 7 | Qwen3.8-Max-Preview | turn-3 | 4766.54 | 0.9653 | 0.80 | 1.41 | IVF + SQ8 + f32 rerank |
| 8 | gpt-5.5-pro | turn-2 | 4356.70 | 0.9552 | 0.90 | 1.84 | IVF + u8 量化 + f32 rerank |
| 9 | GLM-5.1 | turn-2 | 3989.01 | 0.9548 | 0.98 | 2.08 | IVF + 8-bit 标量量化两趟 |
| 10 | claude-opus-4.6 | turn-1 | 3547.70 | 0.9590 | 1.11 | 1.84 | IVF（16384 聚类，单趟 f32） |
| 11 | gpt-5.4-pro | turn-1 | 3090.54 | 0.9597 | — | — | IVF |
| 12 | gemini-3-pro-preview | turn-3 | 1970.50 | 0.9534 | — | — | IVF |
| 13 | pony-alpha-2 (GLM-5-Turbo) | turn-3 | 923.72 | 0.9846 | 4.28 | 7.50 | IVF（单趟 f32） |
| 14 | gpt-5.3-codex | turn-1 | 860.31 | 0.9569 | — | — | IVF |
| 15 | kimi-k2.5 | turn-2 | 290.13 | 0.9643 | 13.70 | 36.80 | — |
| 16 | GLM-5 | turn-3 | 54.69 | 0.9994 | 72.94 | 160.96 | Brute Force |

合并 Kimi-K3 与 claude-fable-5 的数据后，Qwen3.8-Max 的峰值 **6101.21 QPS** 位列该排行榜快照第五。它比 Preview 版高 **28.0%**，比 gpt-5.5-pro 高 **40.0%**；但 Kimi-K3 比它高 **40.7%**，claude-fable-5 比它高 **31.1%**，qwen3.7-max-preview 比它高 **13.9%**。其中 Kimi-K3 与 Qwen3.8-Max 同为 HNSW + 原始 f32 精确距离，却同时取得更高吞吐和更高 Recall，是本报告新增对比的重点。

### 1.1 核心论点

Qwen3.8-Max 正式版与 Preview 版走了完全不同的路线：它没有沿用 IVF + SQ8，而是实现了一个面向在线插入的 **HNSW 分层近邻图**。其性能来自四个相互配合的设计：

- `M=16`、`M0=32`、`EF_CONSTRUCTION=200` 构建稀疏但可导航的多层图；
- 使用 hnswlib 风格的 **diversity heuristic（多样性邻居选择）**，把简单最近邻连边时约 0.885 的 Recall 瓶颈提升到 0.96～0.99；
- 查询时仅用 `EF_SEARCH=128` 的 layer-0 beam search，避免 IVF 对数万候选的连续扫描；
- 用 AVX-512 双累加器计算完整 f32 L2，并对即将访问的离散向量做软件预取。

峰值版本在 4 路请求并发下达到 **6101.21 QPS、0.9630 Recall、0.635 ms 平均延迟和 1.090 ms P99**。这说明高质量图结构可用少量随机距离计算换取极高吞吐，即使它没有使用任何向量量化。

不过，“使用 HNSW”并不自动意味着相同性能。Kimi-K3 在同样的 `M=16/M0=32` 下，通过随机化插入顺序、更严格的双向多样性裁剪和更高质量的建图，把在线 `efSearch` 降到 70；Qwen 峰值仍需 `ef=128`。Kimi 的 beam 宽度低 **45.3%**，因此通常会维护更小的结果堆、展开更少的图节点并计算更少的完整 f32 距离。仓库没有记录两者每查询实际访问节点数，所以这是一项由参数、源码和 profiling 共同支持的主因判断，而不是精确的耗时分解。

### 1.2 QPS 迭代过程

turn-3 使用了全部 50 次 tool calls，保存了 4 次正式 benchmark；此前还进行了多轮 correctness test、超时实验和图质量诊断：

| Benchmark | QPS | Recall | 查询数 | 关键配置 | 关键变化 |
|-----------|-----|--------|--------|---------|---------|
| #001 | 3612.53 | 0.9810 | 1K | HNSW，ef=256，8 landmarks | 首个通过门槛的高质量图搜索配置 |
| **#002** | **6101.21** | **0.9630** | **1K** | **HNSW，ef=128，单入口** | **移除 landmarks、减半 beam，峰值最佳成绩** |
| #003 | 4789.89 | 0.9749 | 1K | HNSW，ef=192，4 landmarks，邻接预取 | 增加 Recall 余量，吞吐下降 21.5% |
| #004 | 4610.56 | 0.9759 | 10K | 与 #003 相同 | 10K 查询长测，确认稳健 Recall |

在正式 benchmark 之前，优化过程经历了更关键的 correctness 演进：

| 阶段 | Recall | 关键配置或发现 |
|------|--------|----------------|
| 初始 HNSW | 0.800 | `ef_construction=80`、`ef_search=64`，图质量不足 |
| 增大构建与搜索宽度 | 0.874～0.888 | 即使 `ef_search` 提至 1024，Recall 仍基本不再增长 |
| Brute Force 验证 | 0.999 | 证明数据加载、距离函数和评测口径正确 |
| 大图参数实验 | 超时 | `M=32/M0=64` 或 `M=24/M0=48` 构建代价超过限制 |
| **引入 diversity heuristic** | **0.999（100-query correctness）** | **修复图的可导航性，而非继续盲目扩大 beam** |
| 参数回调 | 0.988 | `M=16/M0=32`、`ef_construction=200`、`ef_search=256` |
| 峰值 benchmark | 0.963 | `ef_search=128`，移除额外入口 |

真正的架构突破不是 AVX-512，也不是把 `ef_search` 一路调大，而是识别出 **Recall 受图连边质量限制**。简单选择距离最近的邻居会形成局部高度冗余的边；多样性启发式保留跨方向、跨区域的连接后，图才具备 HNSW 所需的“小世界”导航能力。

> 仓库中的 `src_best_qps/` 对应峰值 #002（`EF_SEARCH=128`、无 landmarks，6101.21 QPS）；`src/` 对应最终 #003/#004 的稳健配置（`EF_SEARCH=192`、4 landmarks，10K 长测 4610.56 QPS）。两者共享同一 HNSW 图构建算法，区别主要在查询 beam 宽度、入口数量、visited 标记宽度和额外邻接预取。

## 二、核心架构分析

### 2.1 核心架构：HNSW 分层近邻图

**索引构建流程**：

```
按插入顺序接收 1M 个 128-dim f32 向量
    │
    ├─ 用确定性 xorshift RNG 为新节点生成随机层级
    │     P(level >= l) 约为 M^-l，最高层限制为 12
    │
    ├─ 从全局 entry point 在高层做 greedy descent
    │     每层不断移动到更接近新向量的邻居
    │
    ├─ 从 min(new_level, max_level) 向 layer 0 逐层构建
    │     每层执行 ef_construction=200 的 beam search
    │
    ├─ 用 diversity heuristic 选择邻居
    │     上层最多 M=16，layer 0 最多 M0=32
    │
    ├─ 写入新节点的正向边
    │     同时向已有邻居插入反向边并保持有序
    │
    └─ 若新节点层级更高，更新全局 entry point
```

**峰值配置搜索流程**：

```
查询向量 q（128-dim f32）
    │
    ├─ 从最高层 entry point 开始
    │     在每个上层执行 greedy descent
    │
    ├─ 到达 layer 0 后执行 ef=128 的 best-first beam search
    │     cand：按最近距离弹出的最小堆
    │     res：保留当前 128 个最佳节点的最大堆
    │
    ├─ generation-stamped visited 数组去重
    │     无需每查询清空 1M 个标记
    │
    ├─ 对离散候选向量做 AVX-512 精确 L2
    │     并提前 3 个邻居预取完整 512-byte 向量
    │
    └─ 将 res 排序后返回精确距离最小的 top-10
```

HNSW 与排行榜主流 IVF 路线的根本差异是：IVF 先通过聚类缩小范围，再顺序扫描一个较大的候选集合；HNSW 则沿图边进行自适应探索，访问量取决于局部图结构和 beam 宽度。前者访问连续、容易吃满 SIMD 和内存带宽；后者访问离散，但候选数可以少得多。

### 2.2 决定性创新：多样性邻居选择

Qwen3.8-Max 的早期实现直接保留距离新节点最近的 M 个候选。这种策略看似合理，却会让邻居集中在同一局部方向，产生大量重复连接，导致图中缺少横跨不同区域的长边。实测中，即使将 `ef_search` 从 256 提高到 1024、再加入 32 个 landmarks，Recall 仍停留在约 0.888。

最终实现采用 HNSW 经典的 Relative Neighborhood Graph 风格启发式：

```246:275:leaderboard/qwen3.8-max-turn-3/src_best_qps/db.rs
fn select_heuristic(&self, cands: &[Item], m_max: usize, sel: &mut Vec<Item>) {
    sel.clear();
    for &c in cands {
        if sel.len() >= m_max {
            break;
        }
        let mut ok = true;
        for &s in sel.iter() {
            if self.dist_pair(c.n, s.n) < c.d {
                ok = false;
                break;
            }
        }
        if ok {
            sel.push(c);
        }
    }
    // ... top up with nearest unused candidates ...
}
```

对候选 `c`，如果它与某个已选邻居 `s` 的距离小于它与新节点的距离，就说明 `c` 可经由 `s` 触达、方向冗余，因此拒绝这条边。保留下来的邻居在几何方向上更加分散，显著改善图的全局可导航性。

这是本次测试最重要的工程结论：**图 ANN 的 Recall 不能只靠扩大 `ef_search` 补救；当图本身连接质量差时，更宽的 beam 只会反复探索同一个低质量连通区域。**

### 2.3 Layer-0 Beam Search

峰值版本使用两个堆维护 best-first search：

```321:353:leaderboard/qwen3.8-max-turn-3/src_best_qps/db.rs
while let Some(&Reverse(c)) = cand.peek() {
    if res.len() >= ef {
        if let Some(&top) = res.peek() {
            if c > top {
                break;
            }
        }
    }
    let Reverse(c) = cand.pop().unwrap();
    let nbrs = self.neighbors_at(c.n, layer);
    let len = nbrs.len();
    let mut i = 0usize;
    while i < len {
        let nb = nbrs[i];
        if i + 3 < len {
            distance::prefetch_vec(self.vec_ptr(nbrs[i + 3]));
        }
        if visited[nb as usize] != gen {
            visited[nb as usize] = gen;
            let it = Item {
                d: self.dist_ptr(q, nb),
                n: nb,
            };
            if res.len() < ef || it < *res.peek().unwrap() {
                cand.push(Reverse(it));
                res.push(it);
                if res.len() > ef {
                    res.pop();
                }
            }
        }
        i += 1;
    }
}
```

- `cand` 是最小堆语义，优先展开当前最近候选；
- `res` 是容量为 `ef` 的最大堆，堆顶表示当前结果边界；
- 当最近待展开候选已经比结果集中最远节点更差时提前终止；
- 峰值 `ef=128`，最终只需从排序后的结果中取 top-10。

该设计的代价主要来自随机向量读取、AVX-512 距离计算、堆操作和 visited 检查。它不需要量化误差修复或第二阶段 rerank，因为图上每次比较都使用原始 f32 精确距离。

### 2.4 Generation-stamped Thread-local Scratch

若每次查询都清空 1M 大小的 `visited` 数组，仅标记初始化就会产生显著固定开销。峰值实现为每个工作线程维护独立 scratch，并使用 generation 计数：

```41:78:leaderboard/qwen3.8-max-turn-3/src_best_qps/db.rs
struct Scratch {
    visited: Vec<u32>,
    gen: u32,
    cand: BinaryHeap<Reverse<Item>>,
    res: BinaryHeap<Item>,
    out: Vec<Item>,
    sel: Vec<Item>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::new());
}
```

每次查询只递增 `gen`，节点被访问时写入当前 generation。这样既把初始化从 O(N) 降为 O(1)，也让 4 个请求线程之间不共享堆、结果缓冲或 visited 状态，避免锁竞争和频繁内存分配。

`src/` 的最终稳健版本进一步把 generation 从 `u32` 压为 `u8`，将 visited 数组从约 4 MB/线程降至约 1 MB/线程；代价是每 254 次查询需要全量清零一次。峰值 `src_best_qps/` 仍使用 `u32`，因此 6101.21 QPS 不能归因于这项后续优化。

### 2.5 AVX-512 精确距离与软件预取

所有图构建和图搜索距离都使用原始 f32 L2。核心函数以两个 ZMM 累加器处理 128 维向量：

```28:61:leaderboard/qwen3.8-max-turn-3/src_best_qps/distance.rs
#[target_feature(enable = "avx512f")]
pub unsafe fn l2_sqr_avx512(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        let d0 = _mm512_sub_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)));
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        let d1 = _mm512_sub_ps(_mm512_loadu_ps(a.add(i + 16)), _mm512_loadu_ps(b.add(i + 16)));
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);
        i += 32;
    }
    while i + 16 <= n {
        let a0 = _mm512_loadu_ps(a.add(i));
        let b0 = _mm512_loadu_ps(b.add(i));
        let d0 = _mm512_sub_ps(a0, b0);
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        i += 16;
    }
    let mut s = _mm512_reduce_add_ps(acc0) + _mm512_reduce_add_ps(acc1);
    while i < n {
        let d = *a.add(i) - *b.add(i);
        s += d * d;
        i += 1;
    }
    s
}
```

128 维恰好需要 8 次 64-byte 向量加载。双累加器打断 FMA 依赖链，最后再归约求和。搜索还会提前 3 个邻居调用 `prefetch_vec`，一次发出 8 条 cache-line 预取，覆盖整个 512-byte 向量。

需要注意：公开的 `l2_distance` 包装函数会运行时检测 AVX-512，但 HNSW 热路径 `dist_ptr` 直接调用 `l2_sqr_avx512`。因此该最佳实现实际上要求运行 CPU 支持 AVX-512F；标量 fallback 并未覆盖核心图搜索路径。

### 2.6 图数据布局与内存

| 数据结构 | 逻辑规模（1M 向量） | 估算内存 |
|----------|----------------------|---------|
| 原始 f32 向量 `data` | 1M × 128 × 4 B | ~512 MB |
| 外部 ID `ids` | 1M × 8 B | ~8 MB |
| 节点层级 `levels` | 1M × 4 B | ~4 MB |
| layer-0 邻居 `l0` | 1M × 32 × 4 B | ~128 MB |
| layer-0 边距离 `l0d` | 1M × 32 × 4 B | ~128 MB |
| layer-0 邻居数 `cnt0` | 1M × 1 B | ~1 MB |
| 上层偏移 `hi_off` | 1M × 4 B | ~4 MB |
| 上层邻居与距离 | 依随机层级而定 | 约 9～16 MB |
| **逻辑数据合计** |  | **约 794～801 MB** |

其布局具有两个特点：

- 向量连续存储，因此节点 ID 可直接换算为 `data` 偏移；
- layer 0 使用固定 stride=32 的平铺数组，邻接表定位无指针追逐，但图遍历访问的节点 ID 本身仍是随机的。

与 IVFPQ 相比，HNSW 没有压缩向量，且还要保存图边和边距离，内存明显更高；但它支持真正的逐条在线插入，不需要在首次搜索时离线训练聚类或全量重排数据。

### 2.7 在线插入与反向边维护

Qwen3.8-Max 直接在 `insert`/`bulk_insert` 中构建图。新节点完成正向邻居选择后，会向每个邻居添加反向边。每条邻接表始终按 `(distance, node_id)` 有序，满容量时先与最远边比较，再用 O(M) 的数组移动完成插入。

由于边距离在正向搜索时已经得到，`add_reverse` 直接复用 `d_new`，无需为反向边重新计算向量距离。对 `M0=32` 的小数组，线性移动通常比引入复杂容器更划算。

这一设计的优势是索引始终可查询；劣势是 bulk insert 仍逐条串行执行 HNSW 构建，并在整个批次期间持有写锁。它适合本测试的一次性加载，但尚未针对并行建图或读写并发优化。

### 2.8 并发与编译优化

| 特性 | Qwen3.8-Max |
|------|-------------|
| 并发控制 | `std::sync::RwLock` |
| 索引构建 | `bulk_insert` 内逐条、串行在线构建 |
| 单次搜索 | 单线程 HNSW 图遍历 |
| 请求并发 | HTTP benchmark 的 4 路并发 |
| 查询临时区 | `thread_local!` 独立复用 |
| SIMD | AVX-512F + FMA |
| 软件预取 | 邻居向量提前 3 项、每向量 8 条 cache line |
| 编译 | `opt-level=3`（release 默认）、LTO、`codegen-units=1` |

读查询只持有 `RwLock` 共享读锁，4 个 benchmark 线程可并行搜索；每个线程拥有自己的 visited、堆和缓冲区，因此热路径中没有共享可变状态。

## 三、性能瓶颈分析

### 3.1 Profiling 结果

profiling 在峰值 #002 之后、引入 #003 的 landmarks 和邻接预取之前生成，因此能够较准确地反映 `src_best_qps/` 搜索路径：

| 热点函数 | 占比 | 含义 |
|----------|------|------|
| `distance::l2_sqr_avx512` | **58.28%** | 离散候选的 128 维精确 f32 L2 |
| `db::Hnsw::search_layer` | **36.13%** | 堆维护、visited、邻接遍历与终止判断 |
| `db::Hnsw::add` | 1.76% | profiling 窗口中的少量构建活动 |

前两项合计 **94.41%**，热点高度集中。与 Qwen3.8-Max-Preview 的 SQ8 路线不同，正式版的主成本不是扫描大量压缩编码，而是：

1. 图访问造成的随机原始向量读取；
2. 每个已访问节点的 128 维精确 L2；
3. `BinaryHeap` 的比较、分支和维护；
4. visited 数组与邻接表的随机访问。

### 3.2 峰值配置的性能解释

HNSW 的每查询访问节点数没有被日志直接记录，因此不能像 IVF 一样精确计算候选流量。可以确定的是，每次候选距离都要读取完整 512-byte 向量；若一次查询计算 500～1000 个离散候选，单向量读取量约为 0.24～0.49 MB，但随机访问会造成更高的 cache miss 成本。

6101 QPS 能成立的原因不是单次距离比 PQ 更便宜——事实上完整 f32 L2 明显更贵——而是图导航把距离计算次数压到了很低的数量级。profiling 中距离核仍占 58.28%，说明继续降低每节点距离成本会直接转化为吞吐收益。

### 3.3 峰值结果的统计边界

峰值 #002 只运行了 **1000 queries**，而最终 10K 长测使用了另一套更保守配置：

- 峰值：6101.21 QPS / 0.9630 Recall / ef=128 / 单入口；
- 10K 稳健配置：4610.56 QPS / 0.9759 Recall / ef=192 / 4 landmarks。

因此可以把 6101.21 作为排行榜规定下的最佳通过门槛成绩，但不能据此声称同一配置已经完成 10K 稳态验证。要确认峰值配置的长期吞吐与 Recall，仍应直接对 `src_best_qps/` 运行 10K 或更长 benchmark。

## 四、Recall 与 QPS 的权衡

| 配置 | QPS | Recall | 平均延迟 | P99 | 结论 |
|------|-----|--------|---------|-----|------|
| HNSW / ef=256 / 8 landmarks | 3612.53 | 0.9810 | 1.09 ms | 1.95 ms | 高 Recall 初始配置 |
| **HNSW / ef=128 / 单入口** | **6101.21** | **0.9630** | **0.64 ms** | **1.09 ms** | **峰值最佳配置** |
| HNSW / ef=192 / 4 landmarks | 4789.89 | 0.9749 | 0.81 ms | 1.64 ms | 1K 稳健配置 |
| HNSW / ef=192 / 4 landmarks | 4610.56 | 0.9759 | 0.84 ms | 1.44 ms | 10K 长测 |

峰值 Recall 比 0.95 门槛高 **0.0130，即 1.30 个百分点**。从 #001 到 #002：

- `ef` 从 256 减至 128；
- 移除 8 个额外 landmarks，只保留 HNSW 高层下降得到的入口；
- QPS 提升 68.9%；
- Recall 下降 1.80 个百分点，但仍通过门槛。

#003 相对 #002 将 `ef` 提至 192 并增加 4 个 landmarks，Recall 提升 1.19 个百分点，QPS 下降 21.5%。这表明 `EF_SEARCH` 是最主要的速度/质量旋钮，landmarks 则用于降低单入口落入不佳区域的风险。

## 五、与 Kimi-K3、claude-fable-5 及其他头部实现的关键差异

### 5.1 同为 HNSW，为什么 Kimi-K3 更快？

| 优化维度 | Kimi-K3 | Qwen3.8-Max |
|----------|---------|-------------|
| 核心索引 | HNSW | HNSW |
| `M / M0` | 16 / 32 | 16 / 32 |
| `efConstruction` | 140 | 200 |
| **峰值 `efSearch`** | **70** | **128** |
| 批量插入顺序 | **固定种子随机打乱** | 保持输入顺序 |
| 新节点正向边 | diversity heuristic，不强制补满 | diversity heuristic，未满时用最近邻补满 |
| 已有节点反向边溢出 | **重新执行完整 diversity heuristic** | **只按距离保留最近 M 个** |
| 向量存储 | 连续 `[f32; 128]` | 连续 `Vec<f32>` |
| 图布局 | 每节点嵌套 `Vec` | 固定 stride 平铺数组 |
| visited | 全局 `AtomicU64` epoch | thread-local `u32` generation |
| 锁 | `parking_lot::RwLock` | `std::sync::RwLock` |
| 距离核 | AVX-512 双累加器、每次运行时分派 | AVX-512 双累加器、热路径直接调用 |
| 软件预取 | 无显式向量预取 | 提前 3 个邻居预取完整向量 |
| 最佳测试规模 | **10K queries** | **1K queries** |
| QPS | **8583.88** | 6101.21 |
| Recall | **0.9683** | 0.9630 |

Kimi-K3 比 Qwen3.8-Max 高 **40.7% QPS**，Recall 还高 **0.53 个百分点**。从源码看，主因不是距离核更强，也不是图布局更紧凑——这两点反而是 Qwen 更有优势；真正拉开差距的是 **Kimi 构建出了能用更窄 beam 搜索的图**。

#### 原因一：Kimi 将 `efSearch` 从 128 压到 70

`efSearch` 是 HNSW 最直接的在线成本旋钮。它不是“实际只访问 70/128 个节点”，但决定结果堆容量、搜索边界和通常需要展开的图范围。Kimi 的 `efSearch=70` 比 Qwen 的 128 低 **45.3%**，意味着：

- 结果最大堆更小，push/pop 和比较更少；
- 早停边界更紧，更容易提前结束；
- 通常展开更少节点；
- 因而执行更少的 512-byte 随机向量读取和 128 维 AVX-512 L2。

两份 profiling 也支持这一解释：Kimi 的距离核与 `search_layer` 合计占 88.45%，Qwen 对应两项合计占 94.41%。只要图质量允许降低 beam，几乎所有主要热点都会同步下降。

#### 原因二：Kimi 在 bulk insert 前随机打乱向量

Kimi 使用固定种子随机打乱插入顺序：

```84:109:leaderboard/Kimi-K3-turn-1/src_best_qps/db.rs
pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
    let mut data: Vec<(u64, [f32; DIM])> = vectors
        .into_iter()
        // ... validate and convert vectors ...
        .collect();
    {
        let inner = self.inner.read();
        let mut rng = inner.rng.lock();
        data.shuffle(&mut *rng);
    }
    let mut inner = self.inner.write();
    for (id, vec) in data {
        inner.insert(id, vec);
    }
    count
}
```

Qwen 则按输入数据的原始顺序逐条插入。HNSW 是增量构图算法，早期节点会影响后续入口、层级骨架和局部连接；如果数据顺序带有类别或分布相关性，保持原顺序可能形成局部偏置。固定随机打乱通常能让各阶段插入的数据更接近总体分布，在不牺牲可复现性的前提下改善全局图质量。

这项影响没有独立 A/B benchmark，不能单独量化，但它是两份实现中明确且有算法意义的差异。

#### 原因三：Kimi 对溢出的反向边也执行多样性裁剪

Kimi 在给已有邻居添加反向边后，如果邻接表超过容量，会重新计算候选距离并再次调用 `select_neighbors`：

```217:227:leaderboard/Kimi-K3-turn-1/src_best_qps/db.rs
for &nb in &selected {
    let old: Vec<u32> = self.graph[nb as usize].neighbors[l].clone();
    if old.len() > max_deg {
        let mut candidates: Vec<(f32, u32)> = old
            .iter()
            .map(|&x| (self.dist_idx(nb, x), x))
            .collect();
        candidates.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let pruned = self.select_neighbors(&candidates, max_deg);
        self.graph[nb as usize].neighbors[l] = pruned;
    }
}
```

Qwen 的 `add_reverse` 为降低构建成本，只维护按 `(distance, id)` 排序的固定数组；满容量后保留最近 M 个，不重新执行方向多样性判断。这会让反向邻接表更容易集中在局部密集方向，降低远距离导航边的比例。

此外，Qwen 的正向 `select_heuristic` 在多样性筛选不足 M 个时，会用最近的未选候选补满；Kimi 不强制补满。Kimi 因而可能得到**更稀疏但方向更分散**的图：每次展开的邻居可能更少，却更有导航价值。这可以同时解释更低的 `efSearch` 与更高的 Recall。

#### 原因四：Kimi 把更多评分成本前移到建图阶段

Kimi 的完整调参轨迹从 `efConstruction=40 / efSearch=160` 移动到 `140 / 70`，QPS 从 5486.60 提升到 8583.88，Recall 也从 0.9601 提升到 0.9683。它明确用接近 8 分钟的单线程建图换取更低在线成本。

Qwen 虽然使用更高的 `efConstruction=200`，但由于插入顺序、反向边裁剪和强制补满策略不同，单纯扩大构建 beam 没有转化为同等质量的图。**`efConstruction` 不是图质量的唯一指标；候选如何筛选、反向边如何裁剪、数据按什么顺序插入同样关键。**

#### 不是主因的差异

以下差异不能解释 Kimi 的 40.7% 优势，甚至理论上更有利于 Qwen：

- Qwen 使用 thread-local 非原子 visited；Kimi 使用共享 `AtomicU64`，存在额外原子访问与并发覆盖；
- Qwen 邻接表为固定 stride 平铺布局；Kimi 使用 `Vec<Node> + Vec<Vec<u32>>`，指针追逐更多；
- Qwen 热路径直接调用固定 AVX-512 函数；Kimi 每次距离调用会做运行时 CPU 特性检测；
- Qwen 有显式向量预取；Kimi 没有；
- Qwen 的峰值来自 1K 短测，而 Kimi 的 8583.88 来自 10K 长测，因此 Kimi 的领先不能用短测偶然峰值解释。

这些反例进一步表明：**Kimi 的主要优势来自更少的图搜索工作量，而不是单次节点处理更便宜。** 最可靠的验证方式是在两份实现中加入相同计数器，记录每查询 visited 节点数、距离计算数、堆 push/pop 数和实际邻接度分布。

### 5.2 与 claude-fable-5：图导航 vs 两级 IVF + VNNI

| 优化维度 | Kimi-K3 | claude-fable-5 | Qwen3.8-Max |
|----------|---------|-----------------|-------------|
| 核心算法 | HNSW | 两级 IVF（8192 centroids + 128 supers） | HNSW |
| 候选发现 | 图导航，ef=70 | 20 个 super → 76 个 IVF 列表 | 图导航，ef=128 |
| 第一趟向量 | 原始 f32，512 B | SQ8，128 B | 原始 f32，512 B |
| 第一趟距离 | AVX-512 f32 L2 | AVX-512 VNNI u8×i8 | AVX-512 f32 L2 |
| 估算候选量 | 未记录，少量随机节点 | 约 9K～10K 连续编码 | 未记录，少量随机节点 |
| f32 精排 | 不需要 | 40 个候选 | 不需要 |
| 索引构建 | 近 8 分钟顺序建图 | rayon 并行构建，两级聚类 | 顺序在线建图 |
| 在线更新 | 支持但昂贵 | 插入后全量索引失效 | 支持但昂贵 |
| Recall | **0.9683** | 0.9559 | 0.9630 |
| QPS | **8583.88** | **7998.93** | 6101.21 |

claude-fable-5 比 Qwen3.8-Max 高 **31.1%**，但 Recall 低 **0.71 个百分点**。它并非 HNSW，而是把两级 IVF、SQ8、VNNI x4 批处理和 40 候选 f32 精排组合起来：

- 128 个 super-centroid 将细中心评分范围缩到约 1280 个；
- 8192 个细聚类把候选扫描压到约 9K～10K；
- 每候选只读 128 B SQ8 编码，并用两次 64-byte VNNI 点积；
- 只对最终 40 个候选读取原始 f32。

Fable 的优势来自对 SIFT1M 字节型数据和 AVX-512 VNNI 的高度适配，以及连续 CSR 扫描；代价是 Recall 仅比门槛高 0.59 个百分点、内存约 1.17 GB、首次搜索冷启动重建昂贵，且不适合频繁在线更新。

### 5.3 五种头部路线的总体比较

| 模型 | 核心路线 | 主要取胜手段 | QPS | Recall |
|------|----------|--------------|-----|--------|
| Kimi-K3 | HNSW + f32 | 高质量图 + ef=70 | **8583.88** | **0.9683** |
| claude-fable-5 | 两级 IVF + SQ8 | 细聚类 + VNNI x4 + 40 rerank | 7998.93 | 0.9559 |
| qwen3.7-max-preview | IVF + PQ/ADC | 16 B 编码 + 查表距离 | 6947.80 | 0.9594 |
| Grok-4.5 | IVF + PQ/ADC | PQ 粗排 + f32 rerank | 6217.59 | 0.9521 |
| Qwen3.8-Max | HNSW + f32 | 图导航 + AVX-512 + 预取 | 6101.21 | 0.9630 |

这些结果说明算法标签本身不足以预测性能：

- **HNSW** 的关键是图质量能否支撑很低的 `efSearch`；
- **SQ8** 编码虽比 PQ 宽 8 倍，但可凭更少候选和 VNNI 指令反超；
- **PQ** 单候选最便宜，但聚类粗筛、候选数量和重排深度仍决定总成本；
- 构建时间不计入 QPS 时，把更多成本前移到高质量索引构建通常更有利。

## 六、实现优劣总结

### 优势

- **图结构选型有效**：正式版通过 HNSW 在不量化的情况下达到 6101 QPS
- **diversity heuristic 是决定性修复**：将约 0.885 的图质量瓶颈提升至 0.96～0.99
- **支持真正在线插入**：无需 IVF/PQ 的全量训练和重建
- **AVX-512 双累加器**：完整 128 维 f32 L2 的实现紧凑高效
- **generation-stamped visited**：避免每查询清空 1M 标记
- **thread-local scratch 复用**：堆、结果和 visited 无跨线程共享，也无每请求大对象分配
- **连续向量与固定 stride 邻接布局**：节点定位简单，无对象级指针追逐
- **反向边复用已算距离**：维护双向可导航性时不重复计算 L2
- **确定性全序**：距离相同时用节点 ID 打破平局，降低结果不稳定性
- **参数探索有诊断价值**：通过 brute force、landmarks 和超宽 beam 实验证明瓶颈在建图质量

### 劣势

- **峰值仅为 1K 查询结果**：`src_best_qps` 未完成相同配置的 10K 长测
- **Recall 余量有限**：峰值只高于门槛 1.30 个百分点
- **完整 f32 随机读取**：每访问节点读取 512 B，内存延迟难以用连续带宽掩盖
- **距离核占 58.28%**：未使用 SQ8/PQ 降低图搜索中的向量读取和算术
- **堆与图遍历占 36.13%**：`BinaryHeap`、分支和随机邻接访问仍是第二大热点
- **峰值实现 visited 为 u32**：4 路并发约需 16 MB visited；最终版虽改为 u8，但不属于峰值结果
- **强依赖 AVX-512F**：HNSW 热路径绕过运行时检测，非 AVX-512 CPU 可能非法指令崩溃
- **bulk insert 串行**：逐条 HNSW 构建且全程持有写锁，建图吞吐与读写并发受限
- **反向边采用最近距离裁剪**：未对满邻接表重新运行完整 diversity heuristic，图质量仍可能次优
- **内存占用约 0.8 GB**：保存原始向量、layer-0 边和边距离，无压缩

## 七、进一步优化空间分析

### 7.1 对峰值配置执行 10K+ 稳态验证（优先级：P0）

首先应直接测试 `src_best_qps/` 的 ef=128 单入口配置，确认 6101 QPS 和 0.963 Recall 在 10K 查询下是否稳定。若 Recall 仍通过门槛，才能把峰值视为稳健可复现成绩；若下降，则应在 ef=128～192 之间做更细粒度搜索。

验证基线后，应优先复现 Kimi-K3 中最可能改善图质量的三项策略，并逐项 A/B：

1. bulk insert 前使用固定种子随机打乱向量；
2. 反向边溢出时重新执行 diversity heuristic，而非只保留最近邻；
3. 取消正向 diversity 筛选后的强制补满，允许更稀疏的邻接表。

每项实验都应同时记录 10K QPS、Recall、平均实际度数、每查询 visited 节点数、距离计算数和堆操作数。目标不是直接照搬 Kimi 参数，而是确认能否在维持 Recall 的同时将 `efSearch` 从 128 降至 96、80 或 70。

### 7.2 图内向量 SQ8（收益：高，风险：中）

profiling 显示 58.28% 时间在 f32 L2。可为 HNSW 节点额外保存 128-byte SQ8 编码，在图导航和 beam 扩展中用 SQ8 近似距离，仅对最终 ef 候选或 top-N 做 f32 精排。

该方案可将随机向量读取量从 512 B 降到 128 B，并保留 HNSW 的低候选数优势。风险在于近似距离会改变图遍历路径，Recall 损失可能比 IVF 粗排更敏感，需要联合调高 ef 或做双表示导航。

### 7.3 批量距离与邻居展开（收益：中高，风险：中）

当前每个邻居单独调用距离核。可在展开一个节点时先收集未访问邻居，再按节点 ID 或内存地址排序/分组，批量预取并计算距离；也可一次交错处理多个候选向量，以更好隐藏随机内存延迟。

### 7.4 更精细的软件预取（收益：中，风险：低）

峰值版本只预取邻居向量，最终版新增候选邻接表预取但 QPS 因参数同时变化而无法单独归因。应固定 ef=128 做 A/B 测试，分别测量：

1. 向量预取距离（ahead 1/2/3/4）；
2. 只预取前 2～4 条 cache line，而非完整 8 条；
3. 候选入堆时的邻接表预取；
4. 不同 `_MM_HINT_T0/T1` 策略。

### 7.5 visited 与 scratch 优化（收益：低到中，风险：低）

可保留最终版的 u8 generation，但将周期性全量清零分摊或改用分块 epoch；也可采用访问节点 ID 列表，只清理本次真正写过的位置。这样既保持 1 MB/线程的小 footprint，又避免每 254 次查询出现一次 1M-byte 清零。

### 7.6 邻接表压缩与图重排（收益：中，风险：中）

可按图遍历局部性对节点重新编号，使相邻节点的向量和邻接表更接近，降低随机访存；或对邻居 ID 使用相对偏移/分块编码，减少 layer-0 的 128 MB ID 存储。离线重排会削弱纯在线插入特性，但对一次性加载场景很有价值。

### 7.7 并行或批量建图（收益：构建高，风险：高）

当前 1M 向量逐条串行插入，多次大参数实验因此超过 600 秒限制。可采用分批并行构图后合并、锁分片、两阶段反向边写入，或在已知 benchmark 为静态数据时使用专门的离线构建路径。该项主要改善索引构建时间，也允许探索更高 `M`/`ef_construction` 的图质量上限。

### 7.8 优化优先级建议

| 优先级 | 优化项 | 预期效果 | 实现难度 | 风险 |
|--------|--------|---------|---------|------|
| P0 | `src_best_qps` 10K+ 长测 | 确认峰值可复现性 | 低 | 低 |
| P0 | 随机插入 + 完整反向 diversity A/B | 提升图质量并允许降低 ef | 中 | 中 |
| P0 | 加入访问节点/距离/堆操作计数器 | 验证与 Kimi 的真实工作量差异 | 低 | 低 |
| P0 | 固定配置下预取 A/B profiling | 明确随机访存优化收益 | 低 | 低 |
| P1 | HNSW 导航 SQ8 + f32 精排 | 显著降低 58% 距离热点 | 中高 | 中 |
| P1 | 批量邻居展开与距离计算 | 隐藏随机内存延迟 | 中 | 中 |
| P1 | u8 visited 无尖峰清理 | 降低 cache footprint | 低 | 低 |
| P2 | 图重排/邻接压缩 | 改善局部性并降低内存 | 高 | 中 |
| P2 | 并行或离线批量建图 | 缩短构建并允许更高质量参数 | 高 | 高 |

## 八、结论

Qwen3.8-Max 正式版在 turn-3 取得峰值 **6101.21 QPS、0.9630 Recall、0.635 ms 平均延迟和 1.090 ms P99 延迟**。合并 Kimi-K3 与 claude-fable-5 等后续数据后，它位列当前报告快照第五；比自身 Preview 版的 4766.54 QPS 提升 **28.0%**，但低于 Kimi-K3 的 8583.88 QPS 和 claude-fable-5 的 7998.93 QPS。

其成功来自三个层次：

1. **算法层面（决定性）**：采用 HNSW 分层图，以自适应图遍历替代固定聚类候选扫描；更关键的是引入 diversity heuristic，解决了简单最近邻连边导致 Recall 锁死在约 0.885 的结构性问题。
2. **工程层面**：固定 stride 邻接数组、连续 f32 向量、generation-stamped visited、thread-local 堆与缓冲、复用反向边距离，使图构建和查询热路径保持紧凑。
3. **指令与内存层面**：AVX-512 双累加器执行精确 L2，并用软件预取缓解图访问的随机内存延迟。

与 qwen3.7 的 PQ 实现相比，Qwen3.8-Max 的 HNSW 路线具有在线插入和架构简洁的优势，但仍为每个访问节点读取完整 512-byte f32 向量，且图访问缺乏 PQ 连续扫描的 cache 友好性，因此 QPS 低 12.2%。与 claude-fable-5 相比，它避免了两级聚类、SQ8 和精排，但没有获得 Fable 通过 9K～10K 连续 VNNI 扫描实现的高硬件利用率。profiling 显示，**58.28% 的时间消耗在精确距离核，36.13% 消耗在图搜索控制逻辑**。

Kimi-K3 的对照进一步说明：**HNSW 的上限首先由图质量决定，其次才由搜索宽度和单节点微优化决定。** Kimi 虽然使用更不紧凑的嵌套图、共享原子 visited、运行时距离分派且没有显式预取，却凭随机插入、完整双向 diversity 裁剪和不强制补满的稀疏图，把 `efSearch` 降到 70，以更高的 0.9683 Recall 达到 8583.88 QPS。它比 Qwen 快 40.7% 的最可信解释，是**每查询需要访问和计算的节点更少**，而不是单次距离计算更快。

下一阶段最有价值的方向，是先完成 Qwen 峰值配置的 10K 稳态验证并加入工作量计数器，再逐项验证 Kimi 的随机插入和反向多样性裁剪能否把 `efSearch` 降到 70～96。确认图搜索工作量已压缩后，再考虑把 SQ8 粗距离引入 HNSW 导航路径，尝试同时获得 Kimi 的低候选数与 Fable 的低字节带宽。
 