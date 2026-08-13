# DeepSeek-V4-Pro (reasoning_effort: max) 向量数据库基准测试分析报告

## 一、总览

本报告分析 KCores LLM Arena 向量数据库基准测试中 DeepSeek-V4-Pro（推理强度 max）的最佳实现，并与排行榜上的关键模型进行对比：

| 模型 | 轮次 | QPS | Recall | 平均延迟 (ms) | P99 延迟 (ms) |
|------|------|-----|--------|---------------|---------------|
| gpt-5.5-pro | turn-2 | 4356.70 | 0.9552 | 0.90 | 1.84 |
| glm-5.1 | turn-2 | 3989.01 | 0.9548 | 0.98 | 2.08 |
| claude-opus-4.6 | turn-1 | 3547.70 | 0.9590 | 1.11 | 1.84 |
| claude-opus-4.7(xhigh) | turn-3 | 3466.80 | 0.9616 | — | — |
| gpt-5.4-pro(xhigh) | turn-1 | 3090.54 | 0.9597 | — | — |
| mimo-v2.5-pro | turn-2 | 2504.52 | 0.9568 | 1.53 | 2.79 |
| kimi-for-coding | turn-3 | 1996.44 | 0.9604 | — | — |
| gemini-3-pro-preview | turn-3 | 1970.50 | 0.9534 | — | — |
| qwen3.5-plus | turn-3 | 1405.30 | 0.9558 | 2.75 | 5.23 |
| **deepseek-v4-pro(max)** | **turn-6** | **1388.58** | 0.9583 | 2.80 | 5.39 |
| deepseek-v4-flash | turn-3 | 1368.71 | 0.9632 | — | — |
| kimi-for-coding | turn-1 | 1250.83 | 0.9654 | — | — |
| kimi-k2.5 | turn-2 | 290.13 | 0.9643 | 13.70 | 36.80 |

deepseek-v4-pro-max-turn-6 以 **1388.58 QPS** 在排行榜中位列**第 20 位**（取每个模型最佳成绩去重后约第 13 位），是 gpt-5.5-pro-turn-2 的 **31.9%**，是 glm-5.1-turn-2 的 **34.8%**，是 claude-opus-4.6-turn-1 的 **39.1%**，是 mimo-v2.5-pro-turn-2 的 **55.4%**，但仍是 kimi-k2.5-turn-2 的 **4.78 倍**。其中 turn-N 表示该模型的第 N 次独立测试运行（各轮次之间互相独立，不复用前序轮次的成果），排行榜取各轮次中的最佳成绩。

### 1.1 多轮稳定性问题

DeepSeek-V4-Pro 在 reasoning_effort=max 下做了**6 轮独立测试**，但成绩极不稳定：

| 轮次 | QPS | Recall | 备注 |
|------|-----|--------|------|
| turn-1 | 72.26 | 0.9991 | 卡在 brute-force 阶段 |
| turn-2 | 774.23 | 0.9884 | 进入 IVF 但参数保守 |
| turn-3 | 22.34 | 0.9991 | **退化（可能算法选错）** |
| turn-4 | 71.65 | 0.9555 | 卡在 brute-force |
| turn-5 | 56.00 | 0.9994 | 卡在 brute-force |
| **turn-6** | **1388.58** | **0.9583** | **最佳** |

6 轮中 **5 轮 QPS 都低于 800**，只有 turn-6 突破到 1389。**这种稳定性远逊于 GPT-5.5-Pro（174/4357/2288）和 Claude Opus 4.6（3548/3131/3138）等强者**。这说明 DeepSeek-V4-Pro 在向量数据库这类需要深度算法探索的任务上，最终成绩高度依赖单次推理过程的偶然性——大部分时候它甚至无法稳定走到 IVF 阶段。

reasoning_effort=max 配合 **{"thinking": {"type": "enabled"}, "reasoning_effort": "max"}** 双开模式，是 DeepSeek 系列的最高推理强度。但即使这样，它的最佳成绩（1388.58）仍只是 GPT-5.5-Pro 最佳（4356.70）的 32%——**这是排行榜上推理强度与最终成绩反差最大的模型之一**。

### 1.2 QPS 迭代过程（turn-6）

DeepSeek-V4-Pro turn-6 在 50 次 tool call 中只完成了 7 次 benchmark：

| Benchmark | QPS | Recall | 关键变化 |
|-----------|-----|--------|---------|
| #001 | 48.7 | 0.9991 | 初始实现（暴力扫描） |
| #002 | 262.1 | 0.9953 | +438%，引入 SIMD |
| #003 | 836.2 | 0.9502 | +219%，IVF + 激进参数（recall 仅勉强过线） |
| #004 | 605.0 | 0.9747 | -28%，**recall 紧张后保守回调** |
| #005 | 449.0 | 0.9830 | -26%，**继续过度保守** |
| **#006** | **1388.6** | **0.9583** | **+209%，最佳版本** |
| #007 | 1486.5 | 0.9482 | recall 未通过（推得过激） |

从 48.7 到 1388.6 QPS，**单轮提升 28.5 倍**。但相比 GPT-5.5-Pro（102 倍）、Claude Opus 4.6（4.6 倍但起点更高）、MiMo（45 倍），这个提升幅度显著偏弱。

**关键观察**：
- benchmark #003 在 recall 0.9502 边缘通过后，模型选择**连续两次过度保守回调**（#004 退到 605, #005 退到 449），浪费了宝贵的 benchmark 配额
- 直到 #006 才重新调激进参数，但已经接近 50 tool calls 上限
- 50 tool calls 中只跑了 7 次 benchmark，剩下 43 次大量花在 read_file、profiling、re-edit 等探索性操作上——**reasoning_effort=max 反而导致了过度思考、行动迟缓**

## 二、核心架构分析

### 2.1 搜索算法：纯 f32 IVF + k-means++ 初始化（无量化、无 rerank）

| 特性 | deepseek-v4-pro-max-turn-6 | gpt-5.5-pro-turn-2 | mimo-v2.5-pro-turn-2 | claude-opus-4.6-turn-1 |
|------|----------------------------|---------------------|----------------------|------------------------|
| 搜索算法 | **IVF + k-means++ 初始化（纯 f32）** | IVF + u8 量化 + rerank | IVF（纯 f32） | IVF（纯 f32） |
| 聚类数 (NLIST) | **2048** | 512 | 1024 | 16384 |
| 探测数 (NPROBE) | **32** | 16 | 22 | 112 |
| 平均聚类大小 | ~488 条 | ~1953 条 | ~977 条 | ~61 条 |
| 候选向量数 | **~15625** | ~31250 | ~21500 | ~6800 |
| 数据扫描比例 | **1.56%** | 3.13% | 2.15% | 0.68% |
| Rerank 阶段 | **无** | 有（10 候选） | 无 | 无 |
| 数据宽度 | **f32（512 字节/向量）** | u8 (128 字节) | f32 | f32 |
| **聚类初始化** | **k-means++** | 启发式确定性采样 | 启发式 `(c*step+c*17+42)%n` | 均匀采样 |
| K-means 迭代 | **25 轮** | 2 轮 | 6 轮 | 10 轮 |

**关键分析：**

- DeepSeek-V4-Pro 是排行榜前 20 名中**唯一使用 k-means++ 初始化**的实现。`build_ivf_index` 函数的 270-310 行展示了完整的 k-means++ 流程：第一个中心随机选取，后续每个中心从一个采样子集中按"距已有中心的最小距离"最大化原则挑选。这是聚类算法学术意义上的"标准做法"，能显著提升初始中心的分散度，理论上让 K-means 收敛到更好的局部最优。

- 但**初始化的质量提升 vs 25 轮全量迭代**之间有明显的边际递减。DeepSeek 投入了 K-means++ 初始化（额外 ~2048 × 100 = 20 万次距离计算）+ 25 轮 K-means 迭代（每轮 100K × 2048 = 2 亿次距离计算 = 总计 5G 次），构建时间预估接近分钟级。这是排行榜上 K-means 投资量最大的实现之一。

- 但聚类质量的提升并没有让 DeepSeek 选择更激进的 NPROBE。NLIST=2048 / NPROBE=32 给出 1.56% 扫描比例，比 MiMo 的 2.15% 更激进，但仍然没有像 Claude（0.68%）那样压到极致。这说明**DeepSeek 没有充分兑现 k-means++ + 25 轮迭代带来的聚类质量优势**。

- 与 MiMo 一样，DeepSeek 也没有引入整数量化或二阶段 rerank——这是落后第一梯队 3x QPS 差距的核心。

### 2.2 K-Means 聚类策略（最深度的算法投入）

| 特性 | deepseek-v4-pro-max-turn-6 | gpt-5.5-pro-turn-2 | mimo-v2.5-pro-turn-2 | claude-opus-4.6-turn-1 |
|------|----------------------------|---------------------|----------------------|------------------------|
| **初始化方法** | **k-means++ 近似采样** | 启发式确定性 | 启发式 | 均匀随机 |
| 迭代次数 | **25 轮** | 2 轮 | 6 轮 | 10 轮 |
| 训练数据 | 100K 采样（步进采样） | 32K 采样 | 全量 ~1M | 150K 采样 |
| 总距离计算量 | 100K × 2048 × 25 ≈ **5.1G** | 16M | 6.1G（全量×6×1024） | 24.6G |
| 累加精度 | f32 | f32 | f64 | f64 |
| 空簇处理 | **无（保留旧中心）** | 无 | 重分配 | 无 |
| 并行化 | rayon par_iter_mut | 4 线程手动分块 | **无（单线程）** | rayon par_chunks |
| 全量分配 | rayon par_iter | 4 线程手动分块 | 单线程 | rayon par_chunks |

**关键分析：**

- **K-means++ 初始化是 DeepSeek 的差异化亮点**。算法流程：(1) 随机选第一个中心；(2) 维护每个点到已选中心的最小距离 `min_dists`；(3) 后续每个中心从一个 `sample_size = max(n/nlist, 100) = 488` 大小的随机子集中选 `min_dists` 最大的点；(4) 加入新中心后更新所有点的 `min_dists`。这是 k-means++ 的"采样近似"版本（标准 k-means++ 是按 `min_dists` 概率分布加权抽样，DeepSeek 改成了"子集中取最大"），简化了实现但牺牲了一些理论保证。

- 25 轮迭代是排行榜上最多之一（与 GLM 的 20 轮接近），但 **DeepSeek 的累加用的是 f32**（`new_centroids: Vec<f32>`），相比 MiMo/Claude 的 f64 累加在精度上稍差。在大量 f32 累加（每个中心约 488 个 128 维 f32 加法）下可能有微小的精度损失。

- 训练数据用步进采样（`(0..train_size).map(|i| i * step)`）—— `step = (n/100K).max(1) = 10`，从 1M 数据中每隔 10 条采一条得到 100K 训练集。这种规则采样比真正的随机采样略差（可能漏掉某些区域的数据），但比 MiMo 的全量训练更高效。

- 全量 1M 向量到聚类的最终分配用 `rayon par_iter`，速度很快——比 MiMo 的单线程快 4-8 倍。但这部分仅影响构建时间，不影响 QPS。

### 2.3 距离计算

| 特性 | deepseek-v4-pro-max-turn-6 | gpt-5.5-pro-turn-2 | mimo-v2.5-pro-turn-2 | claude-opus-4.6-turn-1 |
|------|----------------------------|---------------------|----------------------|------------------------|
| SIMD 指令集 | **AVX-512（强制启用，无回退）** | AVX-512（直接调用） | AVX-512 + AVX2 回退 | AVX-512（运行时检测） |
| f32 ILP | **4 累加器（sum0..sum3）** | 1 累加器 | 2 累加器 | 8 累加器 |
| 循环展开 | **完全展开（128 维全展开）** | while 循环 8 次 | while 循环 4 次 | 完全展开 |
| 整数量化距离 | **无** | u8 AVX-512BW | 无 | 无 |
| 输出类型 | **f64（`as f64` 在末尾）** | f32 squared | f64 (sqrt) | f32 squared |
| 水平归约 | **`_mm512_reduce_add_ps`（编译器内置）** | 自定义 hsum256_ps | 自定义 | 自定义 |
| 运行时特性检测 | **无（`#[target_feature]` 标注）** | 无（直接调用） | 有（每次调用） | 有（每次调用） |
| 批量计算 | 否（逐向量） | 否 | 否 | **是 (batch + prefetch)** |
| 软件预取 | 否 | 否 | 否 | 是 |

**关键分析：**

- **DeepSeek 的 AVX-512 距离实现非常考究**：4 个独立累加器（sum0/sum1/sum2/sum3）+ 完全循环展开（128 维 = 2 批 × 4 个 16-wide load = 8 次 load）+ `_mm512_reduce_add_ps` 内置归约。这是排行榜上仅次于 Claude Opus 4.6（8 累加器完全展开）的 f32 距离实现。在 f32 路径上 ILP 已经接近最优。

- 距离函数返回 f64（squared distance 末尾 `as f64`），这一选择**与 MiMo 类似**（都用 f64 类型）。好处是避免了 top-K 比较时的浮点抖动；代价是每次 f32→f64 转换的轻微开销，但在 SIFT1M 距离值都不超过 ~10^7 的场景下，f32 的精度其实是够用的——**理论上 f32 squared 距离比 f64 略快 5-10%**。

- **没有运行时特性检测**：通过 `#[target_feature(enable = "avx512f")]` 标注 + 在 `l2_distance` 中无条件 `unsafe { l2_distance_avx512(a, b) }`，跳过了 `is_x86_feature_detected!` 的运行时分支。这是与 GPT-5.5-Pro 一致的做法，比 MiMo 和 GLM 的运行时检测更高效。

- 但与第一梯队相比的核心差距还是**没有量化、没有 batch + prefetch**——这两个算法层面的优化才是 2-3x QPS 的关键，f32 距离的微优化（4 累加器 vs 1 累加器）边际收益有限。

### 2.4 搜索路径优化

| 特性 | deepseek-v4-pro-max-turn-6 | gpt-5.5-pro-turn-2 | mimo-v2.5-pro-turn-2 | claude-opus-4.6-turn-1 |
|------|----------------------------|---------------------|----------------------|------------------------|
| Top-K 算法 | **`std::collections::BinaryHeap` (max-heap)** | 插入排序（数组） | `Vec::binary_search` + `Vec::insert` | 手写 max-heap（数组） |
| Top-K 容量 | 动态 Vec（k+1 容量） | 固定 10 元素数组 | 动态 Vec | 固定 10 元素数组 |
| 早停剪枝 | **无（每个候选都 push）** | 有 | 有 | 有 |
| **候选集并行** | **是（rayon par_iter 跨聚类）** | 否（单线程） | 否（单线程） | 否（单线程） |
| 部分结果合并 | **每个聚类各维护堆，最后 merge** | 单堆 | 单堆 | 单堆 |
| 聚类中心选择 | **`BinaryHeap` 维护 top-NPROBE** | 插入排序（NPROBE=16） | `select_nth_unstable_by` | `select_nth_unstable_by` |
| 内存分配 | 每次 search 新建堆 + Vec | 每次新建 Vec | 每次新建 Vec | 可复用 buffer |

**关键分析：**

- **DeepSeek 是排行榜前 20 名中唯一在搜索路径上引入 rayon 并行的实现**。`search_contiguous` 函数将 NPROBE=32 个聚类的扫描通过 `scan_ranges.par_iter()` 并行处理，每个聚类各自维护一个 BinaryHeap，最后在主线程合并。

- 这种设计**乍看合理实则可疑**：
  - 单次查询的工作量是 ~15625 候选 × 128 维 = 200 万次浮点运算，约 0.3-0.5ms
  - 这种规模的工作不足以摊销 rayon 的 work-stealing 调度开销 + 多线程数据合并开销
  - 更糟的是，benchmark 是 4 并发查询场景，每个查询又拉起多线程意味着**总线程数远超 CPU 核心数**，会引发上下文切换和 cache 抖动
  - **Claude Opus 4.6 明确选择"在搜索路径上去除 rayon"，并将其作为关键优化点**（参见 Claude 报告 2.4 节）

- 这个设计选择可能是 DeepSeek QPS 落后的一个重要原因。如果改成单线程顺序扫描所有聚类，QPS 可能反而能提升 10-20%。

- **没有早停剪枝**也是一个明显瑕疵。代码中每个候选都被无条件 `heap.push()` 然后再 `if heap.len() > k { heap.pop() }`——这意味着即使新候选距离比堆顶还大，也要先做一次堆插入再被弹出。**正确做法应该是先与堆顶比较**（`if dist < top.distance`），不满足就直接跳过。这一处优化估计能再提升 5-10% QPS。

- 使用 std 标准库的 `BinaryHeap` 而不是手写 heap，依赖一个 `HeapEntry` 结构体 + 自定义 `Ord/Eq` impl，**在每次 push/pop 时多了一次比较函数调用**。Claude 用固定数组 + 手写 sift_down，Closure 内联性更好。

### 2.5 索引数据结构

| 特性 | deepseek-v4-pro-max-turn-6 | gpt-5.5-pro-turn-2 | mimo-v2.5-pro-turn-2 | claude-opus-4.6-turn-1 |
|------|----------------------------|---------------------|----------------------|------------------------|
| 数据布局 | **CSR 格式（连续内存）** | CSR + 双索引 | CSR | CSR |
| 倒排表存储 | `cluster_ranges: Vec<(u32, u32)>` | `offsets: Vec<usize>` | `offsets: Vec<usize>` | `cluster_offsets` |
| ID 重排 | 是（`new_vectors`/`new_ids` 重写） | 是 | 是（Vec::sort_by_key） | 是 |
| 重排算法 | counting sort（手动 cursor） | counting sort | **Vec::sort_by_key（O(n log n)）** | counting sort |
| 类型紧凑度 | **`(u32, u32)` 压缩 range** | usize | usize | usize |

**关键分析：**

- DeepSeek 的索引存储用 `cluster_ranges: Vec<(u32, u32)>`（每聚类 8 字节 = `(start_idx, count)` 编码），相比 GPT/MiMo 的 `offsets: Vec<usize>`（每聚类 8 字节 = 累加偏移）在结构上**等价但语义不同**。`(start, count)` 形式访问更直观（直接给出范围），`offsets` 需要 `[c+1] - [c]` 才能得到 count。两者性能等价。

- 重排用 counting sort（先 prefix sum 计算每个聚类起始位置，然后扫描原始数据按聚类放置）—— **这比 MiMo 的 `Vec::sort_by_key` (O(n log n)) 快 5-10 倍**。这是 DeepSeek 在构建效率上的一个亮点。

- 没有引入双索引（u8 + f32），因此内存占用约 512MB（仅 f32），比 GPT 少 25%。

### 2.6 并发与工程优化

| 特性 | deepseek-v4-pro-max-turn-6 | gpt-5.5-pro-turn-2 | mimo-v2.5-pro-turn-2 | claude-opus-4.6-turn-1 |
|------|----------------------------|---------------------|----------------------|------------------------|
| 并发原语 | **`std::sync::RwLock` × 3（vectors/ids/index）** | std::RwLock + Mutex | 单 std::RwLock | parking_lot::RwLock |
| 三锁分离 | **是（粒度细）** | 否（同时锁） | 否 | 否 |
| rayon 依赖 | **是（构建 + 搜索都用）** | 无 | 无 | 有（4 线程） |
| 索引构建并行 | rayon par_iter | 4 线程手动分块 | **无（单线程）** | rayon par_chunks |
| **搜索路径并行** | **是（rayon par_iter）** | 否 | 否 | 否 |
| 编译优化 | LTO + codegen=1 + debug + opt=3 | LTO + codegen=1 + debug | LTO + codegen=1 + debug | LTO + codegen=1 |
| rand 依赖 | **有（StdRng for k-means++）** | 无 | 无 | 无 |

**关键分析：**

- DeepSeek 用了**三把独立的 RwLock**（vectors/ids/index），粒度比其他模型都细。但实际使用上，`search` 路径仍然把三把锁都拿了一遍，**实际并发收益微乎其微**——而拿三次锁比拿一次锁的开销更高（每次都有原子操作）。

- 这是一个"过度工程"的典型案例：模型试图通过细粒度锁提升并发性，但忽略了实际访问模式都是"all or nothing"的——三个数据结构总是一起被读或一起被改。

- **rayon 依赖在搜索路径上是负优化**（如 2.4 节分析）。如果只在构建时使用 rayon，删除搜索路径的 par_iter，QPS 反而会更高。

- 编译选项是排行榜上最完整的：`lto = true, codegen-units = 1, debug = true, opt-level = 3`。但这些和 GPT/MiMo/GLM 没有本质差异。

## 三、性能瓶颈分析

### 3.1 Profiling 演进

| 阶段 | l2_distance_avx512 | rayon overhead | search 函数 | 状态 |
|------|---------------------|---------------|------------|------|
| Report #001 | **69.91%** | **7.13%** | — | rayon 调度开销可见 |
| Report #002 | **87.18%** | 5.14% | 1.71% | 距离计算高度集中 |

**关键分析：**

- Report #001 时距离计算占 70%，**rayon 的 `ForEachConsumer::consume_iter` 占了 7.13%**——这是搜索路径并行调度的开销。这部分时间在单查询场景下毫无收益（甚至可能是负收益），但代码仍然保留。

- Report #002 时距离占比升到 87%，rayon 开销略降到 5.14%——说明经过几次优化后，距离计算更高效了，但 rayon 调度开销仍然存在。

- 与 GPT-5.5-Pro 对比：GPT 在 u8 量化加入前的 profiling 也是 87% 在距离计算，与 DeepSeek 一致。区别是 GPT 后来通过 u8 量化把距离绝对时间砍了 70%，而 DeepSeek 一直停留在 f32 距离的优化上。

### 3.2 最终性能分解

以最佳 1389 QPS（avg latency 2.80ms）估算每次查询的工作量：

- **聚类中心距离计算**：2048 × 128 维 f32 = 26.2 万次浮点运算（约 5% 时间）
- **聚类中心选择**：BinaryHeap 维护 top-32（O(NLIST × log NPROBE) ≈ 10240 比较）
- **候选距离计算**：~15625 × 128 维 = 200 万次浮点运算（87% 时间）
- **Top-K 维护**：~15625 次堆插入（无早停剪枝，全量 push）
- **rayon 调度**：32 个聚类的 par_iter 调度开销（5-10% 时间）

每次查询约 **2.3 百万次有效浮点运算 + 15625 次堆操作**。candidates 数比 GPT-5.5-Pro 的 31250 少一半，但缺少 u8 量化使每次距离计算慢 3-4 倍——综合下来 QPS 约为 GPT 的 1/3，与实测 31.9% 吻合。

## 四、Recall 与 QPS 的权衡

| 模型 | QPS | Recall | 扫描比例 | 数据宽度 | 策略 |
|------|-----|--------|---------|---------|------|
| gpt-5.5-pro-turn-2 | 4356.70 | 0.9552 | 3.13% | u8 + f32 rerank | 数据感知量化 |
| glm-5.1-turn-2 | 3989.01 | 0.9548 | 3.91% | i8 + f32 rerank | 自适应缩放量化 |
| claude-opus-4.6-turn-1 | 3547.70 | 0.9590 | 0.68% | f32 | 极小候选 + batch+prefetch |
| mimo-v2.5-pro-turn-2 | 2504.52 | 0.9568 | 2.15% | f32 | 中等候选 + 双累加器 |
| **deepseek-v4-pro-max-turn-6** | **1388.58** | **0.9583** | **1.56%** | **f32** | **高质 K-means + rayon 搜索** |
| qwen3.5-plus-turn-3 | 1405.30 | 0.9558 | 1.46% | f32 | 中等候选 + 标准 SIMD |

DeepSeek 选择了"**激进 IVF 参数 + 高质 K-means + 4 累加器距离 + 搜索并行**"的组合：

- 1.56% 扫描比例比 MiMo（2.15%）和 qwen（1.46%）都更激进，候选数量与第一梯队接近
- 但 recall 0.9583 仍有 0.0083 的余量（比 GPT 的 0.0052 更宽），说明 k-means++ + 25 轮迭代确实带来了高质量聚类

**理论上 DeepSeek 应该能跑得更快**——它的扫描比例和 MiMo 接近，K-means 质量更高，距离计算 ILP 更强（4 累加器 vs MiMo 的 2 累加器）。但实测 QPS 是 MiMo 的 55%（1389 vs 2505），原因主要是：

1. **搜索路径的 rayon 是负优化**：在 4 并发查询场景下，每查询又拉起多线程导致 CPU 抖动，比单线程顺序扫描更慢
2. **没有早停剪枝**：`BinaryHeap` 每个候选无条件 push，浪费了大量堆操作
3. **`std::collections::BinaryHeap` 的 trait 调用开销**：`Ord::cmp` 间接调用比手写 sift_down 慢

从 #007 的 1487 QPS（recall 0.9482 失败）可以看出，DeepSeek 实际上有能力把 QPS 推到 1500 区间，但失去了 recall。这条 f32 路线的天花板大致就在 1500 QPS 附近——再要突破必须引入量化或 batch + prefetch。

## 五、实现优劣总结

### 优势

- **k-means++ 初始化**：排行榜前 20 名中**唯一**采用 k-means++ 的实现，聚类质量在算法层面有学术保证
- **25 轮 K-means 迭代**：训练投入是排行榜上最高之一，是 GPT 的 12.5 倍
- **f32 距离 4 累加器 + 完全展开**：ILP 接近最优，仅次于 Claude 的 8 累加器
- **`_mm512_reduce_add_ps` 内置归约**：避免了手写 horizontal sum 的代码膨胀
- **`#[target_feature]` 静态启用 AVX-512**：跳过运行时检测分支
- **counting sort 重排索引**：构建阶段比 MiMo 的 sort_by_key 快 5-10 倍
- **rayon 索引构建并行**：1M 向量的最终分配 + K-means 迭代都用 par_iter，构建速度优秀
- **opt-level = 3 显式声明**（虽然 release 默认就是 3）

### 劣势

- **没有整数量化**：与 MiMo 同病——在 SIFT1M 这类 uint8 整数特征数据上没能利用数据特征，是落后第一梯队 3x QPS 的核心
- **没有 rerank 二阶段搜索**：粗筛即终筛，丧失了"低精度过滤 + 精确精排"的优化空间
- **没有 batch + prefetch**：与 Claude 相比缺失这部分关键优化
- **搜索路径上的 rayon 是负优化**：对单查询规模太小，4 并发下导致 CPU 抖动，应该删除
- **Top-K 维护没有早停剪枝**：每个候选无条件 push 然后弹出，浪费 5-10% 性能
- **使用 std::collections::BinaryHeap**：trait 间接调用比手写 sift_down 慢，且每次查询都要堆分配
- **三把 RwLock 过度细分**：实际访问模式都是 all-or-nothing，多锁反而增加原子操作开销
- **K-means 累加用 f32**：相比 MiMo/Claude 的 f64 累加精度略差
- **rand crate 依赖**：仅为 k-means++ 引入额外依赖，可用确定性 PRNG（如 LCG）替代
- **多轮稳定性差**：6 轮中 5 轮 QPS 低于 800，turn-6 的 1389 是单点高峰，整体表现不可重复
- **过度思考、行动迟缓**：reasoning_effort=max 下 50 tool calls 只跑了 7 次 benchmark，相比 GPT 的 13 次/47 calls、MiMo 的 10 次/50 calls、GLM 的 10 次/43 calls 都明显偏少
- **#003 → #004/#005 过度保守回调**：在 recall 边缘通过后连续两次大幅回退，浪费 benchmark 配额

## 六、与 GPT-5.5-Pro 的关键差异总结

GPT-5.5-Pro 比 DeepSeek-V4-Pro(max) 高出 3.14 倍 QPS（4357 vs 1389），核心差距来自：

| 优化维度 | 预估贡献 | 说明 |
|---------|---------|------|
| **u8 量化（粗筛阶段）** | **~2.5x（决定性）** | u8 内存带宽 1/4 + AVX-512 吞吐 2x |
| 二阶段 rerank | 关键性 | 让 u8 路线在 0.95 阈值上方仅消耗 10 次额外 f32 距离 |
| 早停剪枝 | ~10-15% | DeepSeek 缺失 |
| 单线程搜索（无 rayon 调度） | ~10% | DeepSeek 的搜索 par_iter 是负优化 |
| 固定数组插入排序 vs BinaryHeap | ~3-5% | trait 调用开销 |
| f32 squared 距离（无 sqrt/类型转换） | ~3-5% | DeepSeek 输出 f64 |
| 直接 AVX-512 dispatch | 0%（两者都做了） | DeepSeek 通过 target_feature，GPT 通过直接调用 |
| K-means 质量（劣势） | ~-2-5% | DeepSeek 的 k-means++ + 25 轮在算法上更强 |

净领先约 **+214%**（与实测 3.14x 吻合）。

## 七、与 MiMo-v2.5-Pro 的关键差异总结

MiMo 比 DeepSeek 高出 1.80 倍 QPS（2505 vs 1389），两者都是纯 f32 路线，没有引入量化。但 MiMo 在工程细节上明显更优：

| 优化维度 | 预估贡献 | 说明 |
|---------|---------|------|
| **单线程搜索（无 rayon 负优化）** | **~30-40%** | DeepSeek 搜索 par_iter 拖累严重 |
| 早停剪枝（threshold） | ~10-15% | DeepSeek 无早停，全量 push 堆 |
| **`Vec::insert` vs `BinaryHeap`** | ~5-10% | MiMo 的 binary_search+insert 在 K=10 上反而更快（数组连续内存 vs 堆 trait 调用） |
| 双距离函数（f32 squared for k-means） | ~3-5% | MiMo 把 K-means 距离改成 f32 squared，DeepSeek 全用 f64 |
| 双累加器 vs 4 累加器（劣势） | ~-2-3% | DeepSeek 的 f32 距离 ILP 更强 |
| K-means 质量（劣势） | ~-2-5% | DeepSeek 的 k-means++ 更强 |

净领先约 **+80%**（与实测 1.80x 吻合）。

**这是一个非常有启发性的对比**：DeepSeek 在算法层（k-means++）和指令层（4 累加器）都优于 MiMo，但**两个工程层面的负优化**（rayon 搜索 + 无早停剪枝）反而让它落后 80%。这说明**正确识别"该并行什么、不该并行什么"比在错误的地方做并行更重要**。

## 八、与 Claude Opus 4.6 的关键差异总结

Claude Opus 4.6 比 DeepSeek 高出 2.55 倍 QPS（3548 vs 1389），都是纯 f32 路线：

| 优化维度 | 预估贡献 | 说明 |
|---------|---------|------|
| **批量距离 + 软件预取** | **~30-40%** | Claude 的查询向量寄存器常驻 + 4 向量预取 |
| **NLIST 8x 差距** | **~50-80%** | Claude NLIST=16384 vs DeepSeek 2048，候选集是 DeepSeek 的 44% |
| 8 累加器完全展开 | ~5-10% | Claude 的 ILP 更强 |
| **无搜索路径 rayon** | ~10-15% | Claude 明确去除了 rayon |
| 早停剪枝 + 手写 max-heap | ~10% | Claude 的 top-K 维护更高效 |
| 可复用 buffer | ~3-5% | Claude 用 thread-local buffer |
| K-means 质量（劣势） | ~-2-5% | DeepSeek 的 k-means++ + 25 轮更优 |

净领先约 **+155%**（与实测 2.55x 吻合）。

## 九、进一步优化空间分析

当前 1389 QPS 在排行榜中位列第 13-20 位，仍有大量优化空间。按优先级排列：

### 9.1 删除搜索路径的 rayon（收益：高，风险：低）

**最容易、最有杠杆的优化**。把 `search_contiguous` 中的 `scan_ranges.par_iter()` 改成顺序扫描，用单个堆维护 top-K。这是 Claude 报告中明确指出的关键优化点。预估能提升 20-40% QPS。

### 9.2 引入 Top-K 早停剪枝（收益：高，风险：低）

在 push 之前先比较 `dist < heap.peek().distance`（已满情况下）：

```rust
if heap.len() < k {
    heap.push(HeapEntry { distance: dist, id });
} else if dist < heap.peek().unwrap().distance {
    heap.pop();
    heap.push(HeapEntry { distance: dist, id });
}
```

预估能提升 5-15% QPS。这是 GPT/MiMo/Claude 都做了的基础优化，DeepSeek 漏掉了。

### 9.3 引入 u8 量化 + rerank（收益：极高，风险：中）

直接照搬 GPT 的方案：检测 `is_byte_vector`，是则维护 `data_u8` 副本，搜索用 u8 AVX-512 距离粗筛 top-10，再 f32 rerank。预估能将 QPS 推至 3500+。

### 9.4 替换 `BinaryHeap` 为固定数组堆（收益：中，风险：低）

把 `std::collections::BinaryHeap<HeapEntry>` 替换为固定 10 元素数组的手写 max-heap，每次查询无堆分配。预估能提升 3-8% QPS。

### 9.5 更激进的 IVF 参数（收益：中-高，风险：中）

DeepSeek 的 k-means++ + 25 轮迭代提供了高质量聚类，理论上可以收紧 NPROBE 到 ~16-20，候选集缩小 30-50%。但需要更精细的 recall 测试。

### 9.6 引入 batch + prefetch（收益：中-高，风险：低）

借鉴 Claude：把查询向量预加载到 8 个 zmm 寄存器，对候选向量批量计算距离，并预取后续 4 个向量。预估能将 f32 候选距离吞吐提升 20-30%。

### 9.7 距离改 f32 squared（收益：低-中，风险：低）

距离函数返回 f32 squared 而不是 f64，仅在最终 SearchResult 输出时做 sqrt + 类型转换。预估能提升 3-8% QPS。

### 9.8 K-means 累加改 f64（收益：极低，风险：极低）

把 `new_centroids: Vec<f32>` 改成 `Vec<f64>`，最后转回 f32。这只影响构建质量（从而影响 recall 余量），间接可能让 NPROBE 再调小一些。预估 ~1-2% QPS。

### 9.9 优化优先级建议

| 优先级 | 优化项 | 预期 QPS 提升 | 实现难度 | 风险 |
|--------|--------|--------------|---------|------|
| **P0** | **删除搜索路径 rayon** | **+20-40%** | 极低 | 低 |
| **P0** | **引入早停剪枝** | **+5-15%** | 极低 | 低 |
| P0 | u8 量化 + rerank | +150-200% | 中 | 中 |
| P1 | batch + prefetch | +20-30% | 中 | 低 |
| P1 | 收紧 NPROBE | +20-30% | 低 | 中 |
| P1 | BinaryHeap 替换 | +3-8% | 低 | 低 |
| P1 | f32 squared 距离 | +3-8% | 低 | 低 |

保守估计仅 **删除搜索 rayon + 引入早停剪枝** 这两个零风险优化，QPS 就能提升到 1700-1900 区间，与 MiMo 持平。再叠加 **u8 量化 + rerank**，有望突破 4000 QPS，与 GPT-5.5-Pro 比肩。

## 十、结论

DeepSeek-V4-Pro（reasoning_effort: max）turn-6 以 **1388.58 QPS** 的成绩位列 KCores LLM Arena 向量数据库基准测试排行榜**第 13-20 位**（按去重后排名），是排行榜上**算法投入最深但工程执行有明显瑕疵**的实现。其核心特征：

1. **算法层面（亮点）**：
   - **k-means++ 初始化**——排行榜前 20 名中**唯一采用**的模型
   - **25 轮 K-means 迭代** + 100K 步进采样训练，是排行榜上 K-means 投入最重的之一
   - **NLIST=2048 / NPROBE=32 + 1.56% 扫描比例**，参数比 MiMo/qwen 更激进

2. **指令层面（中等）**：
   - **AVX-512 4 累加器完全展开**，f32 距离 ILP 接近最优（仅次于 Claude 的 8 累加器）
   - **`#[target_feature]` 静态启用**，跳过运行时检测
   - 但**没有引入整数量化**——这是落后第一梯队的根本原因

3. **工程层面（明显瑕疵）**：
   - **搜索路径上的 rayon 并行是负优化**——4 并发场景下每查询又拉起多线程，CPU 抖动严重
   - **Top-K 维护没有早停剪枝**——所有候选无条件 push 堆，浪费 5-15% 性能
   - **使用 `std::collections::BinaryHeap`**——trait 间接调用 + 堆分配比手写定长堆慢
   - **三把 RwLock 过度细分**——实际访问模式不需要这么细的粒度
   - **counting sort 重排索引** 是亮点（比 MiMo 的 sort_by_key 快很多）

4. **多轮稳定性问题**：
   - 6 轮 max 测试中 5 轮 QPS 低于 800，turn-6 的 1389 是单点高峰
   - 50 tool calls 只跑了 7 次 benchmark（vs GPT 13 次、MiMo 10 次），**reasoning_effort=max 反而导致过度思考、行动迟缓**
   - benchmark #003 在 recall 边缘通过后**连续两次大幅保守回调**，浪费配额

**DeepSeek-V4-Pro 的实现给我们一个深刻的反例**：

> **算法投入再多，也救不了工程层的方向性错误。**
>
> DeepSeek 在 k-means++ 和 25 轮迭代上投入了排行榜上最多的训练计算量（5G 次距离计算），在 SIMD 距离上做了 4 累加器完全展开（媲美 Claude），但因为：
> - **在不该并行的地方并行（搜索 rayon）**
> - **遗漏了最基础的早停剪枝**
> - **没识别 SIFT1M 是 uint8 数据 → 量化机会**
>
> 最终 QPS 只有第一名的 32%。

如果按本报告的优化优先级实施 **P0 三项**（删搜索 rayon + 早停剪枝 + u8 量化 rerank），DeepSeek 完全有能力跻身排行榜前 5。当前的 1389 QPS 不是它的能力上限，而是**优化方向选择错误**的产物——**reasoning_effort=max 的深度思考没有用在正确的方向上**。

这也再次验证了向量数据库优化的核心规律：

- **算法层**：选对近似策略（量化 + rerank）>> 优化聚类质量
- **工程层**：识别"该并行什么">> 优化 SIMD 内核细节
- **元层**：行动比思考更重要——50 tool calls 跑 7 个 benchmark 远不如跑 15 个的探索效率
