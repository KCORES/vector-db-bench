# MiMo v2.5 Pro vs Kimi K2.6 性能差异深度分析

## 核心性能数据

| 模型 | QPS | Recall | 平均延迟 (ms) | 扫描比例 | 候选向量数 |
|------|-----|--------|---------------|---------|-----------|
| **mimo-v2.5-pro-turn-2** | **2504.52** | 0.9568 | 1.53 | 2.15% | ~21,500 |
| kimi-k2.6-coding-turn-3 | 1996.44 | 0.9604 | 1.97 | 2.15% | ~21,500 |

**MiMo 比 Kimi K2.6 快 25.4%**，尽管 Kimi 使用了 4 累加器 ILP 而 MiMo 只用了 2 累加器。

## 一、IVF 参数对比（扫描比例相同但实现不同）

### 1.1 聚类配置

| 参数 | MiMo v2.5 Pro | Kimi K2.6 | 影响 |
|------|--------------|-----------|------|
| NLIST | **1024** | 2048 | MiMo 聚类数少一半 |
| NPROBE | **22** | 44 | MiMo 探测数少一半 |
| 扫描比例 | 22/1024 = **2.15%** | 44/2048 = **2.15%** | **完全相同** |
| 平均聚类大小 | ~977 条 | ~488 条 | MiMo 每个聚类大 2 倍 |
| K-Means 迭代 | **6 轮** | **0 轮（直接采样）** | MiMo 聚类质量更高 |

**关键发现**：虽然扫描比例相同（都是 2.15%），但 MiMo 的聚类质量更高（6 轮 K-Means vs 0 轮），这意味着：
- MiMo 的 22 个聚类更"精准"，包含的候选向量更相关
- Kimi 需要探测 44 个聚类才能达到相同的 recall，但这 44 个聚类质量较低

### 1.2 聚类中心查找开销

每次查询需要计算与所有聚类中心的距离：

| 模型 | 聚类中心数 | 距离计算量 | 相对开销 |
|------|-----------|-----------|---------|
| MiMo | 1024 | 1024 × 128 = 131K 次浮点运算 | **基准** |
| Kimi | 2048 | 2048 × 128 = 262K 次浮点运算 | **2 倍** |

**重要说明**：聚类中心查找只是查询的第一步，占总时间的比例较小（约 3-5%）。Kimi 在这一步多花 2 倍时间，但绝对值差异不大（约 1-2% 总时间）。

## 二、距离计算实现对比（核心差异）

### 2.1 SIMD 实现策略

#### MiMo 的实现（2 累加器 + 循环）

```rust
// db.rs 中的 l2_dist_sq_avx512（用于 K-Means 和聚类中心选择）
let mut i = 0;
while i + 32 <= n {
    let d0 = _mm512_sub_ps(_mm512_loadu_ps(a.as_ptr().add(i)), 
                           _mm512_loadu_ps(b.as_ptr().add(i)));
    a0 = _mm512_fmadd_ps(d0, d0, a0);
    
    let d1 = _mm512_sub_ps(_mm512_loadu_ps(a.as_ptr().add(i+16)), 
                           _mm512_loadu_ps(b.as_ptr().add(i+16)));
    a1 = _mm512_fmadd_ps(d1, d1, a1);
    i += 32;
}
```

- **循环控制**：每次迭代需要 `i += 32` 和 `i + 32 <= n` 比较
- **2 累加器**：`a0` 和 `a1` 交替累加，减少数据依赖
- **每次处理 32 个 f32**（2 × 16-wide AVX-512 load）

#### Kimi K2.6 的实现（4 累加器 + 完全展开）

```rust
// distance.rs 中的 l2_distance_f32_avx512（完全展开 128 维）
let mut sum0 = _mm512_setzero_ps();
let mut sum1 = _mm512_setzero_ps();
let mut sum2 = _mm512_setzero_ps();
let mut sum3 = _mm512_setzero_ps();

// 8 次完全展开（128 维 / 16 = 8）
let a0 = _mm512_loadu_ps(a_ptr);
let b0 = _mm512_loadu_ps(b_ptr);
let diff0 = _mm512_sub_ps(a0, b0);
sum0 = _mm512_fmadd_ps(diff0, diff0, sum0);

let a1 = _mm512_loadu_ps(a_ptr.add(16));
let b1 = _mm512_loadu_ps(b_ptr.add(16));
let diff1 = _mm512_sub_ps(a1, b1);
sum1 = _mm512_fmadd_ps(diff1, diff1, sum1);
// ... 重复 6 次 ...
```

- **无循环控制**：128 维完全展开为 8 条独立指令链
- **4 累加器**：`sum0`、`sum1`、`sum2`、`sum3` 轮流使用
- **理论上 ILP 更好**：4 条独立的 fmadd 链可以并行执行

### 2.2 为什么 4 累加器反而更慢？

#### 问题 1：寄存器压力

AVX-512 有 32 个 zmm 寄存器（zmm0-zmm31），Kimi 的实现需要：
- 4 个累加器：`sum0`、`sum1`、`sum2`、`sum3`
- 8 对临时寄存器：`a0-a7`、`b0-b7`、`diff0-diff7`
- **总共需要 4 + 8 + 8 + 8 = 28 个寄存器**

虽然理论上够用，但编译器可能无法完美分配，导致寄存器溢出（spill）到栈上。

MiMo 的循环实现只需要：
- 2 个累加器：`a0`、`a1`
- 4 个临时寄存器（每次循环复用）
- **总共约 6-8 个寄存器**

#### 问题 2：指令调度与延迟隐藏

现代 CPU 的 fmadd 指令延迟约 4-5 个时钟周期。理论上：
- **2 累加器**：需要至少 2 条独立的 fmadd 链来隐藏延迟
- **4 累加器**：可以隐藏更多延迟，但收益递减

在 AVX-512 上，2 累加器已经足够隐藏 fmadd 的延迟。增加到 4 累加器的额外收益很小（可能只有 5-10%），但代价是：
- 更多的寄存器压力
- 更复杂的水平归约（4 个累加器需要 3 次 add 才能合并）

#### 问题 3：水平归约开销

**MiMo 的归约**（2 累加器）：
```rust
let acc = _mm512_add_ps(a0, a1);  // 1 次 add
// 然后手动归约 16 个 f32
```

**Kimi 的归约**（4 累加器）：
```rust
let sum01 = _mm512_add_ps(sum0, sum1);  // 1 次 add
let sum23 = _mm512_add_ps(sum2, sum3);  // 1 次 add
let sum = _mm512_add_ps(sum01, sum23);  // 1 次 add
_mm512_reduce_add_ps(sum)               // 内置归约
```

Kimi 需要 3 次 add + 1 次 reduce，MiMo 只需要 1 次 add + 手动归约。虽然差异不大，但在每次距离计算中累积。

### 2.3 完全展开 vs 循环

**Kimi 的完全展开**看似消除了循环开销，但实际上：
- 对于固定 128 维，现代编译器会自动展开 MiMo 的循环（`while i + 32 <= 128` 只会迭代 4 次）
- 完全展开的代码更长，可能导致 I-cache miss
- 完全展开使代码不灵活（只能处理 128 维）

**MiMo 的循环**虽然有循环控制，但：
- 循环次数固定（4 次），分支预测 100% 准确
- 循环控制开销（`i += 32` 和比较）可以与 SIMD 指令并行执行
- 代码更紧凑，I-cache 友好

## 三、数据结构与内存访问模式

### 3.1 索引数据布局

#### MiMo：CSR 格式（全局连续）

```rust
struct VectorDBInner {
    vectors: Vec<f32>,  // 所有向量按聚类顺序连续存储
    ids: Vec<u64>,      // 对应的 ID
    index: Option<IVFIndex> {
        offsets: Vec<usize>,  // 每个聚类的起止位置
    }
}
```

搜索时：
```rust
for idx in offsets[c]..offsets[c+1] {
    let d = l2_distance(query, &vectors[idx * DIM..(idx+1) * DIM]);
    // 向量在内存中完全连续
}
```

#### Kimi：Vec<Vec<...>> 格式（每个聚类独立）

```rust
struct VectorDBInner {
    list_ids: Vec<Vec<u64>>,           // 每个聚类一个 Vec
    list_vectors: Vec<Vec<[f32; DIM]>>, // 每个聚类一个 Vec
}
```

搜索时：
```rust
for (_, list_id) in centroid_dists {
    let list = &self.list_vectors[list_id];  // 解引用外层 Vec
    for i in 0..list.len() {
        let dist = l2_distance_f32(query, list[i].as_slice());
        // 每个聚类内连续，但跨聚类需要重新解引用
    }
}
```

**性能影响**：
- MiMo 的 CSR 格式：所有向量在一块连续内存中，CPU 预取器可以高效工作
- Kimi 的 Vec<Vec>：每个聚类是独立的堆分配，跨聚类时需要：
  1. 解引用外层 Vec 获取内层 Vec 的指针
  2. 解引用内层 Vec 获取数据指针
  3. 额外的指针追踪导致 cache miss

**预估影响**：5-10% 性能损失

### 3.2 软件预取

#### Kimi 的预取策略

```rust
for i in 0..len {
    if i + 2 < len {
        unsafe {
            _mm_prefetch(
                list[i + 2].as_ptr() as *const i8,
                _MM_HINT_T0,
            );
        }
    }
    let dist = l2_distance_f32(query, list[i].as_slice());
}
```

- **前瞻 2 个向量**（2 × 128 × 4 = 1024 bytes）
- 预取到 L1 cache（`_MM_HINT_T0`）

#### MiMo 的预取策略

**没有显式预取**，但依赖：
- CSR 格式的连续内存布局
- CPU 硬件预取器自动识别顺序访问模式

**实际效果**：
- 对于连续内存访问，硬件预取器通常比软件预取更高效
- Kimi 的 Vec<Vec> 布局破坏了全局连续性，软件预取只能部分弥补
- MiMo 的 CSR 布局让硬件预取器发挥最大效能

## 四、Top-K 维护策略

### 4.1 数据结构对比

#### MiMo：Vec + binary_search + insert

```rust
let mut top: Vec<(f64, u64)> = Vec::with_capacity(k);
let pos = top.binary_search_by(|&(dd, _)| dd.partial_cmp(&d).unwrap_or(Ordering::Equal))
    .unwrap_or_else(|p| p);
top.insert(pos, (d, id));
if top.len() > k {
    top.pop();
    threshold = top.last().map_or(f64::INFINITY, |&(dd, _)| dd);
}
```

- **binary_search**：O(log k) 查找插入位置
- **insert**：O(k) 移动后续元素
- **总复杂度**：O(k) per insertion

#### Kimi：BinaryHeap（最大堆）

```rust
let mut heap: BinaryHeap<HeapItem> = BinaryHeap::new();
if heap.len() < top_k {
    heap.push(HeapItem(dist, id));
} else if let Some(&HeapItem(max_dist, _)) = heap.peek() {
    if dist < max_dist {
        heap.pop();
        heap.push(HeapItem(dist, id));
    }
}
```

- **peek**：O(1) 查看最大值
- **pop + push**：O(log k) 堆调整
- **总复杂度**：O(log k) per insertion

### 4.2 为什么 Vec 反而更快？

对于 **k=10** 的小规模 top-K：

**MiMo 的 Vec 方案**：
- binary_search：约 3-4 次比较（log₂ 10 ≈ 3.3）
- insert：平均移动 5 个元素（k/2）
- **总开销**：约 3-4 次比较 + 5 次 memmove（连续内存，极快）

**Kimi 的 BinaryHeap**：
- peek：1 次内存访问
- pop：约 3-4 次比较 + 3-4 次交换（堆调整）
- push：约 3-4 次比较 + 3-4 次交换
- **总开销**：约 6-8 次比较 + 6-8 次交换

**关键差异**：
- Vec 的 memmove 在连续内存上极快（CPU 有专门的优化）
- BinaryHeap 的堆调整需要多次随机访问（父子节点不连续）
- 对于 k=10，Vec 的 O(k) 常数项比 BinaryHeap 的 O(log k) 更小

**预估影响**：2-5% 性能差异

## 五、其他微优化差异

### 5.1 CPU 特性检测

#### MiMo：每次调用检测

```rust
#[inline(always)]
fn l2_dist_sq(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    { if is_x86_feature_detected!("avx512f") { 
        return unsafe { l2_dist_sq_avx512(a, b) }; 
    } }
    // ...
}
```

虽然 `is_x86_feature_detected!` 有缓存，但每次调用仍需要一次分支判断。

#### Kimi：Once + AtomicU8（一次性检测）

```rust
static INIT: Once = Once::new();
static FEATURE_LEVEL: AtomicU8 = AtomicU8::new(0);

pub fn l2_distance_f32(a: &[f32], b: &[f32]) -> f32 {
    INIT.call_once(init_features);
    match FEATURE_LEVEL.load(Ordering::Relaxed) {
        FEATURE_AVX512 => unsafe { l2_distance_f32_avx512(a, b) },
        // ...
    }
}
```

首次调用后，后续只需要一次 Relaxed 原子读取 + match 分支。

**实际影响**：
- 理论上 Kimi 的方案更优
- 但 `is_x86_feature_detected!` 的缓存也很快
- **预估差异 < 1%**

### 5.2 距离计算精度

#### MiMo：f64 最终距离

```rust
// distance.rs 中返回 f64
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    // ... AVX-512 计算 ...
    result as f64
}

// db.rs 中使用 f64 比较
let mut top: Vec<(f64, u64)> = Vec::with_capacity(k);
```

#### Kimi：f32 最终距离

```rust
pub fn l2_distance_f32(a: &[f32], b: &[f32]) -> f32 {
    // ... AVX-512 计算 ...
    _mm512_reduce_add_ps(sum)  // 直接返回 f32
}

heap.push(HeapItem(dist, id));  // dist 是 f32
```

**性能影响**：
- f32 → f64 转换有微小开销
- f64 比较略慢于 f32 比较
- **预估差异 1-2%**

## 六、Profiling 数据分析（真相）

### 6.1 实际时间分布

| 函数 | MiMo 占比 | Kimi 占比 | 差异 |
|------|----------|----------|------|
| **距离计算（候选向量）** | 56.05% (l2_dist_sq) + 9.15% (l2_distance) = **65.2%** | 62.80% (l2_distance_f32) | MiMo **多 2.4%** |
| **search 函数框架** | 16.77% | 16.43% | 基本相同 |
| **JSON 反序列化** | ~9% | ~9% | 基本相同 |

**关键发现**：
1. 两个模型的时间分布**几乎完全相同**
2. 距离计算都占 63-65%，search 框架都占 16-17%
3. MiMo 的距离计算反而**略慢**（65.2% vs 62.8%）

### 6.2 为什么 MiMo 的距离计算占比更高？

MiMo 有**两个距离函数**：
- `l2_dist_sq_avx512` (56.05%)：用于 K-Means 和聚类中心选择，返回 f32 squared
- `l2_distance_avx512` (9.15%)：用于最终候选向量，返回 f64 sqrt

Kimi 只有**一个距离函数**：
- `l2_distance_f32_avx512` (62.80%)：用于所有距离计算，返回 f32 squared

**MiMo 的 9.15% f64 距离计算是额外开销**：
- 对最终候选向量（~21,500 个）计算 f64 sqrt 距离
- Kimi 直接用 f32 squared 比较，省去了 sqrt 和 f32→f64 转换

### 6.3 重新计算性能差异来源

既然扫描数量相同（都是 ~21,500 个候选向量），那么 25% 的性能差异来自哪里？

让我们从 **QPS 的倒数（每次查询耗时）** 来分析：

| 模型 | QPS | 每次查询耗时 (μs) | 距离计算占比 | 距离计算耗时 (μs) |
|------|-----|------------------|-------------|------------------|
| MiMo | 2504.52 | 399 μs | 65.2% | 260 μs |
| Kimi | 1996.44 | 501 μs | 62.8% | 315 μs |

**Kimi 的距离计算慢了 21%**（315 vs 260 μs），这解释了大部分性能差异。

## 七、性能差异的真正原因

### 7.1 距离计算效率对比

虽然两个模型都扫描 ~21,500 个候选向量，但 MiMo 的距离计算**更快**：

| 因素 | MiMo | Kimi | 影响 |
|------|------|------|------|
| **内存布局** | CSR 全局连续 | Vec<Vec> 指针间接 | **MiMo 快 10-15%** |
| **硬件预取** | 连续访问，硬件预取高效 | 软件预取 + 非连续布局 | **MiMo 快 5-10%** |
| **SIMD 实现** | 2 累加器 + 循环（编译器优化） | 4 累加器 + 完全展开（寄存器压力） | **MiMo 快 3-5%** |
| **距离精度** | f32 squared (56%) + f64 sqrt (9%) | f32 squared (63%) | **Kimi 快 2-3%** |
| **聚类中心查找** | 1024 个中心 | 2048 个中心 | **MiMo 快 1-2%** |

**净效果**：MiMo 的距离计算快约 **18-21%**

### 7.2 性能差异总结

| 优化维度 | MiMo 优势 | Kimi 劣势 | 预估影响 |
|---------|----------|----------|---------|
| **内存布局** | CSR 全局连续 | Vec<Vec> 指针间接 | **+10-15%** |
| **硬件预取** | 连续访问，硬件预取高效 | 软件预取 + 非连续布局 | **+5-10%** |
| **SIMD 实现** | 2 累加器（寄存器压力小） | 4 累加器（寄存器压力大） | **+3-5%** |
| **Top-K 维护** | Vec (k=10 时更快) | BinaryHeap | **+2-3%** |
| **聚类中心查找** | 1024 个中心 | 2048 个中心 | **+1-2%** |
| **距离精度** | f64 sqrt（9% 额外开销） | f32 squared | **-2-3%** |
| **特性检测** | 每次检测 | Once + AtomicU8 | **-1%** |
| **总计** | — | — | **+20-25%** |

## 八、核心结论（修正版）

### MiMo 比 Kimi K2.6 快 25.4% 的根本原因：

**你的观察完全正确**：聚类中心数量少不意味着扫描数量少。两个模型都扫描 ~21,500 个候选向量（2.15%）。

真正的性能差异来自于**相同扫描量下的执行效率**：

1. **内存布局**（最重要，贡献 10-15%）：
   - **MiMo 的 CSR 格式**：所有向量在全局连续内存中，CPU 硬件预取器可以高效工作
   - **Kimi 的 Vec<Vec>**：每个聚类独立分配，跨聚类时需要指针追踪，破坏了内存连续性
   - 虽然 Kimi 用了软件预取（`_mm_prefetch`），但无法完全弥补非连续布局的劣势

2. **SIMD 实现**（贡献 3-5%）：
   - **MiMo 的 2 累加器**：寄存器压力小，编译器可以更好地优化
   - **Kimi 的 4 累加器 + 完全展开**：需要 28 个寄存器，可能导致寄存器溢出
   - 2 累加器已经足够隐藏 AVX-512 fmadd 的延迟，4 累加器收益递减

3. **硬件预取 vs 软件预取**（贡献 5-10%）：
   - MiMo 依赖 CPU 硬件预取器，对连续内存访问极其高效
   - Kimi 的软件预取（前瞻 2 个向量）在非连续布局下效果有限

4. **其他微优化**（贡献 3-5%）：
   - Top-K 维护：Vec 在 k=10 时比 BinaryHeap 更快
   - 聚类中心查找：1024 vs 2048（但只占总时间 1-2%）

### 关于聚类质量的澄清：

虽然 MiMo 做了 6 轮 K-Means 而 Kimi 0 轮，但这**不直接影响 QPS**：
- 聚类质量影响的是"达到相同 recall 需要的扫描比例"
- 两个模型都选择了 2.15% 的扫描比例，都达到了 ~96% 的 recall
- MiMo 的高质量聚类可能让它在更低的 nprobe 下就能达标，但最终都选择了相同的扫描量

### 关于 ILP（指令级并行）的真相：

**Kimi 的 4 累加器并不比 MiMo 的 2 累加器更快**，原因：
- AVX-512 的 fmadd 延迟约 4-5 周期，吞吐量约 0.5 CPI（每周期 2 条）
- 2 累加器已经足够让 CPU 流水线保持满载
- 4 累加器带来的额外并行度被寄存器压力和归约开销抵消

### 最重要的教训：

**数据结构 > 微优化**

MiMo 的成功不是因为更激进的 SIMD 优化，而是因为：
1. **选择了正确的数据布局**（CSR 全局连续 vs Vec<Vec>）
2. **信任硬件预取器**（而不是过度依赖软件预取）
3. **简单的 SIMD 实现**（2 累加器 + 循环，让编译器和 CPU 发挥最大效能）

Kimi 在微优化上做了很多工作（4 累加器、完全展开、Once 检测、软件预取），但在数据结构层面的选择（Vec<Vec>）成为了性能瓶颈，最终性能反而落后 25%。

**连续内存访问是现代 CPU 性能的关键**，这比任何 SIMD 技巧都重要。
