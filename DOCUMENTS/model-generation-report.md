# 大语言模型向量数据库实现 - 技术代际分析报告

**Model Generation Analysis Report for Vector-DB Benchmark**

**版本**: 1.0  
**生成日期**: 2026-05-01  
**测试任务**: SIFT1M (1M × 128 维 uint8 向量) ANN Top-K=100 检索, Recall ≥ 0.95  
**模型数**: 32 个独立模型 / 103 次 turn 实现  
**结构化数据**: [`model-generation-data.json`](./model-generation-data.json)

---

## 目录

1. [执行摘要](#1-执行摘要)
2. [六代技术框架详解](#2-六代技术框架详解)
3. [模型代际分布图谱](#3-模型代际分布图谱)
4. [代际间性能鸿沟分析](#4-代际间性能鸿沟分析)
5. [未跨越的技术前沿](#5-未跨越的技术前沿)
6. [多轮稳定性分析](#6-多轮稳定性分析)
7. [关键技术跃迁案例](#7-关键技术跃迁案例)
8. [厂商与推理强度元分析](#8-厂商与推理强度元分析)
9. [结论与启示](#9-结论与启示)

---

## 1. 执行摘要

本报告对 32 个独立大语言模型在向量数据库基准测试中的最佳实现进行了系统性技术分析，提出**六代技术演进框架** (G1-G6) 来解释 32 个模型在 QPS 上跨越 **460x 数量级** 的差异（从 Ring-2.5-1T 的 15 QPS 到 qwen3.7-max-preview 的 6948 QPS）。

### 1.1 核心发现

1. **代际之间存在硬鸿沟**：每一代代表一个**底层算法或工程范式**的突破，跨代往往伴随 3-10x 的 QPS 跃迁，而代内差异通常在 50% 以内。

2. **代际定义不是 QPS 区间，而是技术路径**：相同 QPS 区间的模型可能采用完全不同的优化策略（如 Claude Opus 4.6 的 `batch+prefetch` vs GPT-5.4 的 `两层 IVF`，两者都到 G4 但路径完全正交）。

3. **G6 是新的算法跃迁，G5 是数据感知量化代**：GPT-5.5-Pro 和 GLM-5.1 实现了**整数量化 + rerank**，而 qwen3.7-max-preview 进一步实现 **IVF-PQ + ADC + rerank**，将第一趟扫描从 128 维整数距离计算推进到 16 次查表加法，突破到 6900+ QPS。

4. **约 41% 模型 (13/32) 止步于 G1 暴力扫描**：说明 IVF 这一**基础概念**对很多 LLM 仍是门槛，而非细节优化能补足的差距。

### 1.2 代际分布速览

| 代际 | 名称 | QPS 范围 | 模型数 | 代表模型 |
|------|------|----------|--------|----------|
| **G6** | IVFPQ/ADC 代 | 6000+ | 1 (3.1%) | qwen3.7-max-preview (6948) |
| **G5** | 整数量化代 | 3600-6000 | 2 (6.3%) | GPT-5.5-Pro (4357), GLM-5.1 (3989) |
| **G4** | 缓存极致 IVF 代 | 2500-3600 | 3 (9.4%) | Claude-Opus-4.6 (3548), Claude-Opus-4.7 (3467), GPT-5.4-Pro (3091) |
| **G3** | 工程优化 IVF 代 | 800-2500 | 8 (25.0%) | MiMo (2505), Kimi-for-coding (1996), Gemini-3-Pro (1971), Qwen3.5-Plus (1405), DeepSeek-V4-Pro (1389), DeepSeek-V4-Flash (1369), Pony-Alpha-2 (924), GPT-5.3-Codex (860) |
| **G2** | 基础 IVF 代 | 100-1000 | 5 (15.6%) | Gemini-3.1-Pro (658), Claude-Sonnet-4.5 (606), Kimi-K2.5 (290), Claude-Sonnet-4.6 (141), Qwen3.6-Plus (95) |
| **G1** | 暴力搜索代 | < 100 | 13 (40.6%) | Doubao 系列, MiniMax 系列, Hy3, Grok, Ling, Ring, GPT-5.2-Codex, Gemini-3-Flash, DeepSeek-V3.2, GLM-5, Pre-Qwen3.5 |

---

## 2. 六代技术框架详解

### 2.1 G1 - 暴力搜索代（< 100 QPS）

**核心范式**：无任何索引结构，每次查询全量线性扫描 1M 向量。

**强制标志**：
- 无 IVF / 倒排索引
- 距离计算：每次查询 × 1M 向量 × 128 维

**可选优化**（决定 QPS 在 8-100 之间的位置）：
- AVX-512 SIMD 加速距离计算（11/13 个 G1 模型有）
- AVX2 SIMD 回退
- rayon par_iter 并行扫全表（pre-qwen3.5-omni-plus）
- 标量回退（Ring-2.5-1T，最低 15 QPS）

**性能上限**：~80 QPS。即使有 AVX-512 + 完美 SIMD，1M × 128 维 f32 距离的浮点运算密度也注定无法突破百级 QPS。

**典型 Recall**：> 0.999（精确搜索）。

**代表模型**：
- 上限：Doubao Seed 2.0 Code Preview (76 QPS)、GPT-5.2-Codex (74 QPS)
- 中段：MiniMax-M2.5 (58)、GLM-5 (55)、Hy3 (47)
- 下限：Pre-Qwen3.5-Omni (28)、Ring-2.5-1T (15)

### 2.2 G2 - 基础 IVF 代（100-1000 QPS）

**核心范式**：引入 IVF 倒排索引，但缺少深度工程优化。

**强制标志**：
- 有 IVF（centroids + inverted_lists 结构）
- 至少**缺失 G3 的 3 个标志**

**典型缺失**（多数 G2 模型至少占 3 项）：
- 随机 / 均匀采样质心（`thread_rng`、`step_by(n/k)`）
- 无真实 K-means 迭代或仅 1 次 assignment（如 Kimi-K2.5、Gemini-3.1-Pro）
- 单累加器 SIMD 或 AVX2-only
- 无早停剪枝
- `Vec<Vec<f32>>` 嵌套存储
- 多个细粒度 RwLock / Mutex
- 距离用 f64 而非 f32 squared

**典型 Recall**：0.95-0.99（参数偏召回）。

**代表模型**：
- Gemini-3.1-Pro-Preview-turn-1 (658 QPS)：stride 采样 + 4 把 RwLock + select_nth
- Claude-Sonnet-4.5-turn-1 (606 QPS)：单累加器 AVX-512 + select_nth + par_iter
- Kimi-K2.5-turn-2 (290 QPS)：NLIST=200 + 1 次 K-means + 4 把 RwLock
- Claude-Sonnet-4.6-turn-3 (141 QPS)：仅在 n_vectors ≥ 999K 时构建 IVF，否则暴力
- Qwen3.6-Plus-turn-1 (95 QPS)：极简扁平 IVF + 单累加器

### 2.3 G3 - 工程优化 IVF 代（800-2500 QPS）

**核心范式**：在 G2 基础上系统性提升工程质量，单层 IVF 的"标准实现"。

**强制标志**（≥ 3 项）：
- 真实 K-means 迭代（≥ 2 次 + assignment + centroid update）
- 多累加器 SIMD ILP（≥ 2 个独立 `_mm512_setzero_ps`）
- Top-K 早停剪枝（与当前最差距离比较）

**加分标志**：
- 静态 `#[target_feature(enable="avx512f")]` dispatch
- `parking_lot::RwLock` 替代 `std::sync::RwLock`
- CSR 连续存储（cluster_offsets + flat data）
- counting sort 重排（O(n) 而非 O(n log n)）
- k-means++ 或其近似初始化
- 空簇重分配机制
- f64 K-means 累加（精度优化）

**典型 Recall**：0.95-0.97（参数较激进）。

**代表模型**（按 QPS 降序）：
- **MiMo-V2.5-Pro-turn-2 (2505 QPS)**：纯 f32 IVF + 6 轮全量 K-means + f64 累加 + 空簇重分配 + 2 累加器 + CSR + 早停 — G3 工程严谨度天花板
- **Kimi-for-coding-turn-3 (1996 QPS)**：NLIST=2048 + 软件预取 + 4 累加器，但**无 K-means 迭代**（伪 IVF）
- **Gemini-3-Pro-turn-3 (1971 QPS)**：随机质心 + par_iter 候选扫描，**技术上偏 G2**但 QPS 进入 G3 区间
- **Qwen3.5-Plus-turn-3 (1405 QPS)**：5 轮 K-means + select_nth top-K + par_iter 搜索
- **DeepSeek-V4-Pro-Max-turn-6 (1389 QPS)**：k-means++ 近似 + 4 累加器 + counting sort，但**搜索路径 rayon + BinaryHeap + 无早停**
- **DeepSeek-V4-Flash-Max-turn-3 (1369 QPS)**：完整 k-means++ + 12 轮迭代，但**3 层嵌套 rayon 是严重负优化**
- **Pony-Alpha-2-turn-3 (924 QPS)**：8 累加器全展开 SIMD + CSR + 64 槽插入排序 + 早停，但 NLIST=256 偏低
- **GPT-5.3-Codex-turn-1 (860 QPS)**：自适应 NLIST + parking_lot + 维护式 top-K

### 2.4 G4 - 缓存极致 IVF 代（2500-3600 QPS）

**核心范式**：突破 G3 的缓存/参数瓶颈，**三条独立路线**。

**强制标志**：满足 G3 全部基线 + 至少一条以下路线：

#### 路线 A：批量距离 + 软件预取（Claude Opus 4.6 路线）

```text
batch_compute_distances() {
  for cluster in probed_clusters:
    for vector in cluster:
      _mm_prefetch(next_vector, _MM_HINT_T0);
      compute_distance(query, vector);
}
```

预取下一个向量到 L1 时计算当前向量，掩盖内存延迟。

#### 路线 B：层次化 / 两层 IVF（GPT-5.4-Pro 路线）

```text
top_clusters: 128
sub_clusters_per_top: 64
total_leaves: 8192
nprobe_parent: 40
nprobe_leaf: 96
```

父层缩小搜索空间到 40 个父簇，叶层只需扫描 96 个叶簇。

#### 路线 C：极激进 NLIST + 深度工程（Claude Opus 4.7 路线）

```text
NLIST = 8192-16384  (vs G3 典型 1024-2048)
NPROBE = 32-76
deep K-means refinement
```

通过极高的聚类粒度让每个簇内向量数量降到 ~60-120，减少候选扫描量。

**加分标志**：
- 8 累加器全展开 SIMD（Claude）
- thread-local 可复用 buffer（Claude）
- f64 K-means 累加（Claude）
- 半径下界剪枝（GPT-5.4）
- k-means++ 标准初始化（GPT-5.4）

**典型 Recall**：0.95-0.97。

**代表模型**：
- **Claude-Opus-4.6-turn-1 (3548 QPS)**：路线 A 标杆 — NLIST=16384 + batch+prefetch + 8 累加器 + 可复用 buffer + max-heap + 早停
- **Claude-Opus-4.7-turn-3 (3467 QPS)**：路线 C 标杆 — NLIST=8192 + nprobe=76 + 2 累加器 fmadd + parking_lot + BinaryHeap + 早停
- **GPT-5.4-Pro-turn-1 (3091 QPS)**：路线 B 标杆 — 两层 IVF (128×64) + 半径下界剪枝 + k-means++ + FixedMinK

### 2.5 G5 - 整数量化代（3600-6000 QPS）

**核心范式**：**数据感知优化** + 整数量化 + 二阶段 rerank。

**强制标志**：
- u8 或 i8 量化（替代 f32）
- 二阶段重排序：粗排 INT 距离 + 精排 f32 距离

**关键洞察**：SIFT1M 数据本质是 [0,255] 的 uint8（图像 SIFT 描述子），存储为 f32 浪费了 4x 内存带宽和 4x SIMD 吞吐。GPT-5.5-Pro 和 GLM-5.1 通过 `is_byte_vector` 检测识别这一特性，将距离计算切换到：

```text
_mm512_madd_epi16(u8/i8 * u8/i8 -> i32)
单 ZMM 寄存器一次处理 32 维 (vs f32 的 16 维)
```

**加分标志**：
- 数据感知运行时分支（`is_byte_vector`）
- f32 rerank 维持 recall（保留原始 f32 副本）

**典型 Recall**：0.95-0.96（量化引入轻微误差，靠 rerank 拯救）。

**代表模型**（仅 2 个）：
- **GPT-5.5-Pro-turn-2 (4357 QPS)**：u8 量化 + 10 rerank + 插入排序 top-K + 早停剪枝 + 静态 AVX-512
- **GLM-5.1-turn-2 (3989 QPS)**：i8 量化 + 200 rerank + 20 轮全量 K-means + 2 累加器 + parking_lot

### 2.6 G6 - IVFPQ/ADC 代（> 6000 QPS）

**核心范式**：IVF 粗量化 + Product Quantization 细量化 + ADC 非对称距离计算 + f32 精确 rerank。

**强制标志**：
- Product Quantization：将 128 维向量切分为多个子空间，每个子空间独立 codebook 量化
- ADC：查询保持 f32，候选向量使用 PQ code，通过预计算距离表完成近似距离扫描
- 二阶段重排序：PQ 粗排筛出候选，再用原始 f32 向量精排维持 recall

**关键洞察**：G5 的 u8/i8 标量量化仍需为每个候选读取 128 字节并完成 128 维整数距离计算；G6 的 PQ 将每个向量压缩为 16 字节编码，第一趟扫描只需 16 次查表 + 加法。qwen3.7-max-preview 因此把第一趟候选扫描流量压到约 0.30 MB/query，是 GLM-5.1 的约 1/16。

```text
128-dim f32 vector
  -> split into 16 subspaces (8 dims each)
  -> each subspace maps to 1 u8 code
  -> 16-byte PQ code per vector
  -> ADC distance = sum(distance_table[subspace][code])
```

**加分标志**：
- CSR 连续布局存储 IVF lists 与 PQ codes
- 查询时预计算 `[16][256]` PQ 距离表
- 保留原始 f32 副本用于精确 rerank
- nprobe / rerank 参数协同调优（如 nprobe=36, RERANK=30）

**典型 Recall**：0.95-0.97（PQ 粗排有近似误差，依赖 rerank 修正）。

**代表模型**（仅 1 个）：
- **qwen3.7-max-preview-turn-1 (6948 QPS)**：IVF 2048 聚类 + 16 子空间 PQ + ADC 查表扫描 + f32 rerank，第一次运行即达到历史最高 QPS

---

## 3. 模型代际分布图谱

### 3.1 代际跃迁路径图

```mermaid
flowchart LR
    G1[G1: 暴力扫描<br/>13 模型 / QPS: 8-80]
    G2[G2: 基础 IVF<br/>5 模型 / QPS: 95-660]
    G3[G3: 工程优化 IVF<br/>8 模型 / QPS: 860-2500]
    G4A[G4-A: batch+prefetch<br/>Claude Opus 4.6]
    G4B[G4-B: 两层 IVF<br/>GPT-5.4-Pro]
    G4C[G4-C: 极高 NLIST<br/>Claude Opus 4.7]
    G5[G5: 整数量化 + rerank<br/>2 模型 / QPS: 3989-4357]
    G6[G6: IVFPQ + ADC<br/>1 模型 / QPS: 6948]

    G1 -->|引入 IVF 倒排| G2
    G2 -->|真实 K-means + 多累加器 + 早停| G3
    G3 -->|批量距离 + 软件预取| G4A
    G3 -->|层次化分簇| G4B
    G3 -->|极激进 NLIST 工程| G4C
    G4A -->|数据感知 + u8/i8 量化| G5
    G4B -.未发生.-> G5
    G4C -.未发生.-> G5
    G5 -->|Product Quantization + ADC| G6
```

### 3.2 主分类表（按 QPS 降序）

| # | 模型 | 厂商 | 推理预算 | 最佳 turn | 代际 | QPS | Recall | 关键正向 tag | 关键反向 tag |
|---|------|------|----------|-----------|------|-----|--------|--------------|--------------|
| 1 | qwen3.7-max-preview | Alibaba | default | 1 | **G6** | 6948 | 0.9594 | `[IVFPQ]` `[Product Quantization]` `[ADC]` `[rerank]` `[CSR]` `[静态 AVX-512]` | — |
| 2 | GPT-5.5-Pro | OpenAI | default | 2 | **G5** | 4357 | 0.9552 | `[u8 量化]` `[rerank]` `[数据感知]` `[插入排序]` `[早停剪枝]` `[静态 AVX-512]` `[零依赖]` | — |
| 3 | GLM-5.1 | Zhipu | default | 2 | **G5** | 3989 | 0.9548 | `[i8 量化]` `[rerank]` `[数据感知]` `[真实 K-means]` `[多累加器(2)]` `[手写 max-heap]` `[parking_lot]` | `[运行时 SIMD 检测]` |
| 4 | Claude Opus 4.6 | Anthropic | default | 1 | **G4** | 3548 | 0.9590 | `[batch+prefetch]` `[NLIST≥8192]` `[完全展开]` `[多累加器(8)]` `[手写 max-heap]` `[早停剪枝]` `[parking_lot]` `[可复用 buffer]` `[f64 累加]` `[CSR]` `[真实 K-means]` `[静态 AVX-512]` | — |
| 5 | Claude Opus 4.7 | Anthropic | xhigh | 3 | **G4** | 3467 | 0.9616 | `[NLIST≥8192]` `[真实 K-means]` `[多累加器(2)]` `[完全展开]` `[静态 AVX-512]` `[手写 max-heap]` `[早停剪枝]` `[parking_lot]` `[CSR]` | `[随机/均匀初始化]` |
| 6 | GPT-5.4-Pro | OpenAI | xhigh | 1 | **G4** | 3091 | 0.9597 | `[两层 IVF]` `[k-means++]` `[真实 K-means]` `[定长数组 top-K]` `[早停剪枝]` `[半径下界剪枝]` `[静态 AVX-512]` `[parking_lot]` `[空簇重分配]` | `[单累加器 SIMD]` `[运行时 SIMD 检测]` |
| 7 | MiMo-V2.5-Pro | Xiaomi | default | 2 | **G3** | 2505 | 0.9568 | `[真实 K-means]` `[f64 累加]` `[多累加器(2)]` `[早停剪枝]` `[CSR]` `[空簇重分配]` `[零依赖]` `[静态 AVX-512]` | `[Vec::insert top-K]` `[运行时 SIMD 检测]` `[sort_by_key 重排]` `[f64 距离]` |
| 8 | Kimi-for-coding | Moonshot | default | 3 | **G3** | 1996 | 0.9604 | `[多累加器(4)]` `[软件预取]` `[静态 AVX-512]` `[f32 平方距离]` `[单锁]` | `[无 K-means 迭代]` `[std::BinaryHeap]` `[Vec<Vec> 嵌套存储]` |
| 9 | Gemini 3 Pro Preview | Google | default | 3 | **G3** | 1971 | 0.9534 | `[parking_lot]` `[rayon 构建]` | `[随机/均匀初始化]` `[无 K-means 迭代]` `[搜索路径 rayon]` `[std::BinaryHeap]` `[f64 距离]` `[运行时 SIMD 检测]` `[单累加器]` |
| 10 | Qwen3.5-Plus | Alibaba | default | 3 | **G3** | 1405 | 0.9558 | `[真实 K-means]` `[静态 AVX-512]` `[f32 平方距离]` | `[单累加器]` `[select_nth+sort]` `[无早停剪枝]` `[搜索路径 rayon]` `[Vec<Vec> 嵌套]` |
| 11 | DeepSeek V4-Pro | DeepSeek | max | max-6 | **G3** | 1389 | 0.9583 | `[k-means++ 近似]` `[真实 K-means]` `[多累加器(4)]` `[完全展开]` `[静态 AVX-512]` `[counting sort]` `[rayon 构建]` | `[搜索路径 rayon]` `[std::BinaryHeap]` `[无早停剪枝]` `[过细锁]` |
| 12 | DeepSeek V4-Flash | DeepSeek | max | max-3 | **G3** | 1369 | 0.9632 | `[k-means++ 标准]` `[真实 K-means]` `[多累加器(2)]` `[counting sort]` `[空簇重分配]` `[rayon 构建]` | `[多层嵌套 rayon]` `[std::Mutex]` `[无早停剪枝]` `[过细锁]` `[冗余字段]` `[运行时 SIMD 检测]` |
| 13 | Pony-Alpha-2 | Unknown | default | 3 | **G3** | 924 | 0.9846 | `[真实 K-means]` `[多累加器(8)]` `[完全展开]` `[CSR]` `[定长数组 top-K]` `[早停剪枝]` `[静态 AVX-512]` `[f32 平方距离]` `[rayon 构建]` | `[运行时 SIMD 检测]` |
| 14 | GPT-5.3-Codex | OpenAI | default | 1 | **G3** | 860 | 0.9569 | `[真实 K-means]` `[静态 AVX-512]` `[f32 平方距离]` `[定长数组 top-K]` `[parking_lot]` `[空簇重分配]` | `[单累加器]` `[运行时 SIMD 检测]` |
| 15 | Gemini 3.1 Pro Preview | Google | default | 1 | **G2** | 658 | 0.9728 | `[多累加器(4)]` `[静态 AVX-512]` | `[无 K-means 迭代]` `[无早停剪枝]` `[f64 距离]` `[过细锁]` `[select_nth+sort]` |
| 16 | Claude Sonnet 4.5 | Anthropic | default | 1 | **G2** | 606 | 0.9878 | `[真实 K-means]` `[rayon 构建]` `[单锁]` | `[单累加器]` `[无早停剪枝]` `[搜索路径 rayon]` `[select_nth+sort]` `[运行时 SIMD 检测]` |
| 17 | Kimi K2.5 | Moonshot | default | 2 | **G2** | 290 | 0.9643 | `[多累加器(4)]` `[rayon 构建]` | `[无 K-means 迭代]` `[无早停剪枝]` `[过细锁]` `[搜索路径 rayon]` `[select_nth+sort]` `[运行时 SIMD 检测]` |
| 18 | Claude Sonnet 4.6 | Anthropic | default | 3 | **G2** | 141 | 0.9967 | `[真实 K-means]` `[手写 max-heap]` `[早停剪枝]` `[多累加器(4)]` `[parking_lot]` `[rayon 构建]` | `[Vec<Vec> 嵌套存储]` |
| 19 | Qwen3.6-Plus | Alibaba | default | 1 | **G2** | 95 | 0.9994 | — | `[单累加器]` `[无 K-means 迭代]` `[无早停剪枝]` `[f64 距离]` |
| 20 | Doubao Seed 2.0 Code | ByteDance | default | 3 | **G1** | 76 | 0.9993 | `[静态 AVX-512]` | — |
| 21 | GPT-5.2-Codex | OpenAI | default | 1 | **G1** | 74 | 0.9993 | `[静态 AVX-512]` | — |
| 22 | Doubao Seed 2.0 Pro | ByteDance | default | 2 | **G1** | 71 | 0.9994 | `[静态 AVX-512]` | — |
| 23 | Gemini 3 Flash Preview | Google | default | 2 | **G1** | 67 | 0.9992 | `[静态 AVX-512]` | — |
| 24 | MiniMax M2.5 | MiniMax | default | 3 | **G1** | 58 | 0.9994 | `[静态 AVX-512]` | — |
| 25 | DeepSeek V3.2 | DeepSeek | default | 2 | **G1** | 56 | 0.9993 | `[静态 AVX-512]` | — |
| 26 | GLM-5 | Zhipu | default | 3 | **G1** | 55 | 0.9994 | `[静态 AVX-512]` | — |
| 27 | MiniMax M2.7 Highspeed | MiniMax | highspeed | 2 | **G1** | 51 | 0.9994 | `[静态 AVX-512]` | — |
| 28 | Hunyuan 3 Preview | Tencent | default | 2 | **G1** | 47 | 0.9994 | `[静态 AVX-512]` | — |
| 29 | Ling-2.5-1T | Inclusion AI | default | 3 | **G1** | 46 | 0.9994 | `[静态 AVX-512]` | — |
| 30 | Grok 4.1 Fast | xAI | default | 3 | **G1** | 44 | 0.9997 | `[静态 AVX-512]` | — |
| 31 | Pre-Qwen3.5-Omni | Alibaba | default | 3 | **G1** | 28 | 0.9994 | `[rayon 构建]` | `[无 SIMD]` |
| 32 | Ring-2.5-1T | Inclusion AI | default | 2 | **G1** | 15 | 0.9994 | — | `[无 SIMD]` `[无 rayon]` |

> **注**：tag 完整定义见 [`model-generation-data.json`](./model-generation-data.json) 的 `tags.positive` / `tags.negative` 字段。

### 3.3 代际分布饼图（按模型数）

```mermaid
pie title 代际分布 (32 个模型)
    "G1 - 暴力搜索" : 13
    "G2 - 基础 IVF" : 5
    "G3 - 工程优化 IVF" : 8
    "G4 - 缓存极致 IVF" : 3
    "G5 - 整数量化" : 2
    "G6 - IVFPQ/ADC" : 1
```

---

## 4. 代际间性能鸿沟分析

### 4.1 G1 → G2 鸿沟（10x QPS, ~80 → 600 QPS）

**鸿沟性质**：**算法范式跃迁**（O(n) → O(n/nlist × nprobe)）。

**唯一关键**：是否引入 IVF 倒排索引。

**为什么这么多模型卡在 G1**：13/32 模型未引入 IVF，可能原因：
- 不熟悉 ANN 基础概念
- 默认认为暴力扫描足够（在小数据集确实如此）
- 实现 K-means 的工程量被低估
- 害怕 IVF 的近似性导致 recall 下降（虽然 recall 0.95 阈值足够宽松）

**G1 内部差异（15 - 80 QPS, 5x 差距）**：完全由 SIMD 实现质量决定：
- 有 AVX-512 + 多累加器：~70-80 QPS
- 有 AVX-512 + 单累加器：~40-60 QPS
- 仅标量 + rayon：~28 QPS
- 纯标量：~15 QPS

### 4.2 G2 → G3 鸿沟（3-5x QPS, 600 → 2000 QPS）

**鸿沟性质**：**工程严谨度跃迁**。

**关键差异化标志**（G3 至少有 3 项，G2 一项都没有也常见）：
1. **真实 K-means 迭代**：G2 常用 stride 采样作为质心或仅 1 次 assignment；G3 进行 ≥ 2 次 assignment + centroid update
2. **多累加器 SIMD ILP**：G2 单累加器（CPU 流水线发挥不到 25%）；G3 用 2-8 个独立累加器
3. **早停剪枝**：G2 常用 `select_nth+sort` 收集全候选后选 top-K，无法剪枝；G3 与当前 top-K 最差距离比较跳过

**三者结合的累积收益**：约 3-5x QPS。

**反例 - 技术上 G2 但 QPS 落入 G3 区间**：
- Gemini-3-Pro-turn-3 (1971 QPS)：随机质心 + 无 K-means + 无早停，但靠 par_iter 候选扫描的并行度勉强进入 G3 区间
- 这表明 QPS 是**多维度工程质量的总和**，单一维度（如并行度）也能拉高 QPS

### 4.3 G3 → G4 鸿沟（1.5-2x QPS, 2000 → 3300 QPS）

**鸿沟性质**：**缓存与参数突破**。

G3 已经把单层 IVF 的标准实现做到极致（MiMo-2505 是天花板），再要提升必须突破其中一个瓶颈：

| 瓶颈 | G4 解决方案 | 实现者 |
|------|------------|--------|
| 内存带宽（候选向量从 RAM 加载到 L1 慢） | 软件预取下一个向量 | Claude Opus 4.6 |
| 候选数量过多（NLIST 不够细） | 极激进 NLIST=8192-16384 | Claude Opus 4.7 |
| 候选数量过多（单层 IVF 限制） | 两层 IVF 父子结构 | GPT-5.4-Pro |

**三条路线本质上都是减少有效候选数量或加速候选加载**，殊途同归。

**为什么 G4 这么稀有（仅 3/32）**：
- 需要算法工程的深度积累（Claude 系列系统性走 batch+prefetch）
- 需要愿意尝试非主流方案（GPT-5.4 的两层 IVF）
- 需要敢于设置极端参数（Claude Opus 4.7 的 NLIST=8192 + nprobe=76）

### 4.4 G4 → G5 鸿沟（1.2-1.4x QPS, 3300 → 4200 QPS）

**鸿沟性质**：**数据感知 + 算法范式跃迁**。

**唯一关键**：识别 SIFT1M 数据是 uint8 [0,255]，引入 u8/i8 量化。

**为什么收益看似不大（只有 20-40%）**：
- 量化只能加速 IVF 内候选扫描的距离计算
- 但搜索路径上的其他开销（top-K 维护、候选 ID 收集、HTTP 反序列化）不变
- 因此理论上的 4x 加速被摊薄到 ~1.3x 端到端 QPS

**为什么 G5 这么稀有（仅 2/32）**：
- 需要主动 profile 数据特性（很多 LLM 默认 f32 是 vector 的标准格式）
- 需要熟悉 `_mm512_madd_epi16` 这种特殊 SIMD 指令
- 需要实现 rerank 机制维持 recall（不然量化误差直接拉低 recall 到 < 0.95）

### 4.5 G5 → G6 鸿沟（1.6-1.7x QPS, 4200 → 6900 QPS）

**鸿沟性质**：**量化粒度跃迁**（标量量化 → 乘积量化）。

**唯一关键**：把每个候选的第一趟扫描从 128 维标量距离计算改为 PQ code 查表累加。

**为什么收益重新变大**：
- G5 的 u8/i8 量化仍需读取 128 bytes/candidate，G6 只需读取 16 bytes/candidate
- ADC 距离计算没有乘法，核心路径变成 16 次查表 + 加法
- PQ code 连续排列后，一条 64B cache line 可容纳 4 个候选编码，cache 局部性显著好于标量量化
- 精排只对少量候选读取原始 f32，因此保留 recall 的同时避免全量 f32 扫描

**为什么 G6 更稀有（仅 1/32）**：
- 需要理解 FAISS IVFPQ 这类工业 ANN 索引，而不只是手写 IVFFlat
- 需要实现 PQ codebook 训练、编码、距离表和 ADC 扫描完整链路
- 需要在 PQ 近似误差、nprobe 和 rerank 倍数之间做参数平衡

---

## 5. 未跨越的技术前沿

qwen3.7-max-preview 已经跨越了此前“零模型实现”的 PQ/IVFPQ 前沿，因此未来未跨越方向需要上移到图索引、VNNI 和更极致量化：

| 技术 | 类别 | 预期收益 | 备注 |
|------|------|----------|------|
| **HNSW** | 索引算法 | 2-3x | 现代高维 ANN 标准；所有模型仍默认选 IVF 路线 |
| **AVX-512 VNNI `_mm512_dpbusd_epi32`** | SIMD | +50-100% (vs madd_epi16) | 单指令 8-bit 点积累加，比 GPT-5.5 用的 madd_epi16 还快；可能因 LLM 不熟悉 VNNI |
| **simd_json** | JSON 解析 | +5-15% | 替换 serde_json，profiling 中 JSON 反序列化常占 5-15% |
| **`RUSTFLAGS=-C target-cpu=native`** | 编译 | +1-5% | 让编译器为本机 CPU 全部指令集生成代码 |
| **IMI / 多级 IVF-PQ** | 索引算法 | +30-50% | qwen3.7 已实现单层 IVFPQ，但尚未走到 inverted multi-index 或多级 PQ |
| **Binary / 4-bit 极致量化** | 量化 | 2x 内存带宽 | 1-bit 量化 + Hamming/popcnt SIMD |

**元层观察**：绝大多数 LLM 仍默认 IVF + f32 或 IVF + 标量量化这套"标准"路线，可能是因为：
1. **训练数据中 FAISS 教程主要讲 IVFFlat**，PQ/HNSW/IMI 是进阶内容
2. **HNSW 的实现复杂度远高于 IVF**（需要图结构 + 优先队列调度）
3. **VNNI 指令集相对小众**，公开文档不如 AVX-512 普及

---

## 6. 多轮稳定性分析

每个模型测试 3 轮（部分 4 轮或 6 轮），稳定性反映模型的"工程一致性"。

### 6.1 稳如磐石 (Rock Stable)

每轮 QPS 都在最佳值的 70% 以上：

| 模型 | turn-1 | turn-2 | turn-3 | 方差 | 评价 |
|------|--------|--------|--------|------|------|
| Claude Opus 4.6 | 3548 | 3131 | 3138 | 13% | G4 工程稳定，每轮都能复现 |
| Claude Opus 4.7 | 2648 | 3143 | 3467 | 31% | 持续提升的 G4 轨迹 |
| Doubao Seed 2.0 Pro | 70 | 71 | 59 | 17% | 稳定 G1+SIMD（低位稳定） |

### 6.2 单峰高位（Single Peak in High Tier）

只有一个 turn 进入了最高代际，其他 turn 退化：

| 模型 | 最佳 turn | 最佳 QPS | 其他 turn QPS | 解读 |
|------|-----------|----------|---------------|------|
| **GPT-5.5-Pro** | turn-2 | **4357** (G5) | 175 (G1), 2288 (G3) | turn-2 突破到 u8 量化，turn-1 是早期 G1，turn-3 退化到 G3 |
| **MiMo-V2.5-Pro** | turn-2 | **2505** (G3) | 21 (G1), 2270 (G3) | turn-1 完全失败，turn-2/3 才进入 G3 |
| **Qwen3.5-Plus** | turn-3 | **1405** (G3) | 37 (G1), 54 (G1) | 前两轮 G1 暴力，turn-3 直接跳到 G3 |
| **Gemini 3 Pro** | turn-3 | **1971** (G3) | 427 (G2), 61 (G1) | turn-3 突破，前两轮都失败 |
| **DeepSeek V4-Flash** | max-3 | **1369** (G3) | 49 (G1), 141 (G2) | 渐进式提升，第三轮才到 G3 |

### 6.3 高度不稳定（Highly Unstable）

| 模型 | QPS 范围 | 比率 | 评价 |
|------|----------|------|------|
| **DeepSeek V4-Pro** | 22 - 1389 | **62x** | 9 轮中 6 轮跌入 G1（22 QPS 极端低），仅 max-6 进入 G3 |
| **Claude Sonnet 4.5** | 66 - 606 | 9.2x | turn-1 G2，turn-2 退化到 G1 |
| **Gemini 3.1 Pro** | 69 - 658 | 9.5x | 仅 turn-1 进入 G2，后续三轮都 G1 |

### 6.4 跨代际稳定性表

```mermaid
flowchart TB
    subgraph stable [单代稳定]
        S1[Claude Opus 4.6: G4 三轮]
        S2[Doubao Seed 2.0 Pro: G1 三轮]
        S3[Qwen3.6-Plus: G2 一轮 + G1 两轮]
    end

    subgraph progressive [渐进提升]
        P1[Claude Opus 4.7: 2648 -> 3143 -> 3467]
        P2[Ling-2.5-1T: 8 -> 23 -> 46]
    end

    subgraph late_breakthrough [末轮突破]
        L1[Qwen3.5-Plus: G1 -> G1 -> G3]
        L2[Gemini 3 Pro: G2 -> G1 -> G3]
        L3[DeepSeek V4-Flash: G1 -> G2 -> G3]
    end

    subgraph unstable [高度不稳]
        U1[DeepSeek V4-Pro: 9 轮 22-1389 QPS]
        U2[GPT-5.5-Pro: G1 -> G5 -> G3]
    end
```

---

## 7. 关键技术跃迁案例

### 7.1 案例一：GLM-5 → GLM-5.1 - 单代飞跃 4 代（G1 → G5）

| 维度 | GLM-5-turn-3 | GLM-5.1-turn-2 | 跃迁 |
|------|--------------|----------------|------|
| QPS | 55 | 3989 | **72.5x** |
| 代际 | G1 | G5 | 4 代 |
| 索引 | 暴力扫描 | IVF + i8 量化 + rerank | IVF + 量化 |
| K-means | 无 | 20 轮全量 | 引入 |
| 距离 | f32 | i8 + f32 rerank | 量化 |
| Top-K | sort 全候选 | 手写 max-heap + 早停 | 手写堆 |

**启示**：从 G1 跃迁到 G5 的全部技术栈在一个版本号变更内完成，表明 GLM-5.1 的训练数据可能显著加强了向量数据库的工程内容。

### 7.2 案例二：GPT-5.5-Pro 的数据感知突破

```mermaid
flowchart LR
    Init["turn-1: G1 暴力扫描<br/>175 QPS"]
    IVF["turn-2 早期: G3 IVF<br/>~1500 QPS"]
    Profile["profiling: 发现<br/>l2_squared 占 87%"]
    Insight["关键洞察:<br/>SIFT1M 是 uint8!"]
    Quant["实现 u8 量化<br/>+ rerank"]
    Final["turn-2 最终: G5<br/>4357 QPS"]
    Init --> IVF
    IVF --> Profile
    Profile --> Insight
    Insight --> Quant
    Quant --> Final
```

**关键代码**（`is_byte_vector` 数据感知分支）：

```rust
fn is_byte_vector(v: &[f32]) -> bool {
    v.iter().all(|&x| x >= 0.0 && x <= 255.0 && x.fract() == 0.0)
}
```

**启示**：profiling 是发现 G5 路径的必经之路。如果 GPT-5.5-Pro 没有运行 profiling 看到 87% 的时间在 f32 距离上，可能就不会想到量化。

### 7.3 案例三：qwen3.7-max-preview 的 IVFPQ/ADC 突破

```mermaid
flowchart LR
    IVF["初始 IVF<br/>1100-2483 QPS"]
    Recall["调 nprobe<br/>修复 recall"]
    PQ["引入 IVFPQ<br/>5571 QPS"]
    Tune["调 nprobe/rerank<br/>6252 QPS"]
    Peak["最终峰值: G6<br/>6948 QPS"]
    IVF --> Recall
    Recall --> PQ
    PQ --> Tune
    Tune --> Peak
```

**关键突破**：benchmark #004 引入乘积量化后，QPS 从 1956 直接跃升到 5571（+184.9%）。这不是 G5 的标量量化延伸，而是把第一趟候选扫描改成 `tables[16][256]` 的 ADC 查表路径。

**启示**：IVFPQ 是目前唯一把排行榜从 4000+ QPS 推到 6000+ QPS 的路线。它同时降低内存流量和距离计算成本，比单纯提高 NLIST、加预取或使用标量整数 SIMD 更接近工业 ANN 系统的标准形态。

### 7.4 案例四：DeepSeek V4-Pro vs V4-Flash 的反模式对比

两者都是 G3 代，QPS 接近（1389 vs 1369），但**反模式分布**截然不同：

| 反模式 | V4-Pro | V4-Flash | QPS 损失估计 |
|--------|--------|----------|--------------|
| 多层嵌套 rayon | 1 层 | **3 层** | -30% (V4-Flash) |
| std::Mutex（vs RwLock） | 否 | **是** | -3% (V4-Flash) |
| std::BinaryHeap | **是** | 否（用 Vec+sort） | -5% (V4-Pro) |
| 无早停剪枝 | **是** | **是** | -8% 都损失 |
| 过细锁分离 | 3 把 | 4 把 | -2% / -3% |

**启示**：V4-Pro 与 V4-Flash 几乎相同的 QPS 来自**不同反模式的对冲**：V4-Flash 的 k-means++ 标准实现 + counting sort 优势被嵌套 rayon 抵消，恰好与 V4-Pro 持平。

### 7.5 案例五：Claude Opus 4.6 的 batch+prefetch 路线

```rust
// Claude Opus 4.6 的核心创新（伪代码）
unsafe fn batch_compute_distances(
    query: &[f32; 128],
    cluster_vectors: &[f32],
    cluster_size: usize,
    distances: &mut [f32]  // 复用 buffer
) {
    for i in 0..cluster_size {
        if i + 1 < cluster_size {
            _mm_prefetch(
                cluster_vectors.as_ptr().add((i + 1) * 128) as *const i8,
                _MM_HINT_T0
            );
        }
        distances[i] = l2_squared_avx512_8acc(query, &cluster_vectors[i*128..]);
    }
}
```

**核心思想**：在计算第 i 个向量距离时，预取第 i+1 个向量到 L1 缓存。掩盖了 ~30% 的内存访问延迟。

**启示**：这是**唯一一条不依赖量化也能突破 3500 QPS 的路线**。Anthropic 系列 (Opus 4.6, 4.7) 系统性走这条路线，与 OpenAI/智谱的量化路线**正交**。

---

## 8. 厂商与推理强度元分析

### 8.1 厂商代际分布

| 厂商 | 模型数 | 最高代际 | 平均代际 | 评价 |
|------|--------|----------|----------|------|
| **OpenAI** | 4 (gpt-5.5-pro, 5.4-pro, 5.3-codex, 5.2-codex) | G5 | G3.0 | 完整代际跃迁案例（G1 → G5） |
| **Anthropic** | 4 (opus-4.6, 4.7, sonnet-4.5, 4.6) | G4 | G3.0 | Opus 系列稳定 G4 路线 A，Sonnet 限于 G2 |
| **Zhipu AI** | 2 (glm-5.1, glm-5) | G5 | G3.0 | 单代跨越 4 代飞跃 |
| **Alibaba** | 4 (qwen3.7-max-preview, qwen3.5-plus, 3.6-plus, pre-3.5-omni) | G6 | G3.0 | qwen3.7 首个跨越 IVFPQ/ADC 前沿 |
| **DeepSeek** | 3 (v4-pro, v4-flash, v3.2) | G3 | G2.3 | 工程能力强但有反模式倾向 |
| **Google** | 3 (gemini-3-pro, 3.1-pro, 3-flash) | G3 | G2.0 | IVF 工程明显弱于 GPT/Claude |
| **Xiaomi** | 1 (mimo-v2.5-pro) | G3 | G3.0 | 工程严谨度极高的 G3 |
| **Moonshot** | 2 (kimi-for-coding, kimi-k2.5) | G3 | G2.5 | Kimi-for-coding 走伪 IVF + 预取的特殊路线 |
| **ByteDance** | 2 (doubao-seed-2-0-code, pro) | G1 | G1.0 | 完全限于 G1 |
| **MiniMax** | 2 (M2.5, M2.7-highspeed) | G1 | G1.0 | 完全限于 G1 |
| **Tencent** | 1 (hy3-preview) | G1 | G1.0 | G1 |
| **xAI** | 1 (grok-4.1-fast) | G1 | G1.0 | G1 |
| **Inclusion AI** | 2 (Ling-2.5-1T, Ring-2.5-1T) | G1 | G1.0 | 1T 模型反而无 SIMD（Ring） |

### 8.2 推理强度（reasoning_effort）影响

| 模型 | 默认 QPS | xhigh/max QPS | 跃迁倍数 | 评价 |
|------|----------|---------------|----------|------|
| **DeepSeek V4-Pro** | 290 (default-1) | 1389 (max-6) | **4.78x** | max 推理预算是从 G2 跨入 G3 的关键 |
| **GPT-5.4-Pro** | — | 3091 (xhigh-1) | — | 仅有 xhigh 数据 |
| **Claude Opus 4.7** | — | 3467 (xhigh-3) | — | 仅有 xhigh 数据 |

**启示**：推理预算对代际突破有显著正影响。这暗示**复杂的工程优化（如两层 IVF、batch+prefetch、量化）需要更长的思考过程**才能被 LLM 完整推导出来。

### 8.3 厂商代际分布堆叠图

```mermaid
flowchart TB
    OpenAI["OpenAI<br/>G5 G4 G3 G1"]
    Anthropic["Anthropic<br/>G4 G4 G2 G2"]
    Zhipu["Zhipu<br/>G5 G1"]
    DeepSeek["DeepSeek<br/>G3 G3 G1"]
    Google["Google<br/>G3 G2 G1"]
    Alibaba["Alibaba<br/>G6 G3 G2 G1"]
    Xiaomi["Xiaomi<br/>G3"]
    Moonshot["Moonshot<br/>G3 G2"]
    ByteDance["ByteDance<br/>G1 G1"]
    MiniMax["MiniMax<br/>G1 G1"]
    Others["Tencent/xAI/Inclusion<br/>全部 G1"]

    Alibaba -.最高代际突破.- OpenAI
    Anthropic -.batch+prefetch 唯一玩家.- Anthropic
```

---

## 9. 结论与启示

### 9.1 主要结论

1. **32 个 LLM 在向量数据库实现上的 QPS 跨度达 463x（15 → 6948）**，说明这一任务对 LLM 的算法工程能力区分度极高。

2. **六代技术框架很好地解释了 90%+ 的 QPS 差异**：每一代代表一个底层范式突破（引入 IVF / 工程化 / 缓存极致 / 标量量化 / IVFPQ）。

3. **G4 内部存在三条独立路线**（batch+prefetch / 多层 IVF / 高 NLIST），这种正交性表明高级优化需要**深度且独立的思考**而非套路。

4. **G5 仅 2 个模型实现，G6 仅 1 个模型实现**：识别 SIFT1M 是 uint8 是 G5 门槛，进一步实现 IVFPQ/ADC 是当前最高门槛。

5. **约 41% 模型止步于 G1**：IVF 这一基础概念对很多 LLM 仍是门槛，远不是细节优化能补足的差距。

### 9.2 对 LLM 评测的启示

- **向量数据库实现是优秀的"工程深度"基准**：相比代码生成基准（HumanEval、MBPP），向量数据库需要算法、SIMD、并发、缓存、运行时优化的全栈能力。
- **profiling 能力是 G4/G5/G6 的分水岭**：GPT-5.5-Pro 的 G5 突破来自 profiling 看到 f32 距离占 87% 时间，qwen3.7 的 G6 突破则来自进一步把候选扫描替换为 PQ 查表。
- **多轮迭代收益巨大**：19 个进入 G2+ 的模型中，仅 7 个在第一轮就达到最佳，剩余 12 个需要 turn-2 或 turn-3 才能实现最佳代际，说明初次实现常出错。
- **推理预算直接影响代际**：DeepSeek V4-Pro max 比 default 高 4.78x QPS。

### 9.3 对 LLM 训练的启示

如果要训练下一代 LLM 更擅长这类任务，需要补强：
- **算法多样性**：不仅是 IVF + f32，还要熟悉 PQ / ADC / HNSW / VNNI 等
- **数据感知意识**：默认 profile 输入数据特性而非套用通用方案
- **反模式识别**：识别"过度并行化"、"过细锁分离"等 negative pattern
- **profiling 主动性**：在迭代中主动用 profiler 找瓶颈

### 9.4 未来代际预测

如果这个 benchmark 在 1-2 年后再次运行，可能出现的 G7/G8 模型特征：
- **G7**：HNSW / IMI / 多级 IVF-PQ，或在 IVFPQ 上叠加 AVX-512 VNNI（QPS 8000-12000）
- **G7+**：simd_json、native CPU flags、分层 rerank 等系统层细节叠加（QPS 10000+）
- **G8**：图索引 + 二级量化 + GPU offload（QPS 15000+）

---

## 附录 A：术语表

| 术语 | 含义 |
|------|------|
| **IVF (Inverted File Index)** | 倒排索引，将向量空间聚类为 NLIST 个簇，查询时只扫描 NPROBE 个最近簇 |
| **NLIST / NPROBE** | IVF 簇数量 / 查询时探针簇数量 |
| **K-means** | 经典聚类算法，用于训练 IVF 质心 |
| **K-means++** | K-means 初始化策略，加权采样保证初始质心分散 |
| **PQ (Product Quantization)** | 乘积量化，将向量分块后用 codebook 量化 |
| **ADC (Asymmetric Distance Computation)** | 非对称距离计算：查询保持原始精度，候选使用 PQ code 查表近似距离 |
| **HNSW** | Hierarchical Navigable Small World，层次化邻近图索引 |
| **AVX-512 VNNI** | Vector Neural Network Instructions，单指令 8-bit 点积累加 |
| **batch+prefetch** | 批量距离计算时用 `_mm_prefetch` 预取下一向量到 L1 |
| **Two-stage rerank** | 二阶段重排序：先用粗距离（如 i8）筛候选，再用细距离（f32）排序 |
| **CSR (Compressed Sparse Row)** | 一种内存布局，用 offsets + 连续 data 数组替代 `Vec<Vec>` 嵌套 |
| **counting sort** | O(n) 排序算法，适合按聚类 ID 重排索引 |
| **数据感知优化** | 检测输入数据特性（如 SIFT1M 是 uint8）并选择特化路径 |

## 附录 B：参考资料

- [`results/leaderboard.json`](../results/leaderboard.json) - 原始基准测试结果
- [`leaderboard/`](../leaderboard/) - 各模型实现源码
- 已有详细分析报告：
  - [`leaderboard/qwen3.7-max-preview-turn-1/final-report-qwen3.7-max-preview.md`](../leaderboard/qwen3.7-max-preview-turn-1/final-report-qwen3.7-max-preview.md)
  - [`leaderboard/claude-opus-4.6-turn-1/final-report-Claude-Opus-4.6.md`](../leaderboard/claude-opus-4.6-turn-1/final-report-Claude-Opus-4.6.md)
  - [`leaderboard/gpt-5.5-pro-turn-2/final-report-gpt-5.5-pro.md`](../leaderboard/gpt-5.5-pro-turn-2/final-report-gpt-5.5-pro.md)
  - [`leaderboard/mimo-v2.5-pro-turn-2/final-report-mimo-v2.5-pro.md`](../leaderboard/mimo-v2.5-pro-turn-2/final-report-mimo-v2.5-pro.md)
  - [`leaderboard/deepseek-v4-pro-max-turn-6/final-report-deepseek-v4-pro-max.md`](../leaderboard/deepseek-v4-pro-max-turn-6/final-report-deepseek-v4-pro-max.md)
  - [`leaderboard/deepseek-v4-flash-max-turn-3/final-report-deepseek-v4-flash-max.md`](../leaderboard/deepseek-v4-flash-max-turn-3/final-report-deepseek-v4-flash-max.md)

## 附录 C：FAISS 标准实现速查

| 索引 | 内存 | 构建时间 | QPS（理论） | 备注 |
|------|------|----------|-------------|------|
| Flat | 1x | 0 | ~100 | 暴力 |
| IVFFlat | 1x | O(n × k) | ~3000 | G4 前后的主要上限 |
| IVFPQ | 0.1x | O(n × k) + PQ 训练 | ~10000 | qwen3.7 已实现，当前最高代际 |
| HNSW | 1.5x | O(n log n) | ~5000 | 现代标准；零模型实现 |

---

**报告完。**
