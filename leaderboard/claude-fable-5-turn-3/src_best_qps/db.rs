use crate::api::*;
use crate::distance::{dot, l2_sq};
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

const DIM: usize = 128;
const NPROBE: usize = 40;
const RERANK: usize = 130;
const REBUILD_THRESHOLD: usize = 10_000;

struct Index {
    nlist: usize,
    dim: usize,
    centroids: Vec<f32>,          // nlist * dim (full precision)
    qcentroids: Vec<u8>,          // nlist * dim (quantized)
    cluster_qdata: Vec<Vec<u8>>,  // per-cluster quantized vectors (row-major)
    cluster_data: Vec<Vec<f32>>,  // per-cluster full-precision vectors
    cluster_ids: Vec<Vec<u64>>,   // per-cluster ids
    qmin: f32,
    qscale: f32, // q = (x - qmin) * qscale
    total: usize,
}

pub struct VectorDB {
    pending: Mutex<Vec<(u64, Vec<f32>)>>,
    pending_count: AtomicUsize,
    index: RwLock<Option<Index>>,
}

#[derive(PartialEq)]
struct HeapItem(f32, u64);
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.partial_cmp(&o.0).unwrap_or(std::cmp::Ordering::Equal)
    }
}

// (quantized distance, cluster, offset) max-heap item
#[derive(PartialEq, Eq)]
struct QItem(i32, u32, u32);
impl PartialOrd for QItem {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for QItem {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.cmp(&o.0)
    }
}

impl VectorDB {
    pub fn new() -> Self {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(4).build_global();
        VectorDB {
            pending: Mutex::new(Vec::new()),
            pending_count: AtomicUsize::new(0),
            index: RwLock::new(None),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut g = self.pending.lock().unwrap();
        g.push((id, vector));
        self.pending_count.store(g.len(), Ordering::Release);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let n = vectors.len();
        let mut g = self.pending.lock().unwrap();
        g.extend(vectors);
        self.pending_count.store(g.len(), Ordering::Release);
        n
    }

    fn maybe_build(&self) {
        let pending_len = self.pending_count.load(Ordering::Acquire);
        if pending_len == 0 {
            return;
        }
        let index_total = self
            .index
            .read()
            .unwrap()
            .as_ref()
            .map(|i| i.total)
            .unwrap_or(0);
        if pending_len < REBUILD_THRESHOLD && index_total > 0 {
            return; // trickle of inserts: brute force over pending
        }
        if index_total == 0 && pending_len < 2000 {
            return; // tiny dataset: brute force
        }
        let mut idx_guard = self.index.write().unwrap();
        let mut pend_guard = self.pending.lock().unwrap();
        if pend_guard.is_empty() {
            return; // another thread built it
        }
        let mut all: Vec<(u64, Vec<f32>)> = Vec::new();
        if let Some(old) = idx_guard.take() {
            for (data, ids) in old.cluster_data.iter().zip(old.cluster_ids.iter()) {
                for (j, &id) in ids.iter().enumerate() {
                    all.push((id, data[j * old.dim..(j + 1) * old.dim].to_vec()));
                }
            }
        }
        all.append(&mut *pend_guard);
        self.pending_count.store(0, Ordering::Release);
        drop(pend_guard);
        *idx_guard = Some(build_index(all));
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        self.maybe_build();
        let k = top_k as usize;
        if k == 0 {
            return Vec::new();
        }
        let mut heap: std::collections::BinaryHeap<HeapItem> =
            std::collections::BinaryHeap::with_capacity(k + 1);

        let idx_guard = self.index.read().unwrap();
        if let Some(idx) = idx_guard.as_ref() {
            search_index(idx, vector, k, &mut heap);
        }
        if self.pending_count.load(Ordering::Acquire) > 0 {
            let pend = self.pending.lock().unwrap();
            for (id, v) in pend.iter() {
                let d = l2_sq(vector, v);
                push_topk(&mut heap, k, d, *id);
            }
        }
        let mut results: Vec<SearchResult> = heap
            .into_sorted_vec()
            .into_iter()
            .map(|HeapItem(d, id)| SearchResult {
                id,
                distance: (d as f64).sqrt(),
            })
            .collect();
        results.truncate(k);
        results
    }
}

#[inline]
fn push_topk(heap: &mut std::collections::BinaryHeap<HeapItem>, k: usize, d: f32, id: u64) {
    if heap.len() < k {
        heap.push(HeapItem(d, id));
    } else if d < heap.peek().unwrap().0 {
        heap.pop();
        heap.push(HeapItem(d, id));
    }
}

/// Squared L2 between an i16 query and a u8 database vector (128 dims), AVX-512BW.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
#[inline]
unsafe fn l2_sq_u8_128(q: *const i16, v: *const u8) -> i32 {
    let qv0 = _mm512_loadu_si512(q as *const __m512i);
    let qv1 = _mm512_loadu_si512(q.add(32) as *const __m512i);
    let qv2 = _mm512_loadu_si512(q.add(64) as *const __m512i);
    let qv3 = _mm512_loadu_si512(q.add(96) as *const __m512i);
    let v0 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(v as *const __m256i));
    let v1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(v.add(32) as *const __m256i));
    let v2 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(v.add(64) as *const __m256i));
    let v3 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(v.add(96) as *const __m256i));
    let d0 = _mm512_sub_epi16(qv0, v0);
    let d1 = _mm512_sub_epi16(qv1, v1);
    let d2 = _mm512_sub_epi16(qv2, v2);
    let d3 = _mm512_sub_epi16(qv3, v3);
    let acc0 = _mm512_add_epi32(_mm512_madd_epi16(d0, d0), _mm512_madd_epi16(d1, d1));
    let acc1 = _mm512_add_epi32(_mm512_madd_epi16(d2, d2), _mm512_madd_epi16(d3, d3));
    _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn scan_cluster_u8(
    q: *const i16,
    base: *const u8,
    n: usize,
    c: u32,
    rerank: usize,
    cand: &mut std::collections::BinaryHeap<QItem>,
) {
    let mut thresh = if cand.len() < rerank {
        i32::MAX
    } else {
        cand.peek().unwrap().0
    };
    for j in 0..n {
        _mm_prefetch(base.add(j * 128 + 512) as *const i8, _MM_HINT_T0);
        let d = l2_sq_u8_128(q, base.add(j * 128));
        if d < thresh {
            if cand.len() >= rerank {
                cand.pop();
            }
            cand.push(QItem(d, c, j as u32));
            if cand.len() >= rerank {
                thresh = cand.peek().unwrap().0;
            }
        }
    }
}

#[inline]
fn l2_sq_u8_generic(q: &[i16], v: &[u8]) -> i32 {
    let mut s = 0i32;
    for i in 0..q.len().min(v.len()) {
        let d = q[i] as i32 - v[i] as i32;
        s += d * d;
    }
    s
}

fn search_index(
    idx: &Index,
    query: &[f32],
    k: usize,
    heap: &mut std::collections::BinaryHeap<HeapItem>,
) {
    let dim = idx.dim;
    let nlist = idx.nlist;
    let nprobe = NPROBE.min(nlist);

    // quantize query to i16
    let mut qq = vec![0i16; dim];
    for d in 0..dim.min(query.len()) {
        let t = ((query[d] - idx.qmin) * idx.qscale).round();
        qq[d] = t.clamp(-32000.0, 32000.0) as i16;
    }

    let use_avx = dim == 128 && cfg!(target_arch = "x86_64") && is_x86_feature_detected!("avx512bw");

    // distances to all centroids (quantized scan when possible)
    let mut cd: Vec<(i32, u32)> = Vec::with_capacity(nlist);
    if use_avx {
        unsafe {
            let qp = qq.as_ptr();
            let base = idx.qcentroids.as_ptr();
            for c in 0..nlist {
                _mm_prefetch(base.add(c * 128 + 512) as *const i8, _MM_HINT_T0);
                let d = l2_sq_u8_128(qp, base.add(c * 128));
                cd.push((d, c as u32));
            }
        }
    } else {
        for c in 0..nlist {
            let d = l2_sq(query, &idx.centroids[c * dim..(c + 1) * dim]);
            cd.push(((d * 1000.0) as i32, c as u32));
        }
    }
    if nprobe < nlist {
        cd.select_nth_unstable_by_key(nprobe - 1, |x| x.0);
        // visit closest clusters first so the pruning threshold tightens quickly
        cd[..nprobe].sort_unstable_by_key(|x| x.0);
    }

    let rerank = RERANK.max(k * 3);
    let mut cand: std::collections::BinaryHeap<QItem> =
        std::collections::BinaryHeap::with_capacity(rerank + 1);

    for &(_, c) in cd[..nprobe].iter() {
        let qdata = &idx.cluster_qdata[c as usize];
        let n = idx.cluster_ids[c as usize].len();
        if use_avx {
            unsafe {
                scan_cluster_u8(qq.as_ptr(), qdata.as_ptr(), n, c, rerank, &mut cand);
            }
        } else {
            for j in 0..n {
                let d = l2_sq_u8_generic(&qq, &qdata[j * dim..(j + 1) * dim]);
                if cand.len() < rerank {
                    cand.push(QItem(d, c, j as u32));
                } else if d < cand.peek().unwrap().0 {
                    cand.pop();
                    cand.push(QItem(d, c, j as u32));
                }
            }
        }
    }

    // rerank candidates with full precision
    for QItem(_, c, j) in cand.into_iter() {
        let c = c as usize;
        let j = j as usize;
        let v = &idx.cluster_data[c][j * dim..(j + 1) * dim];
        let d = l2_sq(query, v);
        push_topk(heap, k, d, idx.cluster_ids[c][j]);
    }
}

fn build_index(all: Vec<(u64, Vec<f32>)>) -> Index {
    let n = all.len();
    let dim = if n > 0 { all[0].1.len() } else { DIM };
    // flatten
    let mut data: Vec<f32> = Vec::with_capacity(n * dim);
    let mut ids: Vec<u64> = Vec::with_capacity(n);
    for (id, v) in all.into_iter() {
        ids.push(id);
        data.extend_from_slice(&v);
    }
    let nlist = (n / 500).clamp(1, 2048);
    // ---- train k-means on a sample ----
    let sample_size = (nlist * 48).min(n);
    let step = n / sample_size.max(1);
    let mut sample: Vec<f32> = Vec::with_capacity(sample_size * dim);
    for i in 0..sample_size {
        let s = i * step;
        sample.extend_from_slice(&data[s * dim..(s + 1) * dim]);
    }
    let centroids = kmeans(&sample, sample_size, dim, nlist, 7);
    // ---- assign all points ----
    let norms: Vec<f32> = (0..nlist)
        .map(|c| {
            let cv = &centroids[c * dim..(c + 1) * dim];
            dot(cv, cv)
        })
        .collect();
    let assign: Vec<u32> = (0..n)
        .into_par_iter()
        .map(|i| argmin_centroid(&data[i * dim..(i + 1) * dim], &centroids, &norms, nlist, dim))
        .collect();
    // ---- quantization params (global min/max) ----
    let (qmin, qmax) = data
        .par_chunks(1 << 16)
        .map(|ch| {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &x in ch {
                if x < lo {
                    lo = x;
                }
                if x > hi {
                    hi = x;
                }
            }
            (lo, hi)
        })
        .reduce(
            || (f32::INFINITY, f32::NEG_INFINITY),
            |a, b| (a.0.min(b.0), a.1.max(b.1)),
        );
    let range = (qmax - qmin).max(1e-9);
    let qscale = 255.0 / range;
    // ---- quantized centroids ----
    let qcentroids: Vec<u8> = centroids
        .iter()
        .map(|&x| ((x - qmin) * qscale).round().clamp(0.0, 255.0) as u8)
        .collect();
    // ---- group per cluster ----
    let mut counts = vec![0usize; nlist];
    for &a in &assign {
        counts[a as usize] += 1;
    }
    let mut cluster_data: Vec<Vec<f32>> = counts
        .iter()
        .map(|&c| Vec::with_capacity(c * dim))
        .collect();
    let mut cluster_qdata: Vec<Vec<u8>> = counts
        .iter()
        .map(|&c| Vec::with_capacity(c * dim))
        .collect();
    let mut cluster_ids: Vec<Vec<u64>> =
        counts.iter().map(|&c| Vec::with_capacity(c)).collect();
    for i in 0..n {
        let c = assign[i] as usize;
        let v = &data[i * dim..(i + 1) * dim];
        cluster_data[c].extend_from_slice(v);
        for &x in v {
            let q = ((x - qmin) * qscale).round().clamp(0.0, 255.0) as u8;
            cluster_qdata[c].push(q);
        }
        cluster_ids[c].push(ids[i]);
    }
    Index {
        nlist,
        dim,
        centroids,
        qcentroids,
        cluster_qdata,
        cluster_data,
        cluster_ids,
        qmin,
        qscale,
        total: n,
    }
}

#[inline]
fn argmin_centroid(x: &[f32], centroids: &[f32], norms: &[f32], nlist: usize, dim: usize) -> u32 {
    let mut best = f32::INFINITY;
    let mut best_c = 0u32;
    for c in 0..nlist {
        let score = norms[c] - 2.0 * dot(x, &centroids[c * dim..(c + 1) * dim]);
        if score < best {
            best = score;
            best_c = c as u32;
        }
    }
    best_c
}

fn kmeans(sample: &[f32], nsamp: usize, dim: usize, nlist: usize, iters: usize) -> Vec<f32> {
    let mut centroids = vec![0f32; nlist * dim];
    for i in 0..nlist {
        let src = (i * nsamp / nlist) * dim;
        centroids[i * dim..(i + 1) * dim].copy_from_slice(&sample[src..src + dim]);
    }
    if nlist <= 1 {
        return centroids;
    }
    for _ in 0..iters {
        let norms: Vec<f32> = (0..nlist)
            .map(|c| {
                let cv = &centroids[c * dim..(c + 1) * dim];
                dot(cv, cv)
            })
            .collect();
        let assign: Vec<u32> = (0..nsamp)
            .into_par_iter()
            .map(|i| {
                argmin_centroid(&sample[i * dim..(i + 1) * dim], &centroids, &norms, nlist, dim)
            })
            .collect();
        let mut sums = vec![0f32; nlist * dim];
        let mut counts = vec![0u32; nlist];
        for i in 0..nsamp {
            let c = assign[i] as usize;
            counts[c] += 1;
            let sv = &sample[i * dim..(i + 1) * dim];
            let cs = &mut sums[c * dim..(c + 1) * dim];
            for d in 0..dim {
                cs[d] += sv[d];
            }
        }
        let mut reseed = 7usize;
        for c in 0..nlist {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                for d in 0..dim {
                    centroids[c * dim + d] = sums[c * dim + d] * inv;
                }
            } else {
                let s = (reseed * 2654435761) % nsamp;
                reseed = reseed.wrapping_add(1);
                centroids[c * dim..(c + 1) * dim]
                    .copy_from_slice(&sample[s * dim..(s + 1) * dim]);
            }
        }
    }
    centroids
}
