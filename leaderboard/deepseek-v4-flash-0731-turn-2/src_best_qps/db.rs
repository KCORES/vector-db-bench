use crate::api::*;
use crate::distance;
use rayon::prelude::*;
use std::arch::x86_64::*;
use std::sync::{Arc, OnceLock, RwLock};

const DIM: usize = distance::DIM;
const PROJ_DIM: usize = 32;
const NUM_CLUSTERS: usize = 1024;
const NPROBE: usize = 64;
const TRAIN_ITERS: usize = 10;
const SAMPLE_SIZE: usize = 16384;

pub struct VectorDB {
    inner: RwLock<DbInner>,
    index: OnceLock<Arc<IvfIndex>>,
}

struct DbInner {
    ids: Vec<u64>,
    /// Flat vector data: `count * DIM` f32 values, vector-major.
    data: Vec<f32>,
    /// Precomputed squared L2 norms of each stored vector.
    norms: Vec<f32>,
    count: usize,
}

impl DbInner {
    #[inline]
    fn push(&mut self, id: u64, v: &[f32]) {
        if v.len() != DIM {
            return;
        }
        let mut n = 0.0f32;
        for &x in v {
            n = f32::mul_add(x, x, n);
        }
        self.data.extend_from_slice(v);
        self.norms.push(n);
        self.ids.push(id);
        self.count += 1;
    }
}

/// IVF index: vectors reordered cluster-major so each cluster is a contiguous
/// range. Clusters are trained on a random 32-dim projection for speed.
struct IvfIndex {
    /// Reordered flat data (cluster-major).
    data: Vec<f32>,
    ids: Vec<u64>,
    norms: Vec<f32>,
    /// offsets[c]..offsets[c+1] = range of cluster c in the arrays above.
    offsets: Vec<usize>,
    /// Projected centroids, K * PROJ_DIM.
    centroids: Vec<f32>,
    /// Squared norms of projected centroids.
    centroids_norm: Vec<f32>,
    /// Random projection matrix, PROJ_DIM * DIM.
    proj: Vec<f32>,
    k: usize,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: RwLock::new(DbInner {
                ids: Vec::new(),
                data: Vec::new(),
                norms: Vec::new(),
                count: 0,
            }),
            index: OnceLock::new(),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write().unwrap();
        inner.push(id, &vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut inner = self.inner.write().unwrap();
        let total: usize = vectors.iter().map(|(_, v)| v.len()).sum();
        if total > 0 {
            let data_need = total.saturating_sub(inner.data.len());
            let ids_need = vectors.len().saturating_sub(inner.ids.len());
            let norms_need = vectors.len().saturating_sub(inner.norms.len());
            inner.data.reserve(data_need);
            inner.ids.reserve(ids_need);
            inner.norms.reserve(norms_need);
        }
        let mut n = 0usize;
        for (id, v) in vectors {
            if v.len() == DIM {
                inner.push(id, &v);
                n += 1;
            }
        }
        n
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        if vector.len() != DIM {
            return Vec::new();
        }
        let inner = self.inner.read().unwrap();
        let k = (top_k as usize).max(1);
        let count = inner.count;
        if count == 0 {
            return Vec::new();
        }
        let norm_q: f32 = vector.iter().map(|x| x * x).sum();
        if count < NUM_CLUSTERS * 2 {
            // Small dataset: exact scan.
            let top = unsafe {
                distance::search_topk(
                    inner.data.as_ptr(),
                    inner.ids.as_ptr(),
                    inner.norms.as_ptr(),
                    vector.as_ptr(),
                    count,
                    k,
                )
            };
            return finish_results(top, norm_q);
        }
        let idx = self.index.get_or_init(|| Arc::new(build_index(&inner)));
        let top = search_with_index(&idx, vector, k);
        finish_results(top, norm_q)
    }
}

fn finish_results(top: Vec<(f32, u64)>, norm_q: f32) -> Vec<SearchResult> {
    // `top` holds (key = ||b||^2 - 2 q·b, id); distance = sqrt(||q||^2 + key)
    top.into_iter()
        .map(|(key, id)| {
            let d2 = (norm_q + key).max(0.0);
            SearchResult {
                id,
                distance: (d2 as f64).sqrt(),
            }
        })
        .collect()
}

fn search_with_index(idx: &IvfIndex, vector: &[f32], k: usize) -> Vec<(f32, u64)> {
    let pq = project_one(&idx.proj, vector);
    let norm_pq: f32 = pq.iter().map(|x| x * x).sum();
    // Distances from the projected query to every centroid (32-dim).
    let mut cd: Vec<(f32, u32)> = Vec::with_capacity(idx.k);
    for c in 0..idx.k {
        let mut dot = 0.0f32;
        for d in 0..PROJ_DIM {
            dot = f32::mul_add(pq[d], idx.centroids[c * PROJ_DIM + d], dot);
        }
        let d2 = norm_pq + idx.centroids_norm[c] - 2.0 * dot;
        cd.push((d2, c as u32));
    }
    cd.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let nprobe = NPROBE.min(idx.k);
    let mut top: Vec<(f32, u64)> = Vec::with_capacity(k);
    for &(_, c) in cd.iter().take(nprobe) {
        let c = c as usize;
        let start = idx.offsets[c];
        let end = idx.offsets[c + 1];
        if end > start {
            unsafe {
                distance::scan_into(
                    idx.data.as_ptr().add(start * DIM),
                    idx.ids.as_ptr().add(start),
                    idx.norms.as_ptr().add(start),
                    vector.as_ptr(),
                    end - start,
                    k,
                    &mut top,
                );
            }
        }
    }
    top
}

// ---------------------------------------------------------------------------
// Index construction
// ---------------------------------------------------------------------------

fn build_index(inner: &DbInner) -> IvfIndex {
    let n = inner.count;
    let k = NUM_CLUSTERS.min(n);
    let proj = make_proj(PROJ_DIM, DIM);

    // Project all vectors to PROJ_DIM.
    let mut proj_all = vec![0f32; n * PROJ_DIM];
    if is_x86_feature_detected!("avx512f") {
        unsafe { project_all_avx512(proj.as_ptr(), inner.data.as_ptr(), proj_all.as_mut_ptr(), n) };
    } else {
        project_all_scalar(&proj, inner.data.as_ptr(), &mut proj_all, n);
    }

    // ---- k-means on a sample (in projected space) ----
    let s = SAMPLE_SIZE.min(n);
    let sample_idx: Vec<usize> = (0..s).map(|i| i * n / s).collect();
    let mut centroids = vec![0f32; k * PROJ_DIM];
    for c in 0..k {
        let src = sample_idx[c * s / k];
        centroids[c * PROJ_DIM..(c + 1) * PROJ_DIM]
            .copy_from_slice(&proj_all[src * PROJ_DIM..(src + 1) * PROJ_DIM]);
    }
    let mut cnorm = vec![0f32; k];
    for c in 0..k {
        cnorm[c] = norm32(&centroids[c * PROJ_DIM..(c + 1) * PROJ_DIM]);
    }

    let mut assign = vec![0u32; s];
    for _ in 0..TRAIN_ITERS {
        for t in 0..s {
            let si = sample_idx[t];
            let nq = norm32(&proj_all[si * PROJ_DIM..(si + 1) * PROJ_DIM]);
            assign[t] = nearest_centroid(
                &proj_all[si * PROJ_DIM..(si + 1) * PROJ_DIM],
                nq,
                &centroids,
                &cnorm,
                k,
            );
        }
        let mut sums = vec![0f32; k * PROJ_DIM];
        let mut cnts = vec![0u32; k];
        for t in 0..s {
            let c = assign[t] as usize;
            cnts[c] += 1;
            for d in 0..PROJ_DIM {
                sums[c * PROJ_DIM + d] += proj_all[sample_idx[t] * PROJ_DIM + d];
            }
        }
        for c in 0..k {
            if cnts[c] > 0 {
                for d in 0..PROJ_DIM {
                    centroids[c * PROJ_DIM + d] = sums[c * PROJ_DIM + d] / cnts[c] as f32;
                }
                cnorm[c] = norm32(&centroids[c * PROJ_DIM..(c + 1) * PROJ_DIM]);
            }
        }
    }

    // ---- assign every vector to a cluster (parallel) ----
    let mut cluster_of = vec![0u32; n];
    cluster_of
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, c)| {
            let nq = norm32(&proj_all[i * PROJ_DIM..(i + 1) * PROJ_DIM]);
            *c = nearest_centroid(
                &proj_all[i * PROJ_DIM..(i + 1) * PROJ_DIM],
                nq,
                &centroids,
                &cnorm,
                k,
            );
        });

    // ---- reorder vectors cluster-major ----
    let mut counts = vec![0usize; k];
    for &c in &cluster_of {
        counts[c as usize] += 1;
    }
    let mut offsets = vec![0usize; k + 1];
    for c in 0..k {
        offsets[c + 1] = offsets[c] + counts[c];
    }
    let mut pos = offsets[..k].to_vec();
    let mut new_data = vec![0f32; n * DIM];
    let mut new_ids = vec![0u64; n];
    let mut new_norms = vec![0f32; n];
    for i in 0..n {
        let c = cluster_of[i] as usize;
        let p = pos[c];
        pos[c] += 1;
        new_data[p * DIM..(p + 1) * DIM].copy_from_slice(&inner.data[i * DIM..(i + 1) * DIM]);
        new_ids[p] = inner.ids[i];
        new_norms[p] = inner.norms[i];
    }

    IvfIndex {
        data: new_data,
        ids: new_ids,
        norms: new_norms,
        offsets,
        centroids,
        centroids_norm: cnorm,
        proj,
        k,
    }
}

fn make_proj(rows: usize, cols: usize) -> Vec<f32> {
    let mut seed: u64 = 0x9E3779B97F4A7C15;
    let mut out = Vec::with_capacity(rows * cols);
    for _ in 0..rows * cols {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((seed >> 40) as f64 / (1u64 << 24) as f64) * 2.0 - 1.0;
        out.push(u as f32);
    }
    out
}

#[inline]
fn norm32(v: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for &x in v {
        s = f32::mul_add(x, x, s);
    }
    s
}

fn nearest_centroid(
    pq: &[f32],
    norm_q: f32,
    centroids: &[f32],
    cnorm: &[f32],
    k: usize,
) -> u32 {
    if is_x86_feature_detected!("avx512f") {
        unsafe { nearest_centroid_avx512(pq.as_ptr(), norm_q, centroids.as_ptr(), cnorm.as_ptr(), k) }
    } else {
        let mut best = 0u32;
        let mut best_d = f32::INFINITY;
        for c in 0..k {
            let mut dot = 0.0f32;
            for d in 0..PROJ_DIM {
                dot = f32::mul_add(pq[d], centroids[c * PROJ_DIM + d], dot);
            }
            let d2 = norm_q + cnorm[c] - 2.0 * dot;
            if d2 < best_d {
                best_d = d2;
                best = c as u32;
            }
        }
        best
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn nearest_centroid_avx512(
    pq: *const f32,
    norm_q: f32,
    centroids: *const f32,
    cnorm: *const f32,
    k: usize,
) -> u32 {
    let q0 = _mm512_loadu_ps(pq);
    let q1 = _mm512_loadu_ps(pq.add(16));
    let mut best = 0u32;
    let mut best_d = f32::INFINITY;
    for c in 0..k {
        let base = centroids.add(c * PROJ_DIM);
        let c0 = _mm512_loadu_ps(base);
        let c1 = _mm512_loadu_ps(base.add(16));
        let a0 = _mm512_mul_ps(c0, q0);
        let a1 = _mm512_mul_ps(c1, q1);
        let dot = _mm512_reduce_add_ps(a0) + _mm512_reduce_add_ps(a1);
        let d2 = norm_q + *cnorm.add(c) - 2.0 * dot;
        if d2 < best_d {
            best_d = d2;
            best = c as u32;
        }
    }
    best
}

fn project_one(proj: &[f32], v: &[f32]) -> [f32; PROJ_DIM] {
    let mut out = [0f32; PROJ_DIM];
    if is_x86_feature_detected!("avx512f") {
        unsafe {
            project_one_avx512(proj.as_ptr(), v.as_ptr(), out.as_mut_ptr());
        }
    } else {
        for r in 0..PROJ_DIM {
            let mut dot = 0.0f32;
            for d in 0..DIM {
                dot = f32::mul_add(proj[r * DIM + d], v[d], dot);
            }
            out[r] = dot;
        }
    }
    out
}

#[target_feature(enable = "avx512f")]
unsafe fn project_one_avx512(proj: *const f32, v: *const f32, out: *mut f32) {
    for r in 0..PROJ_DIM {
        let row = proj.add(r * DIM);
        let mut acc = _mm512_setzero_ps();
        for g in 0..8 {
            acc = _mm512_fmadd_ps(
                _mm512_loadu_ps(row.add(g * 16)),
                _mm512_loadu_ps(v.add(g * 16)),
                acc,
            );
        }
        *out.add(r) = _mm512_reduce_add_ps(acc);
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn project_all_avx512(
    proj: *const f32,
    data: *const f32,
    out: *mut f32,
    n: usize,
) {
    for i in 0..n {
        let v = data.add(i * DIM);
        let o = out.add(i * PROJ_DIM);
        for r in 0..PROJ_DIM {
            let row = proj.add(r * DIM);
            let mut acc = _mm512_setzero_ps();
            for g in 0..8 {
                acc = _mm512_fmadd_ps(
                    _mm512_loadu_ps(row.add(g * 16)),
                    _mm512_loadu_ps(v.add(g * 16)),
                    acc,
                );
            }
            *o.add(r) = _mm512_reduce_add_ps(acc);
        }
    }
}

fn project_all_scalar(proj: &[f32], data: *const f32, out: &mut [f32], n: usize) {
    for i in 0..n {
        let v = unsafe { std::slice::from_raw_parts(data.add(i * DIM), DIM) };
        for r in 0..PROJ_DIM {
            let mut dot = 0.0f32;
            for d in 0..DIM {
                dot = f32::mul_add(proj[r * DIM + d], v[d], dot);
            }
            out[i * PROJ_DIM + r] = dot;
        }
    }
}
