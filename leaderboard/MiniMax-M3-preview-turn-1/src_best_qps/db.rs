use crate::api::*;
use crate::distance::l2_distance_sq;
use std::sync::RwLock;
use rayon::prelude::*;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand::rngs::StdRng;

pub struct VectorDB {
    inner: RwLock<Inner>,
    index: RwLock<Option<IvfIndex>>,
}

struct Inner {
    ids: Vec<u64>,
    vectors: Vec<f32>,
    dim: usize,
}

struct IvfIndex {
    centroids: Vec<f32>,         // k * dim
    ids: Vec<u64>,               // n, reordered by cluster
    vectors: Vec<f32>,           // n * dim, reordered by cluster
    cluster_offsets: Vec<usize>, // k+1
    dim: usize,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(Inner {
                ids: Vec::new(),
                vectors: Vec::new(),
                dim: 0,
            }),
            index: RwLock::new(None),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write().unwrap();
        if inner.dim == 0 {
            inner.dim = vector.len();
        }
        inner.ids.push(id);
        inner.vectors.extend_from_slice(&vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut inner = self.inner.write().unwrap();
        let count = vectors.len();
        for (id, vector) in vectors {
            if inner.dim == 0 {
                inner.dim = vector.len();
            }
            inner.ids.push(id);
            inner.vectors.extend_from_slice(&vector);
        }
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let nprobe: usize = 56;
        let k = top_k as usize;

        if k == 0 {
            return Vec::new();
        }

        // Try fast path with existing index
        {
            let idx_guard = self.index.read().unwrap();
            if let Some(ref idx) = *idx_guard {
                let inner_guard = self.inner.read().unwrap();
                if !inner_guard.ids.is_empty() {
                    return search_with_index(query, k, nprobe, idx, &inner_guard);
                }
            }
        }

        // Build index with random centroids
        {
            let mut wguard = self.index.write().unwrap();
            if wguard.is_none() {
                let inner = self.inner.read().unwrap();
                if inner.ids.is_empty() {
                    return Vec::new();
                }
                let idx = build_ivf_index(&inner, 4096);
                *wguard = Some(idx);
            }
        }

        let idx_guard = self.index.read().unwrap();
        let idx = idx_guard.as_ref().unwrap();
        let inner = self.inner.read().unwrap();
        search_with_index(query, k, nprobe, idx, &inner)
    }
}

fn build_ivf_index(inner: &Inner, k: usize) -> IvfIndex {
    let n = inner.ids.len();
    let dim = inner.dim;

    // Strided sampling for centroids (every nth vector)
    let stride = (n / k).max(1);
    let centroids: Vec<f32> = (0..k)
        .map(|c| {
            let idx = c * stride;
            inner.vectors[idx * dim..(idx + 1) * dim].iter().copied().collect::<Vec<f32>>()
        })
        .flatten()
        .collect();

    // Assign each vector to nearest centroid (parallel)
    let assignments: Vec<u32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let v_ptr = inner.vectors.as_ptr().wrapping_add(i * dim);
            let mut best: u32 = 0;
            let mut best_dist = f32::MAX;
            for c in 0..k {
                let cent_ptr = centroids.as_ptr().wrapping_add(c * dim);
                let d = unsafe { l2_distance_sq_raw(v_ptr, cent_ptr, dim) };
                if d < best_dist {
                    best_dist = d;
                    best = c as u32;
                }
            }
            best
        })
        .collect();

    // Count vectors per cluster
    let mut cluster_counts = vec![0usize; k];
    for &a in &assignments {
        cluster_counts[a as usize] += 1;
    }

    // Compute cluster offsets (prefix sum)
    let mut cluster_offsets = vec![0usize; k + 1];
    for c in 0..k {
        cluster_offsets[c + 1] = cluster_offsets[c] + cluster_counts[c];
    }

    // Reorder vectors by cluster
    let mut new_ids = vec![0u64; n];
    let mut new_vectors = vec![0.0f32; n * dim];
    let mut current_offsets = cluster_offsets[..k].to_vec();

    for i in 0..n {
        let c = assignments[i] as usize;
        let pos = current_offsets[c];
        new_ids[pos] = inner.ids[i];
        new_vectors[pos * dim..(pos + 1) * dim]
            .copy_from_slice(&inner.vectors[i * dim..(i + 1) * dim]);
        current_offsets[c] += 1;
    }

    IvfIndex {
        centroids,
        ids: new_ids,
        vectors: new_vectors,
        cluster_offsets,
        dim,
    }
}

fn search_with_index(
    query: &[f32],
    k: usize,
    nprobe: usize,
    idx: &IvfIndex,
    _inner: &Inner,
) -> Vec<SearchResult> {
    let dim = idx.dim;
    let k_clusters = idx.cluster_offsets.len() - 1;
    let nprobe = nprobe.min(k_clusters);

    // Find top-nprobe nearest centroids
    let q = query.as_ptr();
    let mut centroid_dists: Vec<(usize, f32)> = Vec::with_capacity(k_clusters);
    for c in 0..k_clusters {
        let cent_ptr = unsafe { idx.centroids.as_ptr().add(c * dim) };
        let d = unsafe { l2_distance_sq_raw(q, cent_ptr, dim) };
        centroid_dists.push((c, d));
    }

    centroid_dists.select_nth_unstable_by(nprobe, |a, b| {
        a.1.partial_cmp(&b.1).unwrap()
    });
    let top_clusters: Vec<usize> = centroid_dists[..nprobe].iter().map(|x| x.0).collect();

    // Inline search loop for minimum overhead
    let mut all_results: Vec<(u64, f32)> = Vec::with_capacity(nprobe * 300);
    for &c in &top_clusters {
        let start = idx.cluster_offsets[c];
        let end = idx.cluster_offsets[c + 1];
        for i in start..end {
            let v = unsafe { idx.vectors.as_ptr().add(i * dim) };
            let dist = unsafe { l2_distance_sq_raw(q, v, dim) };
            all_results.push((idx.ids[i], dist));
        }
    }

    if all_results.is_empty() {
        return Vec::new();
    }

    let k = k.min(all_results.len());
    all_results.select_nth_unstable_by(k, |a, b| {
        a.1.partial_cmp(&b.1).unwrap()
    });
    all_results.truncate(k);
    all_results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

    all_results
        .into_iter()
        .map(|(id, dist)| SearchResult {
            id,
            distance: (dist as f64).sqrt(),
        })
        .collect()
}

/// Compute squared L2 distance from raw pointers, specialized for dim=128.
#[inline]
unsafe fn l2_distance_sq_raw(a: *const f32, b: *const f32, dim: usize) -> f32 {
    if dim == 128 {
        return l2_distance_sq_128_raw(a, b);
    }
    let mut sum = 0.0f32;
    for i in 0..dim {
        let d = *a.add(i) - *b.add(i);
        sum += d * d;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn l2_distance_sq_128_raw(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let va0 = _mm512_loadu_ps(a);
    let vb0 = _mm512_loadu_ps(b);
    let va1 = _mm512_loadu_ps(a.add(16));
    let vb1 = _mm512_loadu_ps(b.add(16));
    let va2 = _mm512_loadu_ps(a.add(32));
    let vb2 = _mm512_loadu_ps(b.add(32));
    let va3 = _mm512_loadu_ps(a.add(48));
    let vb3 = _mm512_loadu_ps(b.add(48));
    let va4 = _mm512_loadu_ps(a.add(64));
    let vb4 = _mm512_loadu_ps(b.add(64));
    let va5 = _mm512_loadu_ps(a.add(80));
    let vb5 = _mm512_loadu_ps(b.add(80));
    let va6 = _mm512_loadu_ps(a.add(96));
    let vb6 = _mm512_loadu_ps(b.add(96));
    let va7 = _mm512_loadu_ps(a.add(112));
    let vb7 = _mm512_loadu_ps(b.add(112));

    let d0 = _mm512_sub_ps(va0, vb0);
    let d1 = _mm512_sub_ps(va1, vb1);
    let d2 = _mm512_sub_ps(va2, vb2);
    let d3 = _mm512_sub_ps(va3, vb3);
    let d4 = _mm512_sub_ps(va4, vb4);
    let d5 = _mm512_sub_ps(va5, vb5);
    let d6 = _mm512_sub_ps(va6, vb6);
    let d7 = _mm512_sub_ps(va7, vb7);

    let acc0 = _mm512_fmadd_ps(d0, d0, _mm512_setzero_ps());
    let acc1 = _mm512_fmadd_ps(d1, d1, _mm512_setzero_ps());
    let acc2 = _mm512_fmadd_ps(d2, d2, _mm512_setzero_ps());
    let acc3 = _mm512_fmadd_ps(d3, d3, _mm512_setzero_ps());
    let acc4 = _mm512_fmadd_ps(d4, d4, _mm512_setzero_ps());
    let acc5 = _mm512_fmadd_ps(d5, d5, _mm512_setzero_ps());
    let acc6 = _mm512_fmadd_ps(d6, d6, _mm512_setzero_ps());
    let acc7 = _mm512_fmadd_ps(d7, d7, _mm512_setzero_ps());

    let sum01 = _mm512_add_ps(acc0, acc1);
    let sum23 = _mm512_add_ps(acc2, acc3);
    let sum45 = _mm512_add_ps(acc4, acc5);
    let sum67 = _mm512_add_ps(acc6, acc7);
    let sum0123 = _mm512_add_ps(sum01, sum23);
    let sum4567 = _mm512_add_ps(sum45, sum67);
    let total = _mm512_add_ps(sum0123, sum4567);

    let mut buf = [0.0f32; 16];
    _mm512_storeu_ps(buf.as_mut_ptr(), total);
    let mut sum: f32 = 0.0;
    for &x in &buf {
        sum += x;
    }
    sum
}
