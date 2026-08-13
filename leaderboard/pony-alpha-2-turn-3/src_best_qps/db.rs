use crate::api::*;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::RwLock;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

const DIM: usize = 128;
const SIMD_CHUNKS: usize = 8; // 128 / 16
const N_CLUSTERS: usize = 256;
const NPROBE: usize = 16;
const KMEANS_ITERS: usize = 10;

#[inline(always)]
fn has_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        return is_x86_feature_detected!("avx512f");
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

pub struct VectorDB {
    inner: RwLock<Inner>,
    index_built: AtomicBool,
}

struct Inner {
    vectors: Vec<f32>,
    ids: Vec<u64>,
    n: usize,
    indexed: bool,
    sorted_vectors: Vec<f32>,
    sorted_ids: Vec<u64>,
    centroids: Vec<f32>,
    centroid_half_norms: Vec<f32>,
    cluster_starts: Vec<usize>,
}

impl VectorDB {
    pub fn new() -> Self {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build_global();

        VectorDB {
            inner: RwLock::new(Inner {
                vectors: Vec::new(),
                ids: Vec::new(),
                n: 0,
                indexed: false,
                sorted_vectors: Vec::new(),
                sorted_ids: Vec::new(),
                centroids: Vec::new(),
                centroid_half_norms: Vec::new(),
                cluster_starts: Vec::new(),
            }),
            index_built: AtomicBool::new(false),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write().unwrap();
        inner.vectors.extend_from_slice(&vector);
        inner.ids.push(id);
        inner.n += 1;
        self.index_built.store(false, Ordering::Release);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut inner = self.inner.write().unwrap();
        let count = vectors.len();
        for (id, vector) in vectors {
            inner.vectors.extend_from_slice(&vector);
            inner.ids.push(id);
        }
        inner.n += count;
        if count > 0 {
            self.index_built.store(false, Ordering::Release);
        }
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        if top_k == 0 {
            return vec![];
        }
        if !self.index_built.load(Ordering::Acquire) {
            self.build_index();
        }
        let inner = self.inner.read().unwrap();
        if inner.n == 0 {
            return vec![];
        }
        let k = top_k as usize;
        if !inner.indexed {
            return brute_force_search(&inner, vector, k);
        }

        #[cfg(target_arch = "x86_64")]
        if has_avx512() {
            return unsafe { ivf_search_avx512(&inner, vector, k) };
        }

        ivf_search_scalar(&inner, vector, k)
    }

    fn build_index(&self) {
        if self.index_built.load(Ordering::Acquire) {
            return;
        }
        {
            let inner = self.inner.read().unwrap();
            if self.index_built.load(Ordering::Acquire) || inner.indexed {
                return;
            }
        }

        let mut inner = self.inner.write().unwrap();
        if self.index_built.load(Ordering::Acquire) || inner.indexed {
            return;
        }

        let n = inner.n;
        if n == 0 || n < N_CLUSTERS * 2 {
            self.index_built.store(true, Ordering::Release);
            return;
        }

        let vectors = std::mem::take(&mut inner.vectors);
        let ids = std::mem::take(&mut inner.ids);
        let use_avx = has_avx512();

        // Initialize centroids via stratified sampling
        let mut centroids = vec![0.0f32; N_CLUSTERS * DIM];
        for c in 0..N_CLUSTERS {
            let idx = (c * n / N_CLUSTERS) * DIM;
            centroids[c * DIM..(c + 1) * DIM].copy_from_slice(&vectors[idx..idx + DIM]);
        }

        let mut assignments = vec![0usize; n];

        for _iter in 0..KMEANS_ITERS {
            let centroid_hn: Vec<f32> = (0..N_CLUSTERS)
                .map(|c| {
                    let norm = if use_avx {
                        unsafe { dot_avx512(centroids.as_ptr().add(c * DIM), centroids.as_ptr().add(c * DIM)) }
                    } else {
                        dot_scalar(&centroids[c * DIM..(c + 1) * DIM], &centroids[c * DIM..(c + 1) * DIM])
                    };
                    norm * 0.5
                })
                .collect();

            // Parallel assignment
            let vecs = &vectors[..];
            let cents = &centroids[..];
            let hn = &centroid_hn[..];

            assignments.par_iter_mut().enumerate().for_each(|(i, assignment)| {
                let vp = unsafe { vecs.as_ptr().add(i * DIM) };
                let mut best = 0usize;
                let mut best_score = f32::MIN;

                if use_avx {
                    for c in 0..N_CLUSTERS {
                        let score = unsafe {
                            dot_avx512(vp, cents.as_ptr().add(c * DIM)) - hn[c]
                        };
                        if score > best_score {
                            best_score = score;
                            best = c;
                        }
                    }
                } else {
                    let vs = unsafe { std::slice::from_raw_parts(vp, DIM) };
                    for c in 0..N_CLUSTERS {
                        let cs = unsafe { std::slice::from_raw_parts(cents.as_ptr().add(c * DIM), DIM) };
                        let score = dot_scalar(vs, cs) - hn[c];
                        if score > best_score {
                            best_score = score;
                            best = c;
                        }
                    }
                }
                *assignment = best;
            });

            // Parallel centroid update using fold/reduce
            let vecs_slice = &vectors[..];
            let assign_slice = &assignments[..];
            let nc = N_CLUSTERS;

            let (total_sums, total_counts) = (0..n).into_par_iter().fold(
                || {
                    let mut sums = vec![[0.0f32; DIM]; nc];
                    let counts = vec![0usize; nc];
                    (sums, counts)
                },
                |(mut sums, mut counts), i| {
                    let c = assign_slice[i];
                    counts[c] += 1;
                    let base = i * DIM;
                    for d in 0..DIM {
                        sums[c][d] += vecs_slice[base + d];
                    }
                    (sums, counts)
                },
            ).reduce(
                || {
                    let sums = vec![[0.0f32; DIM]; nc];
                    let counts = vec![0usize; nc];
                    (sums, counts)
                },
                |(mut a_sums, mut a_counts), (b_sums, b_counts)| {
                    for c in 0..nc {
                        a_counts[c] += b_counts[c];
                        for d in 0..DIM {
                            a_sums[c][d] += b_sums[c][d];
                        }
                    }
                    (a_sums, a_counts)
                },
            );

            for c in 0..N_CLUSTERS {
                if total_counts[c] > 0 {
                    let inv = 1.0 / total_counts[c] as f32;
                    for d in 0..DIM {
                        centroids[c * DIM + d] = total_sums[c][d] * inv;
                    }
                }
            }
        }

        let centroid_half_norms: Vec<f32> = (0..N_CLUSTERS)
            .map(|c| {
                let norm = if use_avx {
                    unsafe { dot_avx512(centroids.as_ptr().add(c * DIM), centroids.as_ptr().add(c * DIM)) }
                } else {
                    dot_scalar(&centroids[c * DIM..(c + 1) * DIM], &centroids[c * DIM..(c + 1) * DIM])
                };
                norm * 0.5
            })
            .collect();

        let mut cluster_counts = vec![0usize; N_CLUSTERS];
        for &c in &assignments {
            cluster_counts[c] += 1;
        }

        let mut cluster_starts = vec![0usize; N_CLUSTERS + 1];
        for c in 0..N_CLUSTERS {
            cluster_starts[c + 1] = cluster_starts[c] + cluster_counts[c];
        }

        let mut sorted_vectors = vec![0.0f32; n * DIM];
        let mut sorted_ids = vec![0u64; n];
        let mut offsets = cluster_starts.clone();

        for i in 0..n {
            let c = assignments[i];
            let dest = offsets[c];
            let src = i * DIM;
            let dst = dest * DIM;
            sorted_vectors[dst..dst + DIM].copy_from_slice(&vectors[src..src + DIM]);
            sorted_ids[dest] = ids[i];
            offsets[c] += 1;
        }

        inner.centroids = centroids;
        inner.centroid_half_norms = centroid_half_norms;
        inner.sorted_vectors = sorted_vectors;
        inner.sorted_ids = sorted_ids;
        inner.cluster_starts = cluster_starts;
        inner.indexed = true;
        self.index_built.store(true, Ordering::Release);
    }
}

// ---------------------------------------------------------------------------
// Brute-force search (fallback)
// ---------------------------------------------------------------------------
fn brute_force_search(inner: &Inner, query: &[f32], k: usize) -> Vec<SearchResult> {
    let actual_k = k.min(inner.n);
    let mut topk = [(0u64, f32::MAX); 64];
    let use_avx = has_avx512();
    let ak = actual_k;

    for i in 0..inner.n {
        let dist = if use_avx {
            unsafe { l2_dist_avx512(query.as_ptr(), inner.vectors.as_ptr().add(i * DIM)) }
        } else {
            l2_dist_scalar(&inner.vectors[i * DIM..(i + 1) * DIM], query)
        };
        update_topk(&mut topk, ak, inner.ids[i], dist);
    }
    finalize_topk(&topk, ak)
}

// ---------------------------------------------------------------------------
// AVX-512 IVF search — all SIMD inlined, zero function call overhead
// ---------------------------------------------------------------------------
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn ivf_search_avx512(inner: &Inner, query: &[f32], k: usize) -> Vec<SearchResult> {
    let n_clusters = inner.cluster_starts.len() - 1;
    let nprobe = NPROBE.min(n_clusters);
    let query_ptr = query.as_ptr();
    let cents_ptr = inner.centroids.as_ptr();
    let chn = inner.centroid_half_norms.as_ptr();

    // --- Phase 1: Find nearest centroids ---
    let mut c_scores = [(f32::MIN, 0usize); 512];
    for c in 0..n_clusters {
        let mut s = _mm512_setzero_ps();
        let cp = cents_ptr.add(c * DIM);
        for d in 0..SIMD_CHUNKS {
            s = _mm512_fmadd_ps(
                _mm512_loadu_ps(query_ptr.add(d * 16)),
                _mm512_loadu_ps(cp.add(d * 16)),
                s,
            );
        }
        let dot_val = _mm512_reduce_add_ps(s);
        c_scores[c] = (dot_val - *chn.add(c), c);
    }

    // Partial sort: find top nprobe centroids
    partial_sort_desc(&mut c_scores, nprobe, n_clusters);

    // --- Phase 2: Scan vectors in selected clusters ---
    let mut topk = [(0u64, f32::MAX); 64];
    let sv = inner.sorted_vectors.as_ptr();
    let si = inner.sorted_ids.as_ptr();
    let cs = inner.cluster_starts.as_ptr();

    for i in 0..nprobe {
        let cluster = c_scores[i].1;
        let start = *cs.add(cluster);
        let end = *cs.add(cluster + 1);

        let mut j = start;
        while j < end {
            let bp = sv.add(j * DIM);

            // Unrolled L2 distance: process all 8 chunks
            let d0 = _mm512_sub_ps(_mm512_loadu_ps(query_ptr), _mm512_loadu_ps(bp));
            let d1 = _mm512_sub_ps(_mm512_loadu_ps(query_ptr.add(16)), _mm512_loadu_ps(bp.add(16)));
            let d2 = _mm512_sub_ps(_mm512_loadu_ps(query_ptr.add(32)), _mm512_loadu_ps(bp.add(32)));
            let d3 = _mm512_sub_ps(_mm512_loadu_ps(query_ptr.add(48)), _mm512_loadu_ps(bp.add(48)));
            let s0 = _mm512_fmadd_ps(d0, d0, _mm512_setzero_ps());
            let s1 = _mm512_fmadd_ps(d1, d1, s0);
            let s2 = _mm512_fmadd_ps(d2, d2, s1);
            let s3 = _mm512_fmadd_ps(d3, d3, s2);
            let d4 = _mm512_sub_ps(_mm512_loadu_ps(query_ptr.add(64)), _mm512_loadu_ps(bp.add(64)));
            let d5 = _mm512_sub_ps(_mm512_loadu_ps(query_ptr.add(80)), _mm512_loadu_ps(bp.add(80)));
            let d6 = _mm512_sub_ps(_mm512_loadu_ps(query_ptr.add(96)), _mm512_loadu_ps(bp.add(96)));
            let d7 = _mm512_sub_ps(_mm512_loadu_ps(query_ptr.add(112)), _mm512_loadu_ps(bp.add(112)));
            let s4 = _mm512_fmadd_ps(d4, d4, s3);
            let s5 = _mm512_fmadd_ps(d5, d5, s4);
            let s6 = _mm512_fmadd_ps(d6, d6, s5);
            let s7 = _mm512_fmadd_ps(d7, d7, s6);
            let dist = _mm512_reduce_add_ps(s7);

            // Inline top-k
            if dist < topk[0].1 {
                topk[0] = (*si.add(j), dist);
                let mut t = 0;
                while t + 1 < k && topk[t + 1].1 > topk[t].1 {
                    let tmp = topk[t];
                    topk[t] = topk[t + 1];
                    topk[t + 1] = tmp;
                    t += 1;
                }
            }
            j += 1;
        }
    }

    finalize_topk(&topk, k)
}

// ---------------------------------------------------------------------------
// Scalar IVF search
// ---------------------------------------------------------------------------
fn ivf_search_scalar(inner: &Inner, query: &[f32], k: usize) -> Vec<SearchResult> {
    let n_clusters = inner.cluster_starts.len() - 1;
    let nprobe = NPROBE.min(n_clusters);

    let mut scores: Vec<(f32, usize)> = Vec::with_capacity(n_clusters);
    for c in 0..n_clusters {
        let dot_val = dot_scalar(query, &inner.centroids[c * DIM..(c + 1) * DIM]);
        scores.push((dot_val - inner.centroid_half_norms[c], c));
    }
    scores.select_nth_unstable_by(nprobe, |a, b| b.0.partial_cmp(&a.0).unwrap());

    let mut topk = [(0u64, f32::MAX); 64];

    for i in 0..nprobe {
        let cluster = scores[i].1;
        let start = inner.cluster_starts[cluster];
        let end = inner.cluster_starts[cluster + 1];
        for j in start..end {
            let dist = l2_dist_scalar(&inner.sorted_vectors[j * DIM..(j + 1) * DIM], query);
            update_topk(&mut topk, k, inner.sorted_ids[j], dist);
        }
    }
    finalize_topk(&topk, k)
}

// ---------------------------------------------------------------------------
// Top-k helpers
// ---------------------------------------------------------------------------
#[inline(always)]
fn update_topk(topk: &mut [(u64, f32); 64], k: usize, id: u64, dist: f32) {
    if dist >= topk[0].1 {
        return;
    }
    topk[0] = (id, dist);
    let mut t = 0;
    while t + 1 < k && topk[t + 1].1 > topk[t].1 {
        let tmp = topk[t];
        topk[t] = topk[t + 1];
        topk[t + 1] = tmp;
        t += 1;
    }
}

fn finalize_topk(topk: &[(u64, f32); 64], k: usize) -> Vec<SearchResult> {
    // topk is sorted descending: [worst, ..., best]
    // Output ascending: [best, ..., worst]
    let mut results = Vec::with_capacity(k);
    for i in (0..k).rev() {
        if topk[i].1 < f32::MAX {
            results.push(SearchResult {
                id: topk[i].0,
                distance: topk[i].1 as f64,
            });
        }
    }
    results
}

// ---------------------------------------------------------------------------
// Partial sort (selection sort, fast for small n)
// ---------------------------------------------------------------------------
#[inline]
fn partial_sort_desc(arr: &mut [(f32, usize); 512], n: usize, total: usize) {
    for i in 0..n {
        let mut best = i;
        for j in (i + 1)..total {
            if arr[j].0 > arr[best].0 {
                best = j;
            }
        }
        arr.swap(i, best);
    }
}

// ---------------------------------------------------------------------------
// AVX-512 helpers (used by K-means)
// ---------------------------------------------------------------------------
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_dist_avx512(a: *const f32, b: *const f32) -> f32 {
    let mut s = _mm512_setzero_ps();
    for i in 0..SIMD_CHUNKS {
        let diff = _mm512_sub_ps(_mm512_loadu_ps(a.add(i * 16)), _mm512_loadu_ps(b.add(i * 16)));
        s = _mm512_fmadd_ps(diff, diff, s);
    }
    _mm512_reduce_add_ps(s)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_avx512(a: *const f32, b: *const f32) -> f32 {
    let mut s = _mm512_setzero_ps();
    for i in 0..SIMD_CHUNKS {
        s = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(i * 16)), _mm512_loadu_ps(b.add(i * 16)), s);
    }
    _mm512_reduce_add_ps(s)
}

#[inline(always)]
fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    let len = a.len().min(b.len());
    for i in 0..len {
        s += a[i] * b[i];
    }
    s
}

#[inline(always)]
fn l2_dist_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    let len = a.len().min(b.len());
    for i in 0..len {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}
