use crate::api::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::RwLock;

const DIM: usize = 128;
const NLIST: usize = 512;
const NPROBE: usize = 16;
const KMEANS_ITERS: usize = 12;
const RERANK_FACTOR: usize = 20;

pub struct VectorDB {
    inner: RwLock<Inner>,
}

struct Inner {
    ids: Vec<u64>,
    vectors: Vec<f32>,
    index_built: bool,
    centroids: Vec<f32>,
    dim_min: Vec<f32>,
    dim_scale: Vec<f32>,
    cluster_ids: Vec<Vec<u64>>,
    cluster_sq8: Vec<Vec<u8>>,
    cluster_orig_idx: Vec<Vec<usize>>,
}

#[derive(Clone, Copy, PartialEq)]
struct F32Ord(f32);
impl Eq for F32Ord {}
impl PartialOrd for F32Ord {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for F32Ord {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.partial_cmp(&other.0).unwrap_or(Ordering::Equal)
    }
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: RwLock::new(Inner {
                ids: Vec::new(),
                vectors: Vec::new(),
                index_built: false,
                centroids: Vec::new(),
                dim_min: Vec::new(),
                dim_scale: Vec::new(),
                cluster_ids: Vec::new(),
                cluster_sq8: Vec::new(),
                cluster_orig_idx: Vec::new(),
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write().unwrap();
        inner.ids.push(id);
        inner.vectors.extend_from_slice(&vector);
        inner.index_built = false;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut inner = self.inner.write().unwrap();
        inner.ids.reserve(count);
        inner.vectors.reserve(count * DIM);
        for (id, vector) in vectors {
            inner.ids.push(id);
            inner.vectors.extend_from_slice(&vector);
        }
        inner.index_built = false;
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        {
            let inner = self.inner.read().unwrap();
            if inner.index_built {
                return unsafe { search_ivf_sq8(&inner, vector, top_k as usize) };
            }
        }
        {
            let mut inner = self.inner.write().unwrap();
            if !inner.index_built {
                build_index(&mut inner);
            }
        }
        let inner = self.inner.read().unwrap();
        unsafe { search_ivf_sq8(&inner, vector, top_k as usize) }
    }
}

// ─── Index Build ───────────────────────────────────────────────────

fn build_index(inner: &mut Inner) {
    let n = inner.ids.len();
    if n == 0 {
        inner.index_built = true;
        return;
    }
    let nlist = NLIST.min(n);

    // K-means clustering
    let sample_size = n.min(100_000);
    let step = (n / sample_size).max(1);
    let sample_idx: Vec<usize> = (0..sample_size).map(|i| (i * step).min(n - 1)).collect();

    let mut centroids = vec![0f32; nlist * DIM];
    let cent_step = (sample_size / nlist).max(1);
    for c in 0..nlist {
        let si = sample_idx[(c * cent_step).min(sample_size - 1)];
        centroids[c * DIM..(c + 1) * DIM]
            .copy_from_slice(&inner.vectors[si * DIM..(si + 1) * DIM]);
    }

    let mut assignments = vec![0usize; sample_size];
    for _iter in 0..KMEANS_ITERS {
        for i in 0..sample_size {
            let vi = sample_idx[i];
            let v = &inner.vectors[vi * DIM..(vi + 1) * DIM];
            let mut best_dist = f32::MAX;
            let mut best_c = 0usize;
            for c in 0..nlist {
                let dist = unsafe { dist_avx512_128(v, &centroids[c * DIM..(c + 1) * DIM]) };
                if dist < best_dist {
                    best_dist = dist;
                    best_c = c;
                }
            }
            assignments[i] = best_c;
        }
        let mut sums = vec![0f32; nlist * DIM];
        let mut counts = vec![0usize; nlist];
        for i in 0..sample_size {
            let c = assignments[i];
            counts[c] += 1;
            let vi = sample_idx[i];
            for d in 0..DIM {
                sums[c * DIM + d] += inner.vectors[vi * DIM + d];
            }
        }
        for c in 0..nlist {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                for d in 0..DIM {
                    centroids[c * DIM + d] = sums[c * DIM + d] * inv;
                }
            }
        }
    }

    // Assign all vectors
    let mut all_assignments = vec![0usize; n];
    for i in 0..n {
        let v = &inner.vectors[i * DIM..(i + 1) * DIM];
        let mut best_dist = f32::MAX;
        let mut best_c = 0usize;
        for c in 0..nlist {
            let dist = unsafe { dist_avx512_128(v, &centroids[c * DIM..(c + 1) * DIM]) };
            if dist < best_dist {
                best_dist = dist;
                best_c = c;
            }
        }
        all_assignments[i] = best_c;
    }

    // SQ8 quantization parameters
    let mut dim_min = vec![f32::MAX; DIM];
    let mut dim_max = vec![f32::MIN; DIM];
    for i in 0..n {
        for d in 0..DIM {
            let v = inner.vectors[i * DIM + d];
            if v < dim_min[d] { dim_min[d] = v; }
            if v > dim_max[d] { dim_max[d] = v; }
        }
    }
    let dim_scale: Vec<f32> = (0..DIM)
        .map(|d| {
            let range = dim_max[d] - dim_min[d];
            if range < 1e-10 { 1.0 } else { range / 255.0 }
        })
        .collect();

    // Build cluster data with SQ8
    let mut cluster_counts = vec![0usize; nlist];
    for &c in &all_assignments { cluster_counts[c] += 1; }
    let mut cluster_ids: Vec<Vec<u64>> = Vec::with_capacity(nlist);
    let mut cluster_sq8: Vec<Vec<u8>> = Vec::with_capacity(nlist);
    let mut cluster_orig_idx: Vec<Vec<usize>> = Vec::with_capacity(nlist);
    for c in 0..nlist {
        cluster_ids.push(Vec::with_capacity(cluster_counts[c]));
        cluster_sq8.push(Vec::with_capacity(cluster_counts[c] * DIM));
        cluster_orig_idx.push(Vec::with_capacity(cluster_counts[c]));
    }
    for i in 0..n {
        let c = all_assignments[i];
        cluster_ids[c].push(inner.ids[i]);
        cluster_orig_idx[c].push(i);
        let base = i * DIM;
        for d in 0..DIM {
            let v = inner.vectors[base + d];
            let q = ((v - dim_min[d]) / dim_scale[d]).round().clamp(0.0, 255.0) as u8;
            cluster_sq8[c].push(q);
        }
    }

    inner.centroids = centroids;
    inner.dim_min = dim_min;
    inner.dim_scale = dim_scale;
    inner.cluster_ids = cluster_ids;
    inner.cluster_sq8 = cluster_sq8;
    inner.cluster_orig_idx = cluster_orig_idx;
    inner.index_built = true;
}

// ─── IVF + SQ8 Search ─────────────────────────────────────────────

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn search_ivf_sq8(inner: &Inner, query: &[f32], top_k: usize) -> Vec<SearchResult> {
    let nlist = inner.centroids.len() / DIM;
    if nlist == 0 { return vec![]; }
    let nprobe = NPROBE.min(nlist);
    let candidate_k = top_k * RERANK_FACTOR;

    // Find nprobe nearest centroids
    let mut centroid_dists: Vec<(f32, usize)> = Vec::with_capacity(nlist);
    for c in 0..nlist {
        let dist = dist_avx512_128(query, &inner.centroids[c * DIM..(c + 1) * DIM]);
        centroid_dists.push((dist, c));
    }
    if nprobe < nlist {
        centroid_dists.select_nth_unstable_by(nprobe, |a, b| {
            a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal)
        });
    }

    // Precompute query_shifted
    let mut query_shifted = [0f32; DIM];
    for d in 0..DIM {
        query_shifted[d] = query[d] - inner.dim_min[d];
    }

    // Scan SQ8 vectors
    let mut heap: BinaryHeap<(F32Ord, usize)> = BinaryHeap::with_capacity(candidate_k + 1);
    for i in 0..nprobe {
        let c = centroid_dists[i].1;
        let sq8 = &inner.cluster_sq8[c];
        let orig_idx = &inner.cluster_orig_idx[c];
        let n = orig_idx.len();
        if n == 0 { continue; }
        scan_sq8_cluster(sq8, orig_idx, &query_shifted, &inner.dim_scale, candidate_k, &mut heap);
    }

    // Re-rank with full-precision vectors
    let candidates: Vec<usize> = heap.into_iter().map(|(_, idx)| idx).collect();
    let mut rerank_heap: BinaryHeap<(F32Ord, u64)> = BinaryHeap::with_capacity(top_k + 1);
    for orig_idx in candidates {
        let v = &inner.vectors[orig_idx * DIM..(orig_idx + 1) * DIM];
        let dist = dist_avx512_128(query, v);
        if rerank_heap.len() < top_k {
            rerank_heap.push((F32Ord(dist), inner.ids[orig_idx]));
        } else if dist < rerank_heap.peek().unwrap().0 .0 {
            rerank_heap.pop();
            rerank_heap.push((F32Ord(dist), inner.ids[orig_idx]));
        }
    }

    let mut results: Vec<SearchResult> = rerank_heap
        .into_iter()
        .map(|(d, id)| SearchResult { id, distance: (d.0 as f64).sqrt() })
        .collect();
    results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
    results
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scan_sq8_cluster(
    sq8_data: &[u8],
    orig_indices: &[usize],
    query_shifted: &[f32],
    dim_scale: &[f32],
    candidate_k: usize,
    heap: &mut BinaryHeap<(F32Ord, usize)>,
) {
    let n = orig_indices.len();
    let qsp = query_shifted.as_ptr();
    let scp = dim_scale.as_ptr();

    let qs0 = _mm512_loadu_ps(qsp);
    let qs1 = _mm512_loadu_ps(qsp.add(16));
    let qs2 = _mm512_loadu_ps(qsp.add(32));
    let qs3 = _mm512_loadu_ps(qsp.add(48));
    let qs4 = _mm512_loadu_ps(qsp.add(64));
    let qs5 = _mm512_loadu_ps(qsp.add(80));
    let qs6 = _mm512_loadu_ps(qsp.add(96));
    let qs7 = _mm512_loadu_ps(qsp.add(112));

    let sc0 = _mm512_loadu_ps(scp);
    let sc1 = _mm512_loadu_ps(scp.add(16));
    let sc2 = _mm512_loadu_ps(scp.add(32));
    let sc3 = _mm512_loadu_ps(scp.add(48));
    let sc4 = _mm512_loadu_ps(scp.add(64));
    let sc5 = _mm512_loadu_ps(scp.add(80));
    let sc6 = _mm512_loadu_ps(scp.add(96));
    let sc7 = _mm512_loadu_ps(scp.add(112));

    let sp = sq8_data.as_ptr();

    for i in 0..n {
        let p = sp.add(i * DIM);

        let r0 = _mm_loadu_si128(p as *const __m128i);
        let db0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r0));
        let diff0 = _mm512_fmsub_ps(db0, sc0, qs0);

        let r1 = _mm_loadu_si128(p.add(16) as *const __m128i);
        let db1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r1));
        let diff1 = _mm512_fmsub_ps(db1, sc1, qs1);

        let r2 = _mm_loadu_si128(p.add(32) as *const __m128i);
        let db2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r2));
        let diff2 = _mm512_fmsub_ps(db2, sc2, qs2);

        let r3 = _mm_loadu_si128(p.add(48) as *const __m128i);
        let db3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r3));
        let diff3 = _mm512_fmsub_ps(db3, sc3, qs3);

        let r4 = _mm_loadu_si128(p.add(64) as *const __m128i);
        let db4 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r4));
        let diff4 = _mm512_fmsub_ps(db4, sc4, qs4);

        let r5 = _mm_loadu_si128(p.add(80) as *const __m128i);
        let db5 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r5));
        let diff5 = _mm512_fmsub_ps(db5, sc5, qs5);

        let r6 = _mm_loadu_si128(p.add(96) as *const __m128i);
        let db6 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r6));
        let diff6 = _mm512_fmsub_ps(db6, sc6, qs6);

        let r7 = _mm_loadu_si128(p.add(112) as *const __m128i);
        let db7 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r7));
        let diff7 = _mm512_fmsub_ps(db7, sc7, qs7);

        let mut sum = _mm512_mul_ps(diff0, diff0);
        sum = _mm512_fmadd_ps(diff1, diff1, sum);
        sum = _mm512_fmadd_ps(diff2, diff2, sum);
        sum = _mm512_fmadd_ps(diff3, diff3, sum);
        sum = _mm512_fmadd_ps(diff4, diff4, sum);
        sum = _mm512_fmadd_ps(diff5, diff5, sum);
        sum = _mm512_fmadd_ps(diff6, diff6, sum);
        sum = _mm512_fmadd_ps(diff7, diff7, sum);

        let dist = hsum_512(sum);

        if heap.len() < candidate_k {
            heap.push((F32Ord(dist), orig_indices[i]));
        } else if dist < heap.peek().unwrap().0 .0 {
            heap.pop();
            heap.push((F32Ord(dist), orig_indices[i]));
        }
    }
}

// ─── SIMD Helpers ──────────────────────────────────────────────────

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dist_avx512_128(a: &[f32], b: &[f32]) -> f32 {
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let d0 = _mm512_sub_ps(_mm512_loadu_ps(ap), _mm512_loadu_ps(bp));
    let d1 = _mm512_sub_ps(_mm512_loadu_ps(ap.add(16)), _mm512_loadu_ps(bp.add(16)));
    let d2 = _mm512_sub_ps(_mm512_loadu_ps(ap.add(32)), _mm512_loadu_ps(bp.add(32)));
    let d3 = _mm512_sub_ps(_mm512_loadu_ps(ap.add(48)), _mm512_loadu_ps(bp.add(48)));
    let d4 = _mm512_sub_ps(_mm512_loadu_ps(ap.add(64)), _mm512_loadu_ps(bp.add(64)));
    let d5 = _mm512_sub_ps(_mm512_loadu_ps(ap.add(80)), _mm512_loadu_ps(bp.add(80)));
    let d6 = _mm512_sub_ps(_mm512_loadu_ps(ap.add(96)), _mm512_loadu_ps(bp.add(96)));
    let d7 = _mm512_sub_ps(_mm512_loadu_ps(ap.add(112)), _mm512_loadu_ps(bp.add(112)));
    let mut sum = _mm512_mul_ps(d0, d0);
    sum = _mm512_fmadd_ps(d1, d1, sum);
    sum = _mm512_fmadd_ps(d2, d2, sum);
    sum = _mm512_fmadd_ps(d3, d3, sum);
    sum = _mm512_fmadd_ps(d4, d4, sum);
    sum = _mm512_fmadd_ps(d5, d5, sum);
    sum = _mm512_fmadd_ps(d6, d6, sum);
    sum = _mm512_fmadd_ps(d7, d7, sum);
    hsum_512(sum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn hsum_512(v: __m512) -> f32 {
    let hi256 = _mm512_extractf32x8_ps(v, 1);
    let lo256 = _mm512_castps512_ps256(v);
    let sum256 = _mm256_add_ps(hi256, lo256);
    let hi128 = _mm256_extractf128_ps(sum256, 1);
    let lo128 = _mm256_castps256_ps128(sum256);
    let sum128 = _mm_add_ps(hi128, lo128);
    let hi64 = _mm_movehl_ps(sum128, sum128);
    let sum64 = _mm_add_ps(sum128, hi64);
    let hi32 = _mm_movehdup_ps(sum64);
    let sum32 = _mm_add_ss(sum64, hi32);
    _mm_cvtss_f32(sum32)
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn search_ivf_sq8(_inner: &Inner, _query: &[f32], _top_k: usize) -> Vec<SearchResult> {
    vec![]
}
