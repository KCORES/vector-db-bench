use crate::api::*;
use crate::distance::l2_distance;
use std::cmp::Ordering;
use std::sync::RwLock;

const DIM: usize = 128;
const NLIST: usize = 1024;
const NPROBE: usize = 22;
const KMEANS_ITERS: usize = 6;

pub struct VectorDB {
    inner: RwLock<VectorDBInner>,
}

struct VectorDBInner {
    vectors: Vec<f32>,
    ids: Vec<u64>,
    index: Option<IVFIndex>,
}

struct IVFIndex {
    nlist: usize,
    nprobe: usize,
    centroids: Vec<f32>,
    offsets: Vec<usize>,
}

#[inline(always)]
fn l2_dist_sq(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    { if is_x86_feature_detected!("avx512f") { return unsafe { l2_dist_sq_avx512(a, b) }; } }
    let mut sum = 0.0f32;
    for i in 0..a.len() { let d = a[i] - b[i]; sum += d * d; }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_dist_sq_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let (mut a0, mut a1) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let mut i = 0;
    while i + 32 <= n {
        let d0 = _mm512_sub_ps(_mm512_loadu_ps(a.as_ptr().add(i)), _mm512_loadu_ps(b.as_ptr().add(i)));
        a0 = _mm512_fmadd_ps(d0, d0, a0);
        let d1 = _mm512_sub_ps(_mm512_loadu_ps(a.as_ptr().add(i+16)), _mm512_loadu_ps(b.as_ptr().add(i+16)));
        a1 = _mm512_fmadd_ps(d1, d1, a1);
        i += 32;
    }
    let acc = _mm512_add_ps(a0, a1);
    let pd = _mm512_castps_pd(acc);
    let s256 = _mm256_add_ps(_mm512_castps512_ps256(acc), _mm256_castpd_ps(_mm512_extractf64x4_pd(pd, 1)));
    let s128 = _mm_add_ps(_mm256_castps256_ps128(s256), _mm256_extractf128_ps(s256, 1));
    let s = _mm_add_ps(s128, _mm_movehdup_ps(s128));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehl_ps(s, s)))
}

fn build_ivf_index(vectors: &[f32], ids: &[u64], nlist: usize) -> (Vec<f32>, Vec<u64>, IVFIndex) {
    let n = ids.len();
    let dim = DIM;
    let mut centroids = vec![0.0f32; nlist * dim];
    let step = (n / nlist).max(1);
    for c in 0..nlist {
        let idx = (c * step + c * 17 + 42) % n;
        centroids[c * dim..(c+1) * dim].copy_from_slice(&vectors[idx * dim..(idx+1) * dim]);
    }
    let mut assignments = vec![0u32; n];
    for _ in 0..KMEANS_ITERS {
        for i in 0..n {
            let v = &vectors[i * dim..(i+1) * dim];
            let mut best = (f32::MAX, 0usize);
            for c in 0..nlist {
                let d = l2_dist_sq(v, &centroids[c * dim..(c+1) * dim]);
                if d < best.0 { best = (d, c); }
            }
            assignments[i] = best.1 as u32;
        }
        let mut nc = vec![0.0f64; nlist * dim];
        let mut cnt = vec![0usize; nlist];
        for i in 0..n {
            let c = assignments[i] as usize; cnt[c] += 1;
            for d in 0..dim { nc[c*dim+d] += vectors[i*dim+d] as f64; }
        }
        for c in 0..nlist {
            if cnt[c] > 0 {
                let inv = 1.0 / cnt[c] as f64;
                for d in 0..dim { centroids[c*dim+d] = (nc[c*dim+d] * inv) as f32; }
            } else {
                let idx = (c * 7919) % n;
                centroids[c*dim..(c+1)*dim].copy_from_slice(&vectors[idx*dim..(idx+1)*dim]);
            }
        }
    }
    for i in 0..n {
        let v = &vectors[i * dim..(i+1) * dim];
        let mut best = (f32::MAX, 0usize);
        for c in 0..nlist {
            let d = l2_dist_sq(v, &centroids[c * dim..(c+1) * dim]);
            if d < best.0 { best = (d, c); }
        }
        assignments[i] = best.1 as u32;
    }
    let mut perm: Vec<usize> = (0..n).collect();
    perm.sort_by_key(|&i| assignments[i]);
    let mut nv = vec![0.0f32; n * dim];
    let mut ni = vec![0u64; n];
    for (j, &oi) in perm.iter().enumerate() {
        nv[j*dim..(j+1)*dim].copy_from_slice(&vectors[oi*dim..(oi+1)*dim]);
        ni[j] = ids[oi];
    }
    let mut offsets = vec![0usize; nlist + 1];
    for &oi in &perm { offsets[assignments[oi] as usize + 1] += 1; }
    for c in 0..nlist { offsets[c+1] += offsets[c]; }
    (nv, ni, IVFIndex { nlist, nprobe: NPROBE, centroids, offsets })
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB { inner: RwLock::new(VectorDBInner { vectors: Vec::new(), ids: Vec::new(), index: None }) }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write().unwrap();
        inner.ids.push(id); inner.vectors.extend_from_slice(&vector); inner.index = None;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        if count == 0 { return 0; }
        let mut inner = self.inner.write().unwrap();
        inner.ids.reserve(count); inner.vectors.reserve(count * DIM);
        for (id, v) in vectors { inner.ids.push(id); inner.vectors.extend_from_slice(&v); }
        inner.index = None; count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        {
            let inner = self.inner.read().unwrap();
            if inner.index.is_some() { return self.search_with_index(&inner, query, top_k); }
        }
        {
            let mut inner = self.inner.write().unwrap();
            if inner.index.is_none() && !inner.ids.is_empty() {
                let n = inner.ids.len();
                let (v2, i2, idx) = build_ivf_index(&inner.vectors, &inner.ids, NLIST);
                inner.vectors = v2; inner.ids = i2; inner.index = Some(idx);
                eprintln!("IVF index built for {} vectors", n);
            }
        }
        let inner = self.inner.read().unwrap();
        self.search_with_index(&inner, query, top_k)
    }

    #[inline(always)]
    fn search_with_index(&self, inner: &VectorDBInner, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let index = inner.index.as_ref().unwrap();
        let k = top_k as usize;
        let nprobe = index.nprobe.min(index.nlist);
        let centroids = &index.centroids;
        let offsets = &index.offsets;
        let vectors = &inner.vectors;
        let ids = &inner.ids;

        // Find nprobe nearest centroids
        let mut cd: Vec<(f32, usize)> = (0..index.nlist)
            .map(|c| (l2_dist_sq(query, &centroids[c * DIM..(c+1) * DIM]), c))
            .collect();
        cd.select_nth_unstable_by(nprobe - 1, |a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
        cd.truncate(nprobe);

        // Use a simple sorted array for top-k (k is small, typically 10)
        // This avoids BinaryHeap overhead
        let mut top: Vec<(f64, u64)> = Vec::with_capacity(k);
        let mut threshold = f64::INFINITY;

        for &(_, c) in &cd {
            for idx in offsets[c]..offsets[c+1] {
                let d = l2_distance(query, &vectors[idx * DIM..(idx+1) * DIM]);
                if d < threshold {
                    let id = ids[idx];
                    // Insert in sorted position
                    let pos = top.binary_search_by(|&(dd, _)| dd.partial_cmp(&d).unwrap_or(Ordering::Equal)).unwrap_or_else(|p| p);
                    top.insert(pos, (d, id));
                    if top.len() > k {
                        top.pop(); // Remove the largest (last element)
                        threshold = top.last().map_or(f64::INFINITY, |&(dd, _)| dd);
                    }
                }
            }
        }

        top.into_iter()
            .map(|(distance, id)| SearchResult { id, distance })
            .collect()
    }
}
