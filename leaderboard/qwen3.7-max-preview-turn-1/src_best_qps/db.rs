use crate::api::SearchResult;
use crate::distance::l2_sq_dist_ptr;
use rayon::prelude::*;
use std::arch::x86_64::*;
use std::cmp::Ordering;
use std::sync::{OnceLock, RwLock};

const DIM: usize = 128;
const NCENTROIDS: usize = 2048;
const NPROBE: usize = 40;
const NSUB: usize = 16;
const SUB_DIM: usize = 8;
const NCODE: usize = 256;
const PQ_SAMPLE: usize = 50000;
const PQ_ITERS: usize = 12;
const IVF_SAMPLE: usize = 40000;
const IVF_ITERS: usize = 10;
const RERANK_MULT: usize = 24;

struct XorShift64 { state: u64 }
impl XorShift64 {
    fn new(seed: u64) -> Self { Self { state: if seed == 0 { 1 } else { seed } } }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.state = x; x
    }
    fn next_usize(&mut self, bound: usize) -> usize { (self.next_u64() % bound as u64) as usize }
}

struct FlatStore { ids: Vec<u64>, vectors: Vec<f32>, count: usize }
impl FlatStore {
    fn new() -> Self { Self { ids: Vec::new(), vectors: Vec::new(), count: 0 } }
    fn push(&mut self, id: u64, v: Vec<f32>) {
        self.ids.push(id); self.vectors.extend_from_slice(&v); self.count += 1;
    }
    fn extend(&mut self, items: Vec<(u64, Vec<f32>)>) {
        let n = items.len();
        self.ids.reserve(n); self.vectors.reserve(n * DIM);
        for (id, v) in items { self.ids.push(id); self.vectors.extend_from_slice(&v); }
        self.count += n;
    }
}

struct IVFPQIndex {
    centroids: Vec<f32>,
    codebooks: Vec<f32>,
    all_codes: Vec<u8>,
    all_ids: Vec<u64>,
    all_full: Vec<f32>,
    list_starts: Vec<usize>,
    list_lengths: Vec<usize>,
    nprobe: usize,
}

pub struct VectorDB {
    store: RwLock<FlatStore>,
    index: OnceLock<IVFPQIndex>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB { store: RwLock::new(FlatStore::new()), index: OnceLock::new() }
    }
    pub fn insert(&self, id: u64, vector: Vec<f32>) { self.store.write().unwrap().push(id, vector); }
    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let n = vectors.len(); self.store.write().unwrap().extend(vectors); n
    }
    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let idx = self.index.get_or_init(|| {
            let store = self.store.read().unwrap();
            build_index(&store)
        });
        search_index(idx, vector, top_k as usize)
    }
}

fn build_index(store: &FlatStore) -> IVFPQIndex {
    let n = store.count;
    let vectors = &store.vectors;
    let centroids = kmeans_128d(vectors, n, NCENTROIDS, IVF_SAMPLE, IVF_ITERS);
    let assignments: Vec<usize> = (0..n).into_par_iter()
        .map(|i| unsafe { nearest_centroid_128d(vectors.as_ptr().add(i * DIM), &centroids, NCENTROIDS) })
        .collect();
    let codebooks = learn_pq_codebooks(vectors, n);
    let mut all_codes_flat = vec![0u8; n * NSUB];
    all_codes_flat.par_chunks_mut(NSUB).enumerate().for_each(|(i, codes)| {
        encode_vector(&vectors[i * DIM..(i + 1) * DIM], &codebooks, codes);
    });
    let mut list_lengths = vec![0usize; NCENTROIDS];
    for &c in &assignments { list_lengths[c] += 1; }
    let mut list_starts = vec![0usize; NCENTROIDS];
    for j in 1..NCENTROIDS { list_starts[j] = list_starts[j - 1] + list_lengths[j - 1]; }
    let mut all_codes = vec![0u8; n * NSUB];
    let mut all_ids = vec![0u64; n];
    let mut all_full = vec![0.0f32; n * DIM];
    let mut offsets = vec![0usize; NCENTROIDS];
    for i in 0..n {
        let c = assignments[i];
        let pos = list_starts[c] + offsets[c];
        all_ids[pos] = store.ids[i];
        all_codes[pos * NSUB..(pos + 1) * NSUB].copy_from_slice(&all_codes_flat[i * NSUB..(i + 1) * NSUB]);
        all_full[pos * DIM..(pos + 1) * DIM].copy_from_slice(&vectors[i * DIM..(i + 1) * DIM]);
        offsets[c] += 1;
    }
    IVFPQIndex { centroids, codebooks, all_codes, all_ids, all_full, list_starts, list_lengths, nprobe: NPROBE }
}

fn kmeans_128d(vectors: &[f32], n: usize, k: usize, sample_size: usize, iters: usize) -> Vec<f32> {
    let sample_size = sample_size.min(n);
    let mut rng = XorShift64::new(12345);
    let sample_idx = random_sample(n, sample_size, &mut rng);
    let mut sv = Vec::with_capacity(sample_size * DIM);
    for &idx in &sample_idx { sv.extend_from_slice(&vectors[idx * DIM..(idx + 1) * DIM]); }
    let mut centroids = init_centroids(&sv, sample_size, k, DIM, &mut rng);
    let mut assignments = vec![0usize; sample_size];
    for _ in 0..iters {
        assignments.par_iter_mut().enumerate().for_each(|(i, a)| unsafe {
            *a = nearest_centroid_128d(sv.as_ptr().add(i * DIM), &centroids, k);
        });
        update_centroids(&mut centroids, &sv, &assignments, sample_size, k, DIM, &mut rng);
    }
    centroids
}

#[target_feature(enable = "avx512f,fma")]
unsafe fn nearest_centroid_128d(v: *const f32, centroids: &[f32], k: usize) -> usize {
    let mut min_dist = f32::MAX; let mut min_idx = 0; let cptr = centroids.as_ptr();
    for j in 0..k { let d = l2_sq_dist_ptr(v, cptr.add(j * DIM)); if d < min_dist { min_dist = d; min_idx = j; } }
    min_idx
}

fn learn_pq_codebooks(vectors: &[f32], n: usize) -> Vec<f32> {
    let sample_size = PQ_SAMPLE.min(n);
    let mut rng = XorShift64::new(54321);
    let sample_idx = random_sample(n, sample_size, &mut rng);
    let mut codebooks = Vec::with_capacity(NSUB * NCODE * SUB_DIM);
    for s in 0..NSUB {
        let mut sub_vecs = Vec::with_capacity(sample_size * SUB_DIM);
        for &idx in &sample_idx { let base = idx * DIM + s * SUB_DIM; sub_vecs.extend_from_slice(&vectors[base..base + SUB_DIM]); }
        let cb = kmeans_small_dim(&sub_vecs, sample_size, NCODE, SUB_DIM, PQ_ITERS, &mut rng);
        codebooks.extend_from_slice(&cb);
    }
    codebooks
}

fn kmeans_small_dim(data: &[f32], n: usize, k: usize, dim: usize, iters: usize, rng: &mut XorShift64) -> Vec<f32> {
    let mut centroids = init_centroids(data, n, k, dim, rng);
    let mut assignments = vec![0usize; n];
    for _ in 0..iters {
        for i in 0..n {
            let v = &data[i * dim..(i + 1) * dim];
            let mut min_dist = f32::MAX; let mut min_idx = 0;
            for j in 0..k {
                let c = &centroids[j * dim..(j + 1) * dim];
                let mut d = 0.0f32;
                for dd in 0..dim { let diff = v[dd] - c[dd]; d += diff * diff; }
                if d < min_dist { min_dist = d; min_idx = j; }
            }
            assignments[i] = min_idx;
        }
        let mut new_cent = vec![0.0f32; k * dim]; let mut counts = vec![0usize; k];
        for i in 0..n { let c = assignments[i]; counts[c] += 1; for dd in 0..dim { new_cent[c * dim + dd] += data[i * dim + dd]; } }
        for j in 0..k {
            if counts[j] > 0 { let inv = 1.0 / counts[j] as f32; for dd in 0..dim { centroids[j * dim + dd] = new_cent[j * dim + dd] * inv; } }
            else { let r = rng.next_usize(n); centroids[j * dim..(j + 1) * dim].copy_from_slice(&data[r * dim..(r + 1) * dim]); }
        }
    }
    centroids
}

fn encode_vector(v: &[f32], codebooks: &[f32], codes: &mut [u8]) {
    for s in 0..NSUB {
        let sub_v = &v[s * SUB_DIM..(s + 1) * SUB_DIM];
        let cb_base = s * NCODE * SUB_DIM;
        let mut min_dist = f32::MAX; let mut min_code = 0u8;
        for c in 0..NCODE {
            let cb = &codebooks[cb_base + c * SUB_DIM..cb_base + (c + 1) * SUB_DIM];
            let mut d = 0.0f32;
            for dd in 0..SUB_DIM { let diff = sub_v[dd] - cb[dd]; d += diff * diff; }
            if d < min_dist { min_dist = d; min_code = c as u8; }
        }
        codes[s] = min_code;
    }
}

fn random_sample(n: usize, sample_size: usize, rng: &mut XorShift64) -> Vec<usize> {
    if sample_size >= n { return (0..n).collect(); }
    let mut idx: Vec<usize> = (0..n).collect();
    for i in 0..sample_size { let j = i + rng.next_usize(n - i); idx.swap(i, j); }
    idx.truncate(sample_size); idx
}

fn init_centroids(data: &[f32], n: usize, k: usize, dim: usize, rng: &mut XorShift64) -> Vec<f32> {
    let mut centroids = Vec::with_capacity(k * dim); let mut used = vec![false; n]; let mut count = 0;
    while count < k { let idx = rng.next_usize(n); if !used[idx] { used[idx] = true; centroids.extend_from_slice(&data[idx * dim..(idx + 1) * dim]); count += 1; } }
    centroids
}

fn update_centroids(centroids: &mut [f32], data: &[f32], assignments: &[usize], n: usize, k: usize, dim: usize, rng: &mut XorShift64) {
    let mut new_cent = vec![0.0f32; k * dim]; let mut counts = vec![0usize; k];
    for i in 0..n { let c = assignments[i]; counts[c] += 1; for dd in 0..dim { new_cent[c * dim + dd] += data[i * dim + dd]; } }
    for j in 0..k {
        if counts[j] > 0 { let inv = 1.0 / counts[j] as f32; for dd in 0..dim { centroids[j * dim + dd] = new_cent[j * dim + dd] * inv; } }
        else { let r = rng.next_usize(n); centroids[j * dim..(j + 1) * dim].copy_from_slice(&data[r * dim..(r + 1) * dim]); }
    }
}

// ================================================================
// Search
// ================================================================
fn search_index(index: &IVFPQIndex, query: &[f32], top_k: usize) -> Vec<SearchResult> {
    let nprobe = index.nprobe.min(NCENTROIDS);
    let rerank_k = top_k * RERANK_MULT;

    // 1. Find nprobe nearest IVF centroids
    let mut cdists: Vec<(f32, usize)> = (0..NCENTROIDS)
        .map(|j| unsafe { (l2_sq_dist_ptr(query.as_ptr(), index.centroids.as_ptr().add(j * DIM)), j) })
        .collect();
    if nprobe < cdists.len() {
        cdists.select_nth_unstable_by(nprobe, |a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    }
    cdists[..nprobe].sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));

    // 2. Precompute PQ distance tables
    let mut tables = [0.0f32; NSUB * NCODE];
    for s in 0..NSUB {
        let q_sub = &query[s * SUB_DIM..(s + 1) * SUB_DIM];
        let cb_base = s * NCODE * SUB_DIM;
        for c in 0..NCODE {
            let cb = &index.codebooks[cb_base + c * SUB_DIM..cb_base + (c + 1) * SUB_DIM];
            let mut d = 0.0f32;
            for dd in 0..SUB_DIM { let diff = q_sub[dd] - cb[dd]; d += diff * diff; }
            tables[s * NCODE + c] = d;
        }
    }

    // 3. PQ scan
    let total: usize = cdists[..nprobe].iter().map(|&(_, ci)| index.list_lengths[ci]).sum();
    let mut pq_candidates: Vec<(f32, usize)> = Vec::with_capacity(total);
    for &(_, ci) in cdists[..nprobe].iter() {
        let start = index.list_starts[ci];
        let len = index.list_lengths[ci];
        if len == 0 { continue; }
        let codes_ptr = unsafe { index.all_codes.as_ptr().add(start * NSUB) };
        for i in 0..len {
            let mut d0 = 0.0f32; let mut d1 = 0.0f32;
            let mut d2 = 0.0f32; let mut d3 = 0.0f32;
            unsafe {
                let cp = codes_ptr.add(i * NSUB);
                for s in (0..NSUB).step_by(4) {
                    d0 += tables[s * NCODE + *cp.add(s) as usize];
                    d1 += tables[(s + 1) * NCODE + *cp.add(s + 1) as usize];
                    d2 += tables[(s + 2) * NCODE + *cp.add(s + 2) as usize];
                    d3 += tables[(s + 3) * NCODE + *cp.add(s + 3) as usize];
                }
            }
            pq_candidates.push(((d0 + d1) + (d2 + d3), start + i));
        }
    }

    // 4. Select top rerank_k
    let rk = rerank_k.min(pq_candidates.len());
    if rk < pq_candidates.len() {
        pq_candidates.select_nth_unstable_by(rk, |a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
        pq_candidates.truncate(rk);
    }

    // 5. Re-rank with full-precision distance
    let query_ptr = query.as_ptr();
    let mut exact: Vec<(f64, u64)> = pq_candidates.iter().map(|&(_, gi)| {
        let dist = unsafe { l2_sq_dist_ptr(query_ptr, index.all_full.as_ptr().add(gi * DIM)) } as f64;
        (dist, index.all_ids[gi])
    }).collect();
    exact.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    exact.truncate(top_k);
    exact.into_iter().map(|(dist, id)| SearchResult { id, distance: dist }).collect()
}
