use crate::api::*;
use parking_lot::RwLock;
use std::arch::x86_64::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

const DIM: usize = 128;
const EXPECTED_COUNT: usize = 1_100_000;
const NLIST: usize = 256;
const NPROBE: usize = 12;
const KMEANS_ITERS: usize = 12;
const KMEANS_SAMPLE: usize = 80_000;
const RERANK_CANDIDATES: usize = 200;

struct DBInner {
    vectors: Vec<f32>,
    norms_sq: Vec<f32>,
    ids: Vec<u64>,
    int8_vectors: Vec<u8>,
    quant_scale: f32,
    centroids: Vec<f32>,
    cent_norms_sq: Vec<f32>,
    cluster_starts: Vec<usize>,
    index_built: bool,
}

pub struct VectorDB { inner: RwLock<DBInner> }

#[derive(Clone, Copy)] struct DistId { dist: f32, id: u64 }
impl PartialEq for DistId { fn eq(&self, o: &Self) -> bool { self.dist == o.dist } }
impl Eq for DistId {}
impl PartialOrd for DistId { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) } }
impl Ord for DistId { fn cmp(&self, o: &Self) -> Ordering { self.dist.partial_cmp(&o.dist).unwrap_or(Ordering::Equal) } }

#[derive(Clone, Copy)] struct DistIdx { dist: f32, idx: usize }
impl PartialEq for DistIdx { fn eq(&self, o: &Self) -> bool { self.dist == o.dist } }
impl Eq for DistIdx {}
impl PartialOrd for DistIdx { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) } }
impl Ord for DistIdx { fn cmp(&self, o: &Self) -> Ordering { self.dist.partial_cmp(&o.dist).unwrap_or(Ordering::Equal) } }

impl VectorDB {
    pub fn new() -> Self {
        VectorDB { inner: RwLock::new(DBInner {
            vectors: Vec::with_capacity(EXPECTED_COUNT * DIM),
            norms_sq: Vec::with_capacity(EXPECTED_COUNT),
            ids: Vec::with_capacity(EXPECTED_COUNT),
            int8_vectors: Vec::new(), quant_scale: 1.0,
            centroids: Vec::new(), cent_norms_sq: Vec::new(),
            cluster_starts: Vec::new(), index_built: false,
        })}
    }
    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write();
        let nsq: f32 = vector.iter().map(|&x| x * x).sum();
        inner.vectors.extend_from_slice(&vector);
        inner.norms_sq.push(nsq); inner.ids.push(id);
        inner.index_built = false;
    }
    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut inner = self.inner.write();
        let count = vectors.len();
        for (id, vector) in vectors {
            let nsq: f32 = vector.iter().map(|&x| x * x).sum();
            inner.vectors.extend_from_slice(&vector);
            inner.norms_sq.push(nsq); inner.ids.push(id);
        }
        inner.index_built = false; count
    }
    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        { let inner = self.inner.read();
          if inner.index_built { return search_impl(&inner, query, top_k); } }
        let mut inner = self.inner.write();
        if !inner.index_built { build_index(&mut inner); }
        search_impl(&inner, query, top_k)
    }
}

fn search_impl(inner: &DBInner, query: &[f32], top_k: u32) -> Vec<SearchResult> {
    let n = inner.ids.len();
    if n == 0 || top_k == 0 { return Vec::new(); }
    let k = (top_k as usize).min(n);
    unsafe {
        if inner.index_built && query.len() == DIM && n >= NLIST { search_ivf(inner, query, k) }
        else if query.len() == DIM && is_x86_feature_detected!("avx512f") { search_brute_avx512(inner, query, k) }
        else { search_scalar(inner, query, k) }
    }
}

fn build_index(inner: &mut DBInner) {
    let n = inner.ids.len(); if n == 0 { return; }
    let nlist = NLIST.min(n);
    let (centroids, cent_norms_sq) = kmeans(&inner.vectors, n, nlist);
    let assignments = unsafe { assign_all_avx512(&inner.vectors, &centroids, &cent_norms_sq, n, nlist) };
    reorder_by_cluster(inner, &assignments, nlist);
    quantise_all(inner);
    inner.centroids = centroids; inner.cent_norms_sq = cent_norms_sq;
    inner.cluster_starts = compute_cluster_starts(&assignments, nlist);
    inner.index_built = true;
}

fn kmeans(vectors: &[f32], n: usize, nlist: usize) -> (Vec<f32>, Vec<f32>) {
    let sample = KMEANS_SAMPLE.min(n);
    let mut centroids = vec![0.0f32; nlist * DIM];
    for c in 0..nlist {
        let idx = c * sample / nlist;
        centroids[c * DIM..(c + 1) * DIM].copy_from_slice(&vectors[idx * DIM..(idx + 1) * DIM]);
    }
    let mut cent_norms_sq: Vec<f32> = centroids.chunks(DIM).map(|v| v.iter().map(|&x| x*x).sum()).collect();
    let mut sums = vec![0.0f32; nlist * DIM]; let mut counts = vec![0u32; nlist];
    for _ in 0..KMEANS_ITERS {
        let assignments = unsafe { assign_all_avx512(vectors, &centroids, &cent_norms_sq, sample, nlist) };
        sums.fill(0.0); counts.fill(0);
        for i in 0..sample {
            let c = assignments[i]; let vp = &vectors[i * DIM..(i + 1) * DIM];
            for d in 0..DIM { sums[c * DIM + d] += vp[d]; } counts[c] += 1;
        }
        for c in 0..nlist {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                for d in 0..DIM { centroids[c * DIM + d] = sums[c * DIM + d] * inv; }
                cent_norms_sq[c] = centroids[c * DIM..(c + 1) * DIM].iter().map(|&x| x*x).sum();
            }
        }
    }
    (centroids, cent_norms_sq)
}

#[target_feature(enable = "avx512f")]
unsafe fn assign_all_avx512(vectors: &[f32], centroids: &[f32], cent_norms_sq: &[f32], count: usize, nlist: usize) -> Vec<usize> {
    let mut assignments = Vec::with_capacity(count);
    let cp = centroids.as_ptr(); let cnp = cent_norms_sq.as_ptr(); let vp = vectors.as_ptr();
    for i in 0..count {
        let base = vp.add(i * DIM);
        let v0 = _mm512_loadu_ps(base); let v1 = _mm512_loadu_ps(base.add(16));
        let v2 = _mm512_loadu_ps(base.add(32)); let v3 = _mm512_loadu_ps(base.add(48));
        let v4 = _mm512_loadu_ps(base.add(64)); let v5 = _mm512_loadu_ps(base.add(80));
        let v6 = _mm512_loadu_ps(base.add(96)); let v7 = _mm512_loadu_ps(base.add(112));
        let mut best_dist = f32::INFINITY; let mut best_c = 0usize;
        for c in 0..nlist {
            let cb = cp.add(c * DIM);
            let mut a0 = _mm512_setzero_ps(); let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps(); let mut a3 = _mm512_setzero_ps();
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(cb), v0, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(cb.add(16)), v1, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(cb.add(32)), v2, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(cb.add(48)), v3, a3);
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(cb.add(64)), v4, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(cb.add(80)), v5, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(cb.add(96)), v6, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(cb.add(112)), v7, a3);
            let dot = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
            let dist = *cnp.add(c) - 2.0 * dot;
            if dist < best_dist { best_dist = dist; best_c = c; }
        }
        assignments.push(best_c);
    }
    assignments
}

fn compute_cluster_starts(assignments: &[usize], nlist: usize) -> Vec<usize> {
    let mut counts = vec![0usize; nlist]; for &c in assignments { counts[c] += 1; }
    let mut starts = Vec::with_capacity(nlist + 1); starts.push(0); let mut acc = 0;
    for c in 0..nlist { acc += counts[c]; starts.push(acc); } starts
}

fn reorder_by_cluster(inner: &mut DBInner, assignments: &[usize], nlist: usize) {
    let n = assignments.len();
    let mut counts = vec![0usize; nlist]; for &c in assignments { counts[c] += 1; }
    let mut starts = vec![0usize; nlist + 1];
    for c in 0..nlist { starts[c + 1] = starts[c] + counts[c]; }
    let mut nv = vec![0.0f32; n * DIM]; let mut nn = vec![0.0f32; n]; let mut ni = vec![0u64; n];
    let mut pos = starts[..nlist].to_vec();
    for i in 0..n {
        let c = assignments[i]; let p = pos[c];
        nv[p * DIM..(p + 1) * DIM].copy_from_slice(&inner.vectors[i * DIM..(i + 1) * DIM]);
        nn[p] = inner.norms_sq[i]; ni[p] = inner.ids[i]; pos[c] += 1;
    }
    inner.vectors = nv; inner.norms_sq = nn; inner.ids = ni;
}

fn quantise_all(inner: &mut DBInner) {
    let total = inner.vectors.len();
    let mut abs_max = 0.0f32; for &v in &inner.vectors { let a = v.abs(); if a > abs_max { abs_max = a; } }
    let scale = if abs_max > 0.0 { abs_max / 127.0 } else { 1.0 };
    inner.quant_scale = scale; let inv_scale = 1.0 / scale;
    let mut q = Vec::with_capacity(total);
    for i in 0..total { let val = (inner.vectors[i] * inv_scale).round() as i32 + 128; q.push(val.clamp(0, 255) as u8); }
    inner.int8_vectors = q;
}

fn search_ivf(inner: &DBInner, query: &[f32], k: usize) -> Vec<SearchResult> {
    let nlist = inner.cent_norms_sq.len(); let nprobe = NPROBE.min(nlist);
    let mut cent_scores: Vec<(f32, usize)> = Vec::with_capacity(nlist);
    for c in 0..nlist {
        let cp = &inner.centroids[c * DIM..(c + 1) * DIM];
        let dot: f32 = query.iter().zip(cp.iter()).map(|(&q, &c)| q * c).sum();
        cent_scores.push((inner.cent_norms_sq[c] - 2.0 * dot, c));
    }
    cent_scores.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    let probed: Vec<usize> = cent_scores.iter().take(nprobe).map(|&(_, c)| c).collect();
    let scale = inner.quant_scale; let inv_scale = 1.0 / scale;
    let mut q_int8 = [0i8; DIM]; let mut sum_q: i32 = 0;
    for d in 0..DIM {
        let clamped = ((query[d] * inv_scale).round() as i32).clamp(-128, 127) as i8;
        q_int8[d] = clamped; sum_q += clamped as i32;
    }
    let max_cand = RERANK_CANDIDATES.max(k * 5);
    let candidates = unsafe { scan_int8_vnni(&inner.int8_vectors, &inner.norms_sq, &q_int8, &probed, &inner.cluster_starts, scale, sum_q, max_cand) };
    let qnorm: f32 = query.iter().map(|&x| x * x).sum();
    let mut exact: Vec<DistId> = Vec::with_capacity(candidates.len());
    for c in &candidates {
        let v = &inner.vectors[c.idx * DIM..(c.idx + 1) * DIM];
        let dot: f32 = query.iter().zip(v.iter()).map(|(&q, &vi)| q * vi).sum();
        exact.push(DistId { dist: inner.norms_sq[c.idx] - 2.0 * dot, id: inner.ids[c.idx] });
    }
    exact.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(Ordering::Equal));
    exact.into_iter().take(k).map(|d| SearchResult { id: d.id, distance: (d.dist + qnorm).max(0.0).sqrt() as f64 }).collect()
}

#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn scan_int8_vnni(int8_vectors: &[u8], norms_sq: &[f32], query_int8: &[i8], probed: &[usize], cluster_starts: &[usize], scale: f32, sum_q: i32, max_cand: usize) -> Vec<DistIdx> {
    let qp = query_int8.as_ptr();
    let q0 = _mm512_castps_si512(_mm512_loadu_ps(qp as *const f32));
    let q1 = _mm512_castps_si512(_mm512_loadu_ps(qp.add(64) as *const f32));
    let scale_sq = scale * scale; let factor = 2.0 * scale_sq;
    let offset = factor * 128.0 * sum_q as f32;
    let vp = int8_vectors.as_ptr(); let np = norms_sq.as_ptr();
    let mut heap: BinaryHeap<DistIdx> = BinaryHeap::with_capacity(max_cand);
    for &c in probed {
        let start = cluster_starts[c]; let end = cluster_starts[c + 1];
        for i in start..end {
            let base = vp.add(i * DIM);
            let v0 = _mm512_castps_si512(_mm512_loadu_ps(base as *const f32));
            let v1 = _mm512_castps_si512(_mm512_loadu_ps(base.add(64) as *const f32));
            let acc = _mm512_setzero_si512();
            let acc = _mm512_dpbusd_epi32(acc, v0, q0);
            let acc = _mm512_dpbusd_epi32(acc, v1, q1);
            let dot_raw = _mm512_reduce_add_epi32(acc) as f32;
            let proxy = *np.add(i) - factor * dot_raw + offset;
            if heap.len() < max_cand { heap.push(DistIdx { dist: proxy, idx: i }); }
            else if proxy < heap.peek().unwrap().dist { heap.pop(); heap.push(DistIdx { dist: proxy, idx: i }); }
        }
    }
    heap.into_iter().collect()
}

#[target_feature(enable = "avx512f")]
unsafe fn search_brute_avx512(inner: &DBInner, query: &[f32], k: usize) -> Vec<SearchResult> {
    let n = inner.ids.len(); let qp = query.as_ptr();
    let q0 = _mm512_loadu_ps(qp); let q1 = _mm512_loadu_ps(qp.add(16));
    let q2 = _mm512_loadu_ps(qp.add(32)); let q3 = _mm512_loadu_ps(qp.add(48));
    let q4 = _mm512_loadu_ps(qp.add(64)); let q5 = _mm512_loadu_ps(qp.add(80));
    let q6 = _mm512_loadu_ps(qp.add(96)); let q7 = _mm512_loadu_ps(qp.add(112));
    let vp = inner.vectors.as_ptr(); let np = inner.norms_sq.as_ptr(); let ip = inner.ids.as_ptr();
    let mut heap: BinaryHeap<DistId> = BinaryHeap::with_capacity(k);
    for i in 0..n {
        let base = vp.add(i * DIM);
        let mut a0 = _mm512_setzero_ps(); let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps(); let mut a3 = _mm512_setzero_ps();
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(base), q0, a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(base.add(16)), q1, a1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(base.add(32)), q2, a2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(base.add(48)), q3, a3);
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(base.add(64)), q4, a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(base.add(80)), q5, a1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(base.add(96)), q6, a2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(base.add(112)), q7, a3);
        let dot = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
        let dist = *np.add(i) - 2.0 * dot;
        if heap.len() < k { heap.push(DistId { dist, id: *ip.add(i) }); }
        else if dist < heap.peek().unwrap().dist { heap.pop(); heap.push(DistId { dist, id: *ip.add(i) }); }
    }
    let mut results: Vec<DistId> = heap.into_iter().collect();
    results.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(Ordering::Equal));
    let qnorm: f32 = query.iter().map(|&x| x * x).sum();
    results.into_iter().map(|d| SearchResult { id: d.id, distance: (d.dist + qnorm).max(0.0).sqrt() as f64 }).collect()
}

fn search_scalar(inner: &DBInner, query: &[f32], k: usize) -> Vec<SearchResult> {
    let n = inner.ids.len(); let dim = query.len();
    let mut heap: BinaryHeap<DistId> = BinaryHeap::with_capacity(k);
    for i in 0..n {
        let v = &inner.vectors[i * dim..(i + 1) * dim];
        let dot: f32 = v.iter().zip(query.iter()).map(|(&a, &b)| a * b).sum();
        let dist = inner.norms_sq[i] - 2.0 * dot;
        if heap.len() < k { heap.push(DistId { dist, id: inner.ids[i] }); }
        else if dist < heap.peek().unwrap().dist { heap.pop(); heap.push(DistId { dist, id: inner.ids[i] }); }
    }
    let mut results: Vec<DistId> = heap.into_iter().collect();
    results.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(Ordering::Equal));
    let qnorm: f32 = query.iter().map(|&x| x * x).sum();
    results.into_iter().map(|d| SearchResult { id: d.id, distance: (d.dist + qnorm).max(0.0).sqrt() as f64 }).collect()
}
