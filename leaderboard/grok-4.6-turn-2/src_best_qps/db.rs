use crate::api::SearchResult;
use crate::distance::*;
use parking_lot::RwLock;
use rayon::prelude::*;
use std::cell::RefCell;
use std::cmp::Ordering;

const DIM: usize = 128;
const NLIST: usize = 4096;
const NPROBE: usize = 48;
const KMEANS_ITERS: usize = 16;
const SAMPLE_SIZE: usize = 80_000;
const RERANK: usize = 80;

struct IvfList {
    ids: Vec<u64>,
    /// float32 originals for exact rerank
    data: Vec<f32>,
    /// int8 residuals (list_centroid subtracted), packed n * 128
    codes: Vec<i8>,
    /// ||residual||^2 for each vector
    res_norm2: Vec<f32>,
}

struct IvfIndex {
    centroids: Vec<f32>,
    lists: Vec<IvfList>,
}

struct Inner {
    ids: Vec<u64>,
    data: Vec<f32>,
    index: Option<IvfIndex>,
}

pub struct VectorDB {
    inner: RwLock<Inner>,
    has_avx512: bool,
}

struct TlsBuf {
    cdists: Vec<(f32, u32)>,
    cand: Vec<(f32, u32, u32)>,
    heap: Vec<(f32, u64)>,
}

impl TlsBuf {
    fn new() -> Self {
        Self {
            cdists: Vec::with_capacity(NLIST),
            cand: Vec::with_capacity(RERANK),
            heap: Vec::with_capacity(16),
        }
    }
}

thread_local! {
    static TLS: RefCell<TlsBuf> = RefCell::new(TlsBuf::new());
}

impl VectorDB {
    pub fn new() -> Self {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build_global();

        Self {
            inner: RwLock::new(Inner {
                ids: Vec::new(),
                data: Vec::new(),
                index: None,
            }),
            has_avx512: is_x86_feature_detected!("avx512f"),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        if vector.len() != DIM {
            return;
        }
        let mut inner = self.inner.write();
        inner.ids.push(id);
        inner.data.extend_from_slice(&vector);
        inner.index = None;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut inner = self.inner.write();
        let mut count = 0usize;
        inner.ids.reserve(vectors.len());
        inner.data.reserve(vectors.len() * DIM);
        for (id, v) in vectors {
            if v.len() != DIM {
                continue;
            }
            inner.ids.push(id);
            inner.data.extend_from_slice(&v);
            count += 1;
        }
        inner.index = None;
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        if vector.len() != DIM || top_k == 0 {
            return Vec::new();
        }
        {
            let inner = self.inner.read();
            if inner.ids.is_empty() {
                return Vec::new();
            }
            if inner.index.is_some() {
                return self.search_inner(&inner, vector, top_k as usize);
            }
        }
        {
            let mut inner = self.inner.write();
            if inner.ids.is_empty() {
                return Vec::new();
            }
            if inner.index.is_none() {
                self.build_index(&mut inner);
            }
            self.search_inner(&inner, vector, top_k as usize)
        }
    }

    fn search_inner(&self, inner: &Inner, query: &[f32], k: usize) -> Vec<SearchResult> {
        let n = inner.ids.len();
        if n == 0 {
            return Vec::new();
        }
        if let Some(ref index) = inner.index {
            if n >= 2048 {
                return self.search_ivf(index, query, k);
            }
        }
        self.search_flat(&inner.data, &inner.ids, query, k)
    }

    fn search_flat(&self, data: &[f32], ids: &[u64], query: &[f32], k: usize) -> Vec<SearchResult> {
        let n = ids.len();
        let k = k.min(n);
        if k == 0 {
            return Vec::new();
        }
        TLS.with(|tls| {
            let mut tls = tls.borrow_mut();
            tls.heap.clear();
            if self.has_avx512 {
                unsafe {
                    scan_exact_avx512(query, data.as_ptr(), ids, n, k, &mut tls.heap);
                }
            } else {
                for i in 0..n {
                    let d = l2_squared(query, &data[i * DIM..(i + 1) * DIM]);
                    push_topk(&mut tls.heap, k, d, ids[i]);
                }
            }
            finalize_heap(&tls.heap)
        })
    }

    fn search_ivf(&self, index: &IvfIndex, query: &[f32], k: usize) -> Vec<SearchResult> {
        let nlist = index.lists.len();
        if nlist == 0 {
            return Vec::new();
        }

        TLS.with(|tls| {
            let mut tls = tls.borrow_mut();
            tls.cdists.resize(nlist, (0.0, 0));

            if self.has_avx512 {
                unsafe {
                    scan_centroids_avx512(query, index.centroids.as_ptr(), nlist, &mut tls.cdists);
                }
            } else {
                for i in 0..nlist {
                    tls.cdists[i] = (
                        l2_squared(query, &index.centroids[i * DIM..(i + 1) * DIM]),
                        i as u32,
                    );
                }
            }

            let nprobe = NPROBE.min(nlist);
            tls.cdists.select_nth_unstable_by(nprobe - 1, |a, b| {
                a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal)
            });
            tls.cdists[..nprobe]
                .sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));

            let rerank_n = RERANK.max(k);
            tls.cand.clear();

            for pi in 0..nprobe {
                let li = tls.cdists[pi].1 as usize;
                let list = &index.lists[li];
                let ln = list.ids.len();
                if ln == 0 {
                    continue;
                }

                // residual query = q - centroid
                let mut rq = [0.0f32; DIM];
                let cbase = li * DIM;
                for d in 0..DIM {
                    rq[d] = query[d] - index.centroids[cbase + d];
                }
                let mut qn2 = 0.0f32;
                for d in 0..DIM {
                    qn2 += rq[d] * rq[d];
                }

                if self.has_avx512 {
                    unsafe {
                        scan_sq8_avx512(
                            &rq,
                            qn2,
                            list.codes.as_ptr(),
                            list.res_norm2.as_ptr(),
                            ln,
                            li as u32,
                            rerank_n,
                            &mut tls.cand,
                        );
                    }
                } else {
                    for i in 0..ln {
                        let mut dot = 0.0f32;
                        let cp = i * DIM;
                        for d in 0..DIM {
                            dot += rq[d] * (list.codes[cp + d] as f32);
                        }
                        let approx = qn2 + list.res_norm2[i] - 2.0 * dot;
                        push_cand(&mut tls.cand, rerank_n, approx, li as u32, i as u32);
                    }
                }
            }

            // Exact rerank of candidates
            let cands: Vec<(u32, u32)> = tls.cand.iter().map(|&(_, li, loc)| (li, loc)).collect();
            tls.heap.clear();
            if self.has_avx512 {
                unsafe {
                    use std::arch::x86_64::*;
                    let qp = query.as_ptr();
                    let q0 = _mm512_loadu_ps(qp);
                    let q1 = _mm512_loadu_ps(qp.add(16));
                    let q2 = _mm512_loadu_ps(qp.add(32));
                    let q3 = _mm512_loadu_ps(qp.add(48));
                    let q4 = _mm512_loadu_ps(qp.add(64));
                    let q5 = _mm512_loadu_ps(qp.add(80));
                    let q6 = _mm512_loadu_ps(qp.add(96));
                    let q7 = _mm512_loadu_ps(qp.add(112));
                    for (li, loc) in cands {
                        let list = &index.lists[li as usize];
                        let d = l2_squared_qregs(
                            q0,
                            q1,
                            q2,
                            q3,
                            q4,
                            q5,
                            q6,
                            q7,
                            list.data.as_ptr().add(loc as usize * DIM),
                        );
                        push_topk(&mut tls.heap, k, d, list.ids[loc as usize]);
                    }
                }
            } else {
                for (li, loc) in cands {
                    let list = &index.lists[li as usize];
                    let locu = loc as usize;
                    let d = l2_squared(query, &list.data[locu * DIM..(locu + 1) * DIM]);
                    push_topk(&mut tls.heap, k, d, list.ids[locu]);
                }
            }
            finalize_heap(&tls.heap)
        })
    }

    fn build_index(&self, inner: &mut Inner) {
        let n = inner.ids.len();
        if n < 2048 {
            return;
        }

        let nlist = NLIST.min(n / 32).max(16);
        let sample_n = n.min(SAMPLE_SIZE);
        let stride = (n / sample_n).max(1);
        let mut sample = Vec::with_capacity(sample_n * DIM);
        let mut si = 0;
        while si < n && sample.len() / DIM < sample_n {
            sample.extend_from_slice(&inner.data[si * DIM..(si + 1) * DIM]);
            si += stride;
        }
        let sn = sample.len() / DIM;
        let k = nlist.min(sn);

        let centroids = kmeans(&sample, sn, k, KMEANS_ITERS, self.has_avx512);
        let actual_nlist = centroids.len() / DIM;

        let assigns = assign_flat(&inner.data, n, &centroids, actual_nlist, self.has_avx512);

        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); actual_nlist];
        for (i, &a) in assigns.iter().enumerate() {
            buckets[(a as usize).min(actual_nlist - 1)].push(i as u32);
        }

        let lists: Vec<IvfList> = buckets
            .into_par_iter()
            .enumerate()
            .map(|(li, idxs)| {
                let mut ids = Vec::with_capacity(idxs.len());
                let mut data = Vec::with_capacity(idxs.len() * DIM);
                let mut codes = Vec::with_capacity(idxs.len() * DIM);
                let mut res_norm2 = Vec::with_capacity(idxs.len());
                let cbase = li * DIM;
                for ix in idxs {
                    ids.push(inner.ids[ix as usize]);
                    let off = ix as usize * DIM;
                    data.extend_from_slice(&inner.data[off..off + DIM]);
                    let mut n2 = 0.0f32;
                    for d in 0..DIM {
                        let r = inner.data[off + d] - centroids[cbase + d];
                        // saturate to i8
                        let q = r.round();
                        let qi = q.clamp(-127.0, 127.0) as i8;
                        codes.push(qi);
                        let rf = qi as f32;
                        n2 += rf * rf;
                    }
                    res_norm2.push(n2);
                }
                IvfList {
                    ids,
                    data,
                    codes,
                    res_norm2,
                }
            })
            .collect();

        inner.index = Some(IvfIndex { centroids, lists });
    }
}

/// Approximate ||q_res - decode(code)||^2 = ||q||^2 + ||x||^2 - 2 q·x
/// where x is int8 residual (scale = 1).
#[target_feature(enable = "avx512f")]
unsafe fn scan_sq8_avx512(
    rq: &[f32; DIM],
    qn2: f32,
    codes: *const i8,
    norms: *const f32,
    n: usize,
    li: u32,
    rerank_n: usize,
    cand: &mut Vec<(f32, u32, u32)>,
) {
    use std::arch::x86_64::*;
    let qp = rq.as_ptr();
    let q0 = _mm512_loadu_ps(qp);
    let q1 = _mm512_loadu_ps(qp.add(16));
    let q2 = _mm512_loadu_ps(qp.add(32));
    let q3 = _mm512_loadu_ps(qp.add(48));
    let q4 = _mm512_loadu_ps(qp.add(64));
    let q5 = _mm512_loadu_ps(qp.add(80));
    let q6 = _mm512_loadu_ps(qp.add(96));
    let q7 = _mm512_loadu_ps(qp.add(112));

    let mut i = 0;
    while i < n {
        if i + 4 < n {
            _mm_prefetch(codes.add((i + 4) * DIM) as *const i8, _MM_HINT_T0);
        }
        let cp = codes.add(i * DIM);
        let dot = dot_q_i8(q0, q1, q2, q3, q4, q5, q6, q7, cp);
        let approx = qn2 + *norms.add(i) - 2.0 * dot;
        push_cand(cand, rerank_n, approx, li, i as u32);
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn dot_q_i8(
    q0: std::arch::x86_64::__m512,
    q1: std::arch::x86_64::__m512,
    q2: std::arch::x86_64::__m512,
    q3: std::arch::x86_64::__m512,
    q4: std::arch::x86_64::__m512,
    q5: std::arch::x86_64::__m512,
    q6: std::arch::x86_64::__m512,
    q7: std::arch::x86_64::__m512,
    codes: *const i8,
) -> f32 {
    use std::arch::x86_64::*;
    // Load 64 i8, convert 16 at a time to f32, FMA with query.
    let c0 = _mm_loadu_si128(codes as *const __m128i);
    let c1 = _mm_loadu_si128(codes.add(16) as *const __m128i);
    let c2 = _mm_loadu_si128(codes.add(32) as *const __m128i);
    let c3 = _mm_loadu_si128(codes.add(48) as *const __m128i);
    let c4 = _mm_loadu_si128(codes.add(64) as *const __m128i);
    let c5 = _mm_loadu_si128(codes.add(80) as *const __m128i);
    let c6 = _mm_loadu_si128(codes.add(96) as *const __m128i);
    let c7 = _mm_loadu_si128(codes.add(112) as *const __m128i);

    let f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c0));
    let f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c1));
    let f2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c2));
    let f3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c3));
    let f4 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c4));
    let f5 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c5));
    let f6 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c6));
    let f7 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c7));

    let mut a0 = _mm512_mul_ps(q0, f0);
    let mut a1 = _mm512_mul_ps(q1, f1);
    let mut a2 = _mm512_mul_ps(q2, f2);
    let mut a3 = _mm512_mul_ps(q3, f3);
    a0 = _mm512_fmadd_ps(q4, f4, a0);
    a1 = _mm512_fmadd_ps(q5, f5, a1);
    a2 = _mm512_fmadd_ps(q6, f6, a2);
    a3 = _mm512_fmadd_ps(q7, f7, a3);
    a0 = _mm512_add_ps(a0, a1);
    a2 = _mm512_add_ps(a2, a3);
    _mm512_reduce_add_ps(_mm512_add_ps(a0, a2))
}

#[target_feature(enable = "avx512f")]
unsafe fn scan_centroids_avx512(
    query: &[f32],
    centroids: *const f32,
    nlist: usize,
    out: &mut [(f32, u32)],
) {
    use std::arch::x86_64::*;
    let qp = query.as_ptr();
    let q0 = _mm512_loadu_ps(qp);
    let q1 = _mm512_loadu_ps(qp.add(16));
    let q2 = _mm512_loadu_ps(qp.add(32));
    let q3 = _mm512_loadu_ps(qp.add(48));
    let q4 = _mm512_loadu_ps(qp.add(64));
    let q5 = _mm512_loadu_ps(qp.add(80));
    let q6 = _mm512_loadu_ps(qp.add(96));
    let q7 = _mm512_loadu_ps(qp.add(112));
    let mut i = 0;
    while i + 2 <= nlist {
        _mm_prefetch(centroids.add((i + 4) * DIM) as *const i8, _MM_HINT_T0);
        let d0 = l2_squared_qregs(q0, q1, q2, q3, q4, q5, q6, q7, centroids.add(i * DIM));
        let d1 = l2_squared_qregs(q0, q1, q2, q3, q4, q5, q6, q7, centroids.add((i + 1) * DIM));
        out[i] = (d0, i as u32);
        out[i + 1] = (d1, (i + 1) as u32);
        i += 2;
    }
    while i < nlist {
        let d = l2_squared_qregs(q0, q1, q2, q3, q4, q5, q6, q7, centroids.add(i * DIM));
        out[i] = (d, i as u32);
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn scan_exact_avx512(
    query: &[f32],
    data: *const f32,
    ids: &[u64],
    n: usize,
    k: usize,
    heap: &mut Vec<(f32, u64)>,
) {
    use std::arch::x86_64::*;
    let qp = query.as_ptr();
    let q0 = _mm512_loadu_ps(qp);
    let q1 = _mm512_loadu_ps(qp.add(16));
    let q2 = _mm512_loadu_ps(qp.add(32));
    let q3 = _mm512_loadu_ps(qp.add(48));
    let q4 = _mm512_loadu_ps(qp.add(64));
    let q5 = _mm512_loadu_ps(qp.add(80));
    let q6 = _mm512_loadu_ps(qp.add(96));
    let q7 = _mm512_loadu_ps(qp.add(112));
    for i in 0..n {
        let d = l2_squared_qregs(q0, q1, q2, q3, q4, q5, q6, q7, data.add(i * DIM));
        push_topk(heap, k, d, ids[i]);
    }
}

#[inline(always)]
fn push_topk(heap: &mut Vec<(f32, u64)>, k: usize, dist: f32, id: u64) {
    if heap.len() < k {
        heap.push((dist, id));
        if heap.len() == k {
            heap_build(heap);
        }
        return;
    }
    if dist < heap[0].0 {
        heap[0] = (dist, id);
        heap_sift_down(heap, 0);
    }
}

#[inline(always)]
fn push_cand(heap: &mut Vec<(f32, u32, u32)>, k: usize, dist: f32, li: u32, loc: u32) {
    if heap.len() < k {
        heap.push((dist, li, loc));
        if heap.len() == k {
            heap_build3(heap);
        }
        return;
    }
    if dist < heap[0].0 {
        heap[0] = (dist, li, loc);
        heap_sift_down3(heap, 0);
    }
}

fn heap_build(h: &mut [(f32, u64)]) {
    let n = h.len();
    if n < 2 {
        return;
    }
    for i in (0..n / 2).rev() {
        heap_sift_down(h, i);
    }
}

#[inline(always)]
fn heap_sift_down(h: &mut [(f32, u64)], mut i: usize) {
    let n = h.len();
    loop {
        let l = 2 * i + 1;
        let r = l + 1;
        let mut largest = i;
        if l < n && h[l].0 > h[largest].0 {
            largest = l;
        }
        if r < n && h[r].0 > h[largest].0 {
            largest = r;
        }
        if largest == i {
            break;
        }
        h.swap(i, largest);
        i = largest;
    }
}

fn heap_build3(h: &mut [(f32, u32, u32)]) {
    let n = h.len();
    if n < 2 {
        return;
    }
    for i in (0..n / 2).rev() {
        heap_sift_down3(h, i);
    }
}

#[inline(always)]
fn heap_sift_down3(h: &mut [(f32, u32, u32)], mut i: usize) {
    let n = h.len();
    loop {
        let l = 2 * i + 1;
        let r = l + 1;
        let mut largest = i;
        if l < n && h[l].0 > h[largest].0 {
            largest = l;
        }
        if r < n && h[r].0 > h[largest].0 {
            largest = r;
        }
        if largest == i {
            break;
        }
        h.swap(i, largest);
        i = largest;
    }
}

fn finalize_heap(heap: &[(f32, u64)]) -> Vec<SearchResult> {
    let mut v = heap.to_vec();
    v.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    v.into_iter()
        .map(|(d, id)| SearchResult {
            id,
            distance: (d as f64).sqrt(),
        })
        .collect()
}

fn kmeans(data: &[f32], n: usize, k: usize, iters: usize, avx512: bool) -> Vec<f32> {
    let k = k.min(n).max(1);
    let mut centroids = vec![0.0f32; k * DIM];
    let mut rng = 0xC0FFEE1234u64;
    for i in 0..k {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let base = (i * n) / k;
        let jitter = (rng as usize) % ((n / k).max(1));
        let src = (base + jitter) % n;
        centroids[i * DIM..(i + 1) * DIM].copy_from_slice(&data[src * DIM..(src + 1) * DIM]);
    }

    let mut assigns = vec![0u32; n];
    for iter in 0..iters {
        if avx512 {
            assigns
                .par_chunks_mut(2048)
                .enumerate()
                .for_each(|(chunk_i, chunk)| {
                    let base = chunk_i * 2048;
                    unsafe {
                        assign_chunk_avx512(data, base, chunk, &centroids, k);
                    }
                });
        } else {
            assigns.par_iter_mut().enumerate().for_each(|(i, a)| {
                *a = nearest_centroid(&data[i * DIM..(i + 1) * DIM], &centroids, k);
            });
        }

        let nthreads = 4usize;
        let chunk = (n + nthreads - 1) / nthreads;
        let partials: Vec<(Vec<f32>, Vec<u32>)> = (0..nthreads)
            .into_par_iter()
            .map(|t| {
                let start = t * chunk;
                let end = (start + chunk).min(n);
                let mut sums = vec![0.0f32; k * DIM];
                let mut counts = vec![0u32; k];
                for i in start..end {
                    let c = assigns[i] as usize;
                    counts[c] += 1;
                    let s = c * DIM;
                    let p = i * DIM;
                    for d in 0..DIM {
                        sums[s + d] += data[p + d];
                    }
                }
                (sums, counts)
            })
            .collect();

        let mut sums = vec![0.0f32; k * DIM];
        let mut counts = vec![0u32; k];
        for (ps, pc) in partials {
            for i in 0..sums.len() {
                sums[i] += ps[i];
            }
            for i in 0..k {
                counts[i] += pc[i];
            }
        }

        for c in 0..k {
            if counts[c] == 0 {
                let src = ((c as u64)
                    .wrapping_mul(7919)
                    .wrapping_add(iter as u64 * 104729)) as usize
                    % n;
                centroids[c * DIM..(c + 1) * DIM]
                    .copy_from_slice(&data[src * DIM..(src + 1) * DIM]);
            } else {
                let inv = 1.0 / counts[c] as f32;
                let s = c * DIM;
                for d in 0..DIM {
                    centroids[s + d] = sums[s + d] * inv;
                }
            }
        }
    }
    centroids
}

fn assign_flat(data: &[f32], n: usize, centroids: &[f32], k: usize, avx512: bool) -> Vec<u32> {
    let mut assigns = vec![0u32; n];
    if avx512 {
        assigns
            .par_chunks_mut(2048)
            .enumerate()
            .for_each(|(chunk_i, chunk)| {
                let base = chunk_i * 2048;
                unsafe {
                    assign_chunk_avx512(data, base, chunk, centroids, k);
                }
            });
    } else {
        assigns.par_iter_mut().enumerate().for_each(|(i, a)| {
            *a = nearest_centroid(&data[i * DIM..(i + 1) * DIM], centroids, k);
        });
    }
    assigns
}

fn nearest_centroid(v: &[f32], centroids: &[f32], k: usize) -> u32 {
    let mut best = 0u32;
    let mut best_d = f32::MAX;
    for c in 0..k {
        let d = l2_squared_scalar(v, &centroids[c * DIM..(c + 1) * DIM]);
        if d < best_d {
            best_d = d;
            best = c as u32;
        }
    }
    best
}

#[target_feature(enable = "avx512f")]
unsafe fn assign_chunk_avx512(
    data: &[f32],
    base: usize,
    chunk: &mut [u32],
    centroids: &[f32],
    k: usize,
) {
    use std::arch::x86_64::*;
    let cp = centroids.as_ptr();
    for (j, slot) in chunk.iter_mut().enumerate() {
        let i = base + j;
        let vp = data.as_ptr().add(i * DIM);
        let q0 = _mm512_loadu_ps(vp);
        let q1 = _mm512_loadu_ps(vp.add(16));
        let q2 = _mm512_loadu_ps(vp.add(32));
        let q3 = _mm512_loadu_ps(vp.add(48));
        let q4 = _mm512_loadu_ps(vp.add(64));
        let q5 = _mm512_loadu_ps(vp.add(80));
        let q6 = _mm512_loadu_ps(vp.add(96));
        let q7 = _mm512_loadu_ps(vp.add(112));
        let mut best = 0u32;
        let mut best_d = f32::MAX;
        for c in 0..k {
            let d = l2_squared_qregs(q0, q1, q2, q3, q4, q5, q6, q7, cp.add(c * DIM));
            if d < best_d {
                best_d = d;
                best = c as u32;
            }
        }
        *slot = best;
    }
}
