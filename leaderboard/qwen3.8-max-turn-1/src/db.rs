use crate::api::SearchResult;
use crate::distance::{has_avx512, l2_squared, l2sq128_avx512, l2sq_scalar, DIM};
use rayon::prelude::*;
use std::collections::BinaryHeap;
use std::sync::RwLock;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

// ---------------------------------------------------------------------------
// Tuning constants
// ---------------------------------------------------------------------------

/// Number of coarse clusters probed per query.
const NPROBE: usize = 12;
/// Number of coarse clusters (power of two).
const TARGET_K: usize = 256;
/// Number of PQ sub-quantizers (DIM / DS of them).
const PQ_M: usize = 16;
/// Dimension of each PQ sub-vector.
const PQ_DS: usize = 8;
/// Codebook size per sub-quantizer (8-bit codes).
const PQ_K2: usize = 256;
/// k-means iterations for PQ codebook training.
const PQ_ITERS: usize = 12;
/// Number of training samples for PQ codebooks.
const PQ_SAMPLES: usize = 100_000;
/// Candidates kept from the PQ scan and re-ranked with exact distances.
const RERANK: usize = 128;
/// k-means iterations for coarse quantizer training.
const KMEANS_ITERS: usize = 12;
/// If more than this many vectors were inserted after the index was built,
/// rebuild the index (robustness for interleaved insert/search workloads).
const MAX_PENDING: usize = 200_000;
/// Number of parallel chunks used during index build.
const CHUNKS: usize = 16;

pub struct VectorDB {
    inner: RwLock<Inner>,
}

struct Inner {
    ids: Vec<u64>,
    data: Vec<f32>, // flat, n x DIM
    index: Option<Index>,
}

/// IVF + residual product-quantized (PQ) index with exact re-ranking.
struct Index {
    k: usize,
    centroids: Vec<f32>,  // k x DIM
    starts: Vec<u32>,     // k+1 prefix offsets
    codes: Vec<u8>,       // n x PQ_M PQ codes (cluster-major)
    f32data: Vec<f32>,    // n x DIM exact vectors (cluster-major, re-rank)
    ids: Vec<u64>,        // reordered ids
    pq_cent_t: Vec<f32>,  // PQ_M x PQ_DS x PQ_K2, dim-major (for ADC tables)
    pq_cent: Vec<f32>,    // PQ_M x PQ_K2 x PQ_DS, row-major (for encoding)
}

// ---------------------------------------------------------------------------
// Top-k collector (max-heap of size k, keyed by f32 distance bits).
// ---------------------------------------------------------------------------

struct TopK {
    heap: BinaryHeap<(u32, u64)>,
    k: usize,
    thresh: f32,
}

impl TopK {
    fn new(k: usize) -> Self {
        Self {
            heap: BinaryHeap::with_capacity(k + 1),
            k,
            thresh: f32::INFINITY,
        }
    }

    #[inline]
    fn consider(&mut self, d: f32, id: u64) {
        if self.heap.len() < self.k || d < self.thresh {
            self.heap.push((d.to_bits(), id));
            if self.heap.len() > self.k {
                self.heap.pop();
            }
            if self.heap.len() == self.k {
                self.thresh = f32::from_bits(self.heap.peek().unwrap().0);
            }
        }
    }

    fn into_raw(self) -> Vec<(f32, u64)> {
        self.heap
            .into_iter()
            .map(|(b, v)| (f32::from_bits(b), v))
            .collect()
    }

    fn finish(self) -> Vec<SearchResult> {
        let mut v: Vec<SearchResult> = self
            .heap
            .into_iter()
            .map(|(b, id)| SearchResult {
                id,
                distance: (f32::from_bits(b) as f64).sqrt(),
            })
            .collect();
        v.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        v
    }
}

// ---------------------------------------------------------------------------
// VectorDB
// ---------------------------------------------------------------------------

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: RwLock::new(Inner {
                ids: Vec::new(),
                data: Vec::new(),
                index: None,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        if vector.len() != DIM {
            return;
        }
        let mut g = self.inner.write().unwrap();
        g.ids.push(id);
        g.data.extend_from_slice(&vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut g = self.inner.write().unwrap();
        let n_valid = vectors.iter().filter(|(_, v)| v.len() == DIM).count();
        g.ids.reserve(n_valid);
        g.data.reserve(n_valid * DIM);
        for (id, v) in vectors {
            if v.len() != DIM {
                continue;
            }
            g.ids.push(id);
            g.data.extend_from_slice(&v);
        }
        n_valid
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let k = top_k as usize;
        if k == 0 {
            return Vec::new();
        }

        {
            let g = self.inner.read().unwrap();
            if g.ids.is_empty() {
                return Vec::new();
            }
            let ready = g
                .index
                .as_ref()
                .map(|idx| g.ids.len() - idx.ids.len() <= MAX_PENDING)
                .unwrap_or(false);
            if ready {
                let idx = g.index.as_ref().unwrap();
                let mut topk = TopK::new(k);
                if vector.len() == DIM {
                    search_index(idx, vector, &mut topk);
                    let indexed = idx.ids.len();
                    if g.ids.len() > indexed {
                        scan_rows_f32(
                            &g.data[indexed * DIM..],
                            &g.ids[indexed..],
                            vector,
                            &mut topk,
                        );
                    }
                } else {
                    brute_generic(&g.data, &g.ids, vector, &mut topk);
                }
                return topk.finish();
            }
        }

        let mut g = self.inner.write().unwrap();
        if g.ids.is_empty() {
            return Vec::new();
        }
        let rebuild = g
            .index
            .as_ref()
            .map(|idx| g.ids.len() - idx.ids.len() > MAX_PENDING)
            .unwrap_or(true);
        if rebuild {
            g.index = Some(build_index(&g.data, &g.ids));
        }
        let idx = g.index.as_ref().unwrap();
        let mut topk = TopK::new(k);
        if vector.len() == DIM {
            search_index(idx, vector, &mut topk);
        } else {
            brute_generic(&g.data, &g.ids, vector, &mut topk);
        }
        topk.finish()
    }
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

fn search_index(idx: &Index, q: &[f32], topk: &mut TopK) {
    let k = idx.k;

    let mut dists = vec![0f32; k];
    centroid_dists(q, &idx.centroids, &mut dists);

    let nprobe = NPROBE.min(k);
    let mut order: Vec<u32> = (0..k as u32).collect();
    if nprobe < k {
        order.select_nth_unstable_by(nprobe - 1, |&a, &b| {
            dists[a as usize].total_cmp(&dists[b as usize])
        });
        order.truncate(nprobe);
    }
    order.sort_unstable_by(|&a, &b| dists[a as usize].total_cmp(&dists[b as usize]));

    let mut cand = TopK::new(RERANK);
    let mut table = vec![0f32; PQ_M * PQ_K2];

    for &c in &order {
        let c = c as usize;
        let s = idx.starts[c] as usize;
        let e = idx.starts[c + 1] as usize;
        if e == s {
            continue;
        }
        build_pq_table(q, &idx.centroids[c * DIM..(c + 1) * DIM], &idx.pq_cent_t, &mut table);
        scan_pq_codes(&table, &idx.codes[s * PQ_M..e * PQ_M], s, &mut cand);
    }

    let cands = cand.into_raw();
    rerank_exact(idx, &cands, q, topk);
}

fn rerank_exact(idx: &Index, cands: &[(f32, u64)], q: &[f32], topk: &mut TopK) {
    let avx = has_avx512();
    for &(_, pos) in cands {
        let p = pos as usize;
        let row = &idx.f32data[p * DIM..(p + 1) * DIM];
        let dist = if avx {
            #[cfg(target_arch = "x86_64")]
            {
                unsafe { l2sq128_avx512(q.as_ptr(), row.as_ptr()) }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                l2sq_scalar(q, row, DIM)
            }
        } else {
            l2sq_scalar(q, row, DIM)
        };
        topk.consider(dist, idx.ids[p]);
    }
}

fn brute_generic(data: &[f32], ids: &[u64], q: &[f32], topk: &mut TopK) {
    for (i, id) in ids.iter().enumerate() {
        let d = l2_squared(q, &data[i * DIM..(i + 1) * DIM]) as f32;
        topk.consider(d, *id);
    }
}

// ---------------------------------------------------------------------------
// Query-time kernels
// ---------------------------------------------------------------------------

fn centroid_dists(q: &[f32], cents: &[f32], out: &mut [f32]) {
    let k = out.len();
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512() {
            unsafe { centroid_dists_avx512(q.as_ptr(), cents.as_ptr(), k, out.as_mut_ptr()) };
            return;
        }
    }
    #[allow(unreachable_code)]
    for c in 0..k {
        out[c] = l2sq_scalar(q, &cents[c * DIM..(c + 1) * DIM], DIM);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn centroid_dists_avx512(q: *const f32, cents: *const f32, k: usize, out: *mut f32) {
    let qv: [__m512; 8] = std::array::from_fn(|i| _mm512_loadu_ps(q.add(i * 16)));
    for c in 0..k {
        let p = cents.add(c * DIM);
        let mut acc = _mm512_setzero_ps();
        for i in 0..8 {
            let d = _mm512_sub_ps(_mm512_loadu_ps(p.add(i * 16)), qv[i]);
            acc = _mm512_fmadd_ps(d, d, acc);
        }
        *out.add(c) = _mm512_reduce_add_ps(acc);
    }
}

fn build_pq_table(q: &[f32], coarse: &[f32], pq_cent_t: &[f32], table: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512() {
            unsafe { build_pq_table_avx(q.as_ptr(), coarse.as_ptr(), pq_cent_t.as_ptr(), table.as_mut_ptr()) };
            return;
        }
    }
    #[allow(unreachable_code)]
    build_pq_table_scalar(q, coarse, pq_cent_t, table);
}

fn build_pq_table_scalar(q: &[f32], coarse: &[f32], pq_cent_t: &[f32], table: &mut [f32]) {
    for m in 0..PQ_M {
        for code in 0..PQ_K2 {
            let mut s = 0f32;
            for d in 0..PQ_DS {
                let qd = q[m * PQ_DS + d] - coarse[m * PQ_DS + d];
                let v = pq_cent_t[m * PQ_DS * PQ_K2 + d * PQ_K2 + code];
                let diff = qd - v;
                s += diff * diff;
            }
            table[m * PQ_K2 + code] = s;
        }
    }
}

/// ADC table builder, AVX2 (32 codes per iteration).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn build_pq_table_avx(
    q: *const f32,
    coarse: *const f32,
    pq_cent_t: *const f32, // PQ_M x PQ_DS x PQ_K2 dim-major
    table: *mut f32,       // PQ_M x PQ_K2
) {
    let mut m = 0usize;
    while m < PQ_M {
        let ct = pq_cent_t.add(m * PQ_DS * PQ_K2);
        let tb = table.add(m * PQ_K2);
        let qb = q.add(m * PQ_DS);
        let cb = coarse.add(m * PQ_DS);
        let mut block = 0usize;
        while block < PQ_K2 {
            let mut acc = _mm256_setzero_ps();
            let mut d = 0usize;
            while d < PQ_DS {
                let v = _mm256_loadu_ps(ct.add(d * PQ_K2 + block));
                let qd = _mm256_set1_ps(*qb.add(d) - *cb.add(d));
                let diff = _mm256_sub_ps(qd, v);
                acc = _mm256_fmadd_ps(diff, diff, acc);
                d += 1;
            }
            _mm256_storeu_ps(tb.add(block), acc);
            block += 32;
        }
        m += 1;
    }
}

fn scan_pq_codes(table: &[f32], codes: &[u8], start_pos: usize, topk: &mut TopK) {
    let n = codes.len() / PQ_M;
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512() {
            unsafe {
                scan_pq_codes_avx512(table.as_ptr(), codes.as_ptr(), n, start_pos, topk)
            };
            return;
        }
    }
    #[allow(unreachable_code)]
    scan_pq_codes_scalar(table, codes, start_pos, topk);
}

fn scan_pq_codes_scalar(table: &[f32], codes: &[u8], start_pos: usize, topk: &mut TopK) {
    let n = codes.len() / PQ_M;
    for i in 0..n {
        let cp = &codes[i * PQ_M..(i + 1) * PQ_M];
        let mut s = 0f32;
        for m in 0..PQ_M {
            s += table[m * PQ_K2 + cp[m] as usize];
        }
        topk.consider(s, (start_pos + i) as u64);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scan_pq_codes_avx512(
    table: *const f32,
    codes: *const u8,
    n: usize,
    start_pos: usize,
    topk: &mut TopK,
) {
    let mut i = 0usize;
    while i < n {
        if i + 256 < n {
            _mm_prefetch(codes.add((i + 256) * PQ_M) as *const i8, _MM_HINT_T1);
        }
        let cp = codes.add(i * PQ_M);
        let mut s = *table.add(*cp.add(0) as usize);
        s += *table.add(1 * PQ_K2 + *cp.add(1) as usize);
        s += *table.add(2 * PQ_K2 + *cp.add(2) as usize);
        s += *table.add(3 * PQ_K2 + *cp.add(3) as usize);
        s += *table.add(4 * PQ_K2 + *cp.add(4) as usize);
        s += *table.add(5 * PQ_K2 + *cp.add(5) as usize);
        s += *table.add(6 * PQ_K2 + *cp.add(6) as usize);
        s += *table.add(7 * PQ_K2 + *cp.add(7) as usize);
        s += *table.add(8 * PQ_K2 + *cp.add(8) as usize);
        s += *table.add(9 * PQ_K2 + *cp.add(9) as usize);
        s += *table.add(10 * PQ_K2 + *cp.add(10) as usize);
        s += *table.add(11 * PQ_K2 + *cp.add(11) as usize);
        s += *table.add(12 * PQ_K2 + *cp.add(12) as usize);
        s += *table.add(13 * PQ_K2 + *cp.add(13) as usize);
        s += *table.add(14 * PQ_K2 + *cp.add(14) as usize);
        s += *table.add(15 * PQ_K2 + *cp.add(15) as usize);
        topk.consider(s, (start_pos + i) as u64);
        i += 1;
    }
}

fn scan_rows_f32(data: &[f32], ids: &[u64], q: &[f32], topk: &mut TopK) {
    for (i, id) in ids.iter().enumerate() {
        let row = &data[i * DIM..(i + 1) * DIM];
        let mut s = 0f32;
        for j in 0..DIM {
            let d = q[j] - row[j];
            s += d * d;
        }
        topk.consider(s, *id);
    }
}

// ---------------------------------------------------------------------------
// Index build
// ---------------------------------------------------------------------------

fn build_index(data: &[f32], ids: &[u64]) -> Index {
    let n = ids.len();
    let avx = has_avx512();

    let mut k = TARGET_K.min(((n as f64).sqrt() as usize).next_power_of_two());
    k = k.clamp(1, 4096);
    while k > 1 && n / k < 16 {
        k /= 2;
    }

    let sample_n = n.min(128 * k);
    let sample_idx: Vec<usize> = (0..sample_n)
        .map(|i| ((i as u64 * n as u64) / sample_n as u64) as usize)
        .collect();

    let mut centroids = vec![0f32; k * DIM];
    for c in 0..k {
        let si = sample_idx[c * sample_n / k];
        centroids[c * DIM..(c + 1) * DIM].copy_from_slice(&data[si * DIM..(si + 1) * DIM]);
    }

    for iter in 0..KMEANS_ITERS {
        kmeans_step(data, &sample_idx, &mut centroids, k, avx, iter);
    }

    let mut assign = vec![0u32; n];
    assign_all(data, &centroids, &mut assign, k, avx);

    let mut counts = vec![0u32; k];
    for &c in &assign {
        counts[c as usize] += 1;
    }
    let mut starts = vec![0u32; k + 1];
    for c in 0..k {
        starts[c + 1] = starts[c] + counts[c];
    }

    let pq_sample_n = n.min(PQ_SAMPLES);
    let pq_sample_idx: Vec<usize> = (0..pq_sample_n)
        .map(|i| ((i as u64 * n as u64) / pq_sample_n as u64) as usize)
        .collect();
    let mut residuals = vec![0f32; pq_sample_n * DIM];
    for (si, &i) in pq_sample_idx.iter().enumerate() {
        let c = assign[i] as usize;
        for j in 0..DIM {
            residuals[si * DIM + j] = data[i * DIM + j] - centroids[c * DIM + j];
        }
    }

    let mut pq_cent = vec![0f32; PQ_M * PQ_K2 * PQ_DS];
    for m in 0..PQ_M {
        pq_kmeans(&residuals, pq_sample_n, m * PQ_DS, &mut pq_cent[m * PQ_K2 * PQ_DS..]);
    }
    let mut pq_cent_t = vec![0f32; PQ_M * PQ_DS * PQ_K2];
    for m in 0..PQ_M {
        for code in 0..PQ_K2 {
            for d in 0..PQ_DS {
                pq_cent_t[m * PQ_DS * PQ_K2 + d * PQ_K2 + code] =
                    pq_cent[m * PQ_K2 * PQ_DS + code * PQ_DS + d];
            }
        }
    }

    let mut codes = vec![0u8; n * PQ_M];
    encode_all(data, &assign, &centroids, &pq_cent, &mut codes);

    let mut ocodes = vec![0u8; n * PQ_M];
    let mut of32 = vec![0f32; n * DIM];
    let mut oids = vec![0u64; n];
    let mut cursor = starts.clone();
    for i in 0..n {
        let c = assign[i] as usize;
        let pos = cursor[c] as usize;
        cursor[c] += 1;
        oids[pos] = ids[i];
        ocodes[pos * PQ_M..(pos + 1) * PQ_M].copy_from_slice(&codes[i * PQ_M..(i + 1) * PQ_M]);
        of32[pos * DIM..(pos + 1) * DIM].copy_from_slice(&data[i * DIM..(i + 1) * DIM]);
    }

    Index {
        k,
        centroids,
        starts,
        codes: ocodes,
        f32data: of32,
        ids: oids,
        pq_cent_t,
        pq_cent,
    }
}

fn pq_kmeans(res: &[f32], nsamp: usize, dim_off: usize, out: &mut [f32]) {
    for c in 0..PQ_K2 {
        let si = c * nsamp / PQ_K2;
        out[c * PQ_DS..(c + 1) * PQ_DS].copy_from_slice(&res[si * DIM + dim_off..si * DIM + dim_off + PQ_DS]);
    }

    let nch = CHUNKS.min(nsamp.max(1));
    let chunk = (nsamp + nch - 1) / nch;

    for _it in 0..PQ_ITERS {
        let mut sums = vec![0f32; nch * PQ_K2 * PQ_DS];
        let mut counts = vec![0u32; nch * PQ_K2];
        let sums_base = sums.as_mut_ptr() as usize;
        let counts_base = counts.as_mut_ptr() as usize;
        let cents_base = out.as_ptr() as usize;
        let res_base = res.as_ptr() as usize;

        (0..nch).into_par_iter().for_each(move |ci| {
            let s = ci * chunk;
            let e = (s + chunk).min(nsamp);
            let sums_p = sums_base as *mut f32;
            let counts_p = counts_base as *mut u32;
            let cents = cents_base as *const f32;
            let res_p = res_base as *const f32;
            let lsums =
                unsafe { std::slice::from_raw_parts_mut(sums_p.add(ci * PQ_K2 * PQ_DS), PQ_K2 * PQ_DS) };
            let lcounts = unsafe { std::slice::from_raw_parts_mut(counts_p.add(ci * PQ_K2), PQ_K2) };
            for si in s..e {
                let q = unsafe { res_p.add(si * DIM + dim_off) };
                let c = unsafe { nearest8_scalar(q, cents) } as usize;
                lcounts[c] += 1;
                let acc = &mut lsums[c * PQ_DS..(c + 1) * PQ_DS];
                for d in 0..PQ_DS {
                    acc[d] += unsafe { *q.add(d) };
                }
            }
        });

        let mut tot = vec![0u32; PQ_K2];
        for ci in 0..nch {
            for c in 0..PQ_K2 {
                tot[c] += counts[ci * PQ_K2 + c];
            }
        }
        let mut merged = vec![0f64; PQ_K2 * PQ_DS];
        for ci in 0..nch {
            for c in 0..PQ_K2 {
                if counts[ci * PQ_K2 + c] == 0 {
                    continue;
                }
                let src = &sums[(ci * PQ_K2 + c) * PQ_DS..(ci * PQ_K2 + c + 1) * PQ_DS];
                let dst = &mut merged[c * PQ_DS..(c + 1) * PQ_DS];
                for d in 0..PQ_DS {
                    dst[d] += src[d] as f64;
                }
            }
        }
        for c in 0..PQ_K2 {
            if tot[c] > 0 {
                let inv = 1.0 / tot[c] as f64;
                for d in 0..PQ_DS {
                    out[c * PQ_DS + d] = (merged[c * PQ_DS + d] * inv) as f32;
                }
            } else {
                let si = (c * 7919) % nsamp;
                out[c * PQ_DS..(c + 1) * PQ_DS]
                    .copy_from_slice(&res[si * DIM + dim_off..si * DIM + dim_off + PQ_DS]);
            }
        }
    }
}

fn encode_all(
    data: &[f32],
    assign: &[u32],
    centroids: &[f32],
    pq_cent: &[f32],
    codes: &mut [u8],
) {
    let n = assign.len();
    let nch = CHUNKS.min(n.max(1));
    let chunk = (n + nch - 1) / nch;
    let codes_base = codes.as_mut_ptr() as usize;
    let cents_base = pq_cent.as_ptr() as usize;

    (0..nch).into_par_iter().for_each(move |ci| {
        let s = ci * chunk;
        let e = (s + chunk).min(n);
        let codes_p = codes_base as *mut u8;
        let cents = cents_base as *const f32;
        let mut res = [0f32; DIM];
        for i in s..e {
            let c = assign[i] as usize;
            for j in 0..DIM {
                res[j] = data[i * DIM + j] - centroids[c * DIM + j];
            }
            for m in 0..PQ_M {
                let cents_m = unsafe { cents.add(m * PQ_K2 * PQ_DS) };
                let code = unsafe { nearest8_scalar(res[m * PQ_DS..].as_ptr(), cents_m) };
                unsafe { *codes_p.add(i * PQ_M + m) = code as u8 };
            }
        }
    });
}

unsafe fn nearest8_scalar(q: *const f32, cents: *const f32) -> u32 {
    let mut best = f32::INFINITY;
    let mut besti = 0u32;
    for c in 0..PQ_K2 {
        let mut s = 0f32;
        for d in 0..PQ_DS {
            let diff = *q.add(d) - *cents.add(c * PQ_DS + d);
            s += diff * diff;
        }
        if s < best {
            best = s;
            besti = c as u32;
        }
    }
    besti
}

// ---------------------------------------------------------------------------
// Coarse k-means
// ---------------------------------------------------------------------------

fn kmeans_step(
    data: &[f32],
    sample_idx: &[usize],
    centroids: &mut [f32],
    k: usize,
    avx: bool,
    iter: usize,
) {
    let nch = CHUNKS.min(sample_idx.len().max(1));
    let chunk = (sample_idx.len() + nch - 1) / nch;
    let mut sums = vec![0f32; nch * k * DIM];
    let mut counts = vec![0u32; nch * k];

    let sums_base = sums.as_mut_ptr() as usize;
    let counts_base = counts.as_mut_ptr() as usize;
    let cents_base = centroids.as_ptr() as usize;

    sample_idx
        .par_chunks(chunk)
        .enumerate()
        .for_each(move |(ci, idxs)| {
            let sums_p = sums_base as *mut f32;
            let counts_p = counts_base as *mut u32;
            let cents = cents_base as *const f32;
            let lsums = unsafe { std::slice::from_raw_parts_mut(sums_p.add(ci * k * DIM), k * DIM) };
            let lcounts = unsafe { std::slice::from_raw_parts_mut(counts_p.add(ci * k), k) };
            for &si in idxs {
                let q = unsafe { data.as_ptr().add(si * DIM) };
                let c = nearest_centroid(q, cents, k, avx) as usize;
                lcounts[c] += 1;
                let acc = &mut lsums[c * DIM..(c + 1) * DIM];
                let row = &data[si * DIM..(si + 1) * DIM];
                for j in 0..DIM {
                    acc[j] += row[j];
                }
            }
        });

    let mut tot = vec![0u64; k];
    let mut merged = vec![0f64; k * DIM];
    for ci in 0..nch {
        for c in 0..k {
            let cnt = counts[ci * k + c];
            if cnt == 0 {
                continue;
            }
            tot[c] += cnt as u64;
            let src = &sums[(ci * k + c) * DIM..(ci * k + c + 1) * DIM];
            let dst = &mut merged[c * DIM..(c + 1) * DIM];
            for j in 0..DIM {
                dst[j] += src[j] as f64;
            }
        }
    }
    for c in 0..k {
        if tot[c] > 0 {
            let inv = 1.0 / tot[c] as f64;
            for j in 0..DIM {
                centroids[c * DIM + j] = (merged[c * DIM + j] * inv) as f32;
            }
        } else {
            let si = sample_idx
                [(c.wrapping_mul(7919).wrapping_add(iter.wrapping_mul(104729))) % sample_idx.len()];
            centroids[c * DIM..(c + 1) * DIM].copy_from_slice(&data[si * DIM..(si + 1) * DIM]);
        }
    }
}

fn assign_all(data: &[f32], centroids: &[f32], assign: &mut [u32], k: usize, avx: bool) {
    let n = assign.len();
    let nch = CHUNKS.min(n.max(1));
    let chunk = (n + nch - 1) / nch;
    let assign_base = assign.as_mut_ptr() as usize;
    let cents_base = centroids.as_ptr() as usize;

    (0..nch).into_par_iter().for_each(move |ci| {
        let s = ci * chunk;
        let e = (s + chunk).min(n);
        let cents = cents_base as *const f32;
        let assign_p = assign_base as *mut u32;
        for i in s..e {
            let q = unsafe { data.as_ptr().add(i * DIM) };
            let c = nearest_centroid(q, cents, k, avx);
            unsafe { *assign_p.add(i) = c };
        }
    });
}

#[inline]
fn nearest_centroid(q: *const f32, cents: *const f32, k: usize, avx: bool) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if avx {
            return unsafe { nearest_centroid_avx512(q, cents, k) };
        }
    }
    #[allow(unused_variables)]
    let _ = avx;
    unsafe { nearest_centroid_scalar(q, cents, k) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn nearest_centroid_avx512(q: *const f32, cents: *const f32, k: usize) -> u32 {
    let qv: [__m512; 8] = std::array::from_fn(|i| _mm512_loadu_ps(q.add(i * 16)));
    let mut best = f32::INFINITY;
    let mut besti = 0u32;
    for c in 0..k {
        let p = cents.add(c * DIM);
        let mut acc = _mm512_setzero_ps();
        for i in 0..8 {
            let d = _mm512_sub_ps(_mm512_loadu_ps(p.add(i * 16)), qv[i]);
            acc = _mm512_fmadd_ps(d, d, acc);
        }
        let dist = _mm512_reduce_add_ps(acc);
        if dist < best {
            best = dist;
            besti = c as u32;
        }
    }
    besti
}

unsafe fn nearest_centroid_scalar(q: *const f32, cents: *const f32, k: usize) -> u32 {
    let mut best = f32::INFINITY;
    let mut besti = 0u32;
    for c in 0..k {
        let mut s = 0f32;
        for j in 0..DIM {
            let d = *q.add(j) - *cents.add(c * DIM + j);
            s += d * d;
        }
        if s < best {
            best = s;
            besti = c as u32;
        }
    }
    besti
}
