use crate::api::SearchResult;
use crate::distance::{has_avx512, l2_squared, l2sq_scalar, DIM};
use rayon::prelude::*;
use std::collections::BinaryHeap;
use std::sync::{OnceLock, RwLock};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Number of inverted lists probed per query (recall/speed tradeoff).
const NPROBE: usize = 32;
/// k-means iterations for coarse quantizer training.
const KMEANS_ITERS: usize = 12;
/// If more than this many vectors were inserted after the index was built,
/// rebuild the index (robustness for interleaved insert/search workloads).
const MAX_PENDING: usize = 200_000;
/// Number of parallel chunks used during index build.
const CHUNKS: usize = 16;
/// Software-prefetch distance (vectors ahead) inside a scan segment.
const PF_DIST: usize = 128;

pub struct VectorDB {
    inner: RwLock<Inner>,
}

struct Inner {
    ids: Vec<u64>,
    data: Vec<f32>, // flat, n x DIM
    index: Option<Index>,
}

/// IVF + scalar-quantized (SQ8) flat index.
///
/// Vectors are reordered by k-means cluster (so each probe scans one
/// contiguous region) and stored as per-dimension uint8 codes:
///   x_j ~= off_j + scale_j * code_j
/// Squared distance decomposes as
///   ||q-x||^2 = A(q) - dot(B(q), codes) + norm_w(x)
/// which scans 128 bytes per vector instead of 512. The dot product is
/// computed with AVX512-VNNI int8 ops when available.
struct Index {
    k: usize,
    centroids: Vec<f32>, // k x DIM
    starts: Vec<u32>,    // k+1 prefix offsets
    codes: Vec<u8>,      // n x DIM quantized codes (cluster-major)
    norms: Vec<f32>,     // per-vector sum (scale_j*code_j)^2
    ids: Vec<u64>,       // reordered ids
    off: [f32; DIM],
    scale: [f32; DIM],
}

/// Cached AVX512-VNNI availability.
fn has_vnni() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            is_x86_feature_detected!("avx512vnni")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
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
                // safe: distances are non-negative finite floats, whose bit
                // pattern orders identically to their value.
                self.thresh = f32::from_bits(self.heap.peek().unwrap().0);
            }
        }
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

        // Fast path: index is built and the un-indexed tail is small.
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

        // Slow path: build the index, then search.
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

    // Distance from the query to every centroid.
    let mut dists = vec![0f32; k];
    centroid_dists(q, &idx.centroids, &mut dists);

    // Pick the NPROBE closest centroids.
    let nprobe = NPROBE.min(k);
    let mut order: Vec<u32> = (0..k as u32).collect();
    if nprobe < k {
        order.select_nth_unstable_by(nprobe - 1, |&a, &b| {
            dists[a as usize].total_cmp(&dists[b as usize])
        });
        order.truncate(nprobe);
    }
    // Closest first: tightens the top-k threshold sooner.
    order.sort_unstable_by(|&a, &b| dists[a as usize].total_cmp(&dists[b as usize]));

    // Precompute the per-query SQ8 decomposition:
    //   ||q-x||^2 = qa - dot(b, codes) + norm_w
    let mut qa = 0f32;
    let mut b = [0f32; DIM];
    for j in 0..DIM {
        let u = q[j] - idx.off[j];
        qa += u * u;
        b[j] = 2.0 * idx.scale[j] * u;
    }

    // Collect probed segments as (start, len).
    let mut segs: Vec<(u32, u32)> = Vec::with_capacity(nprobe);
    for &c in &order {
        let c = c as usize;
        let s = idx.starts[c];
        let e = idx.starts[c + 1];
        if e > s {
            segs.push((s, e - s));
        }
    }
    scan_segments_sq8(&segs, idx, &b, qa, topk);
}

fn brute_generic(data: &[f32], ids: &[u64], q: &[f32], topk: &mut TopK) {
    for (i, id) in ids.iter().enumerate() {
        let d = l2_squared(q, &data[i * DIM..(i + 1) * DIM]) as f32;
        topk.consider(d, *id);
    }
}

// ---------------------------------------------------------------------------
// Distance kernels used at query time
// ---------------------------------------------------------------------------

/// Distance from `q` to each of the `k` centroids.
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

/// Scan all probed SQ8 segments, updating the top-k collector.
#[inline]
fn scan_segments_sq8(segs: &[(u32, u32)], idx: &Index, b: &[f32; DIM], qa: f32, topk: &mut TopK) {
    // VNNI path: quantize the per-query coefficient vector to int8 once.
    #[cfg(target_arch = "x86_64")]
    {
        if has_vnni() {
            let mut bmax = 0f32;
            for j in 0..DIM {
                bmax = bmax.max(b[j].abs());
            }
            let sigma = bmax / 127.0;
            let inv = if sigma > 0.0 { 1.0 / sigma } else { 0.0 };
            let mut qb = [0u8; DIM];
            for j in 0..DIM {
                qb[j] = (b[j] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
            }
            unsafe {
                scan_segments_sq8_vnni(
                    qb.as_ptr(),
                    sigma,
                    qa,
                    idx.codes.as_ptr(),
                    idx.norms.as_ptr(),
                    idx.ids.as_ptr(),
                    segs.as_ptr(),
                    segs.len(),
                    topk,
                )
            };
            return;
        }
        if has_avx512() {
            unsafe {
                scan_segments_sq8_avx512(
                    b.as_ptr(),
                    qa,
                    idx.codes.as_ptr(),
                    idx.norms.as_ptr(),
                    idx.ids.as_ptr(),
                    segs.as_ptr(),
                    segs.len(),
                    topk,
                )
            };
            return;
        }
    }
    #[allow(unreachable_code)]
    for &(s, len) in segs {
        let s = s as usize;
        let len = len as usize;
        scan_rows_sq8_scalar(
            &idx.codes[s * DIM..(s + len) * DIM],
            &idx.norms[s..s + len],
            &idx.ids[s..s + len],
            b,
            qa,
            topk,
        );
    }
}

fn scan_rows_sq8_scalar(codes: &[u8], norms: &[f32], ids: &[u64], b: &[f32; DIM], qa: f32, topk: &mut TopK) {
    for (i, id) in ids.iter().enumerate() {
        let row = &codes[i * DIM..(i + 1) * DIM];
        let mut dot = 0f32;
        for j in 0..DIM {
            dot += b[j] * row[j] as f32;
        }
        topk.consider((qa - dot + norms[i]).max(0.0), *id);
    }
}

/// Scan full-precision rows (used only for the small pending tail).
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

/// Shared prefetching prologue for a scan segment: prefetch the head of the
/// next segment while this one is being processed.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn prefetch_next_segment(codes: *const u8, segs: *const (u32, u32), r: usize, nseg: usize) {
    if r + 1 < nseg {
        let (ns, nlen) = *segs.add(r + 1);
        let head_bytes = (nlen as usize).min(48) * DIM;
        let base = codes.add(ns as usize * DIM);
        let mut off = 0usize;
        while off < head_bytes {
            _mm_prefetch(base.add(off) as *const i8, _MM_HINT_T1);
            off += 64;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn scan_segments_sq8_vnni(
    qb: *const u8, // 128 int8-quantized coefficients
    sigma: f32,
    qa: f32,
    codes: *const u8,
    norms: *const f32,
    ids: *const u64,
    segs: *const (u32, u32),
    nseg: usize,
    topk: &mut TopK,
) {
    let blo = _mm512_castps_si512(_mm512_loadu_ps(qb as *const f32));
    let bhi = _mm512_castps_si512(_mm512_loadu_ps(qb.add(64) as *const f32));

    for r in 0..nseg {
        let (s, len) = *segs.add(r);
        let len = len as usize;
        prefetch_next_segment(codes, segs, r, nseg);

        let base = codes.add(s as usize * DIM);
        let np = norms.add(s as usize);
        let idp = ids.add(s as usize);

        let mut i = 0usize;
        while i + 2 <= len {
            if i + PF_DIST < len {
                let pf = base.add((i + PF_DIST) * DIM);
                _mm_prefetch(pf as *const i8, _MM_HINT_T1);
                _mm_prefetch(pf.add(64) as *const i8, _MM_HINT_T1);
            }
            let c0 = base.add(i * DIM);
            let c1 = base.add((i + 1) * DIM);
            let mut a0 = _mm512_setzero_si512();
            a0 = _mm512_dpbusd_epi32(
                a0,
                _mm512_castps_si512(_mm512_loadu_ps(c0 as *const f32)),
                blo,
            );
            a0 = _mm512_dpbusd_epi32(
                a0,
                _mm512_castps_si512(_mm512_loadu_ps(c0.add(64) as *const f32)),
                bhi,
            );
            let mut a1 = _mm512_setzero_si512();
            a1 = _mm512_dpbusd_epi32(
                a1,
                _mm512_castps_si512(_mm512_loadu_ps(c1 as *const f32)),
                blo,
            );
            a1 = _mm512_dpbusd_epi32(
                a1,
                _mm512_castps_si512(_mm512_loadu_ps(c1.add(64) as *const f32)),
                bhi,
            );
            let d0 = qa - sigma * (_mm512_reduce_add_epi32(a0) as f32) + *np.add(i);
            let d1 = qa - sigma * (_mm512_reduce_add_epi32(a1) as f32) + *np.add(i + 1);
            topk.consider(d0.max(0.0), *idp.add(i));
            topk.consider(d1.max(0.0), *idp.add(i + 1));
            i += 2;
        }
        while i < len {
            let c0 = base.add(i * DIM);
            let mut a0 = _mm512_setzero_si512();
            a0 = _mm512_dpbusd_epi32(
                a0,
                _mm512_castps_si512(_mm512_loadu_ps(c0 as *const f32)),
                blo,
            );
            a0 = _mm512_dpbusd_epi32(
                a0,
                _mm512_castps_si512(_mm512_loadu_ps(c0.add(64) as *const f32)),
                bhi,
            );
            let d0 = qa - sigma * (_mm512_reduce_add_epi32(a0) as f32) + *np.add(i);
            topk.consider(d0.max(0.0), *idp.add(i));
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scan_segments_sq8_avx512(
    b: *const f32,
    qa: f32,
    codes: *const u8,
    norms: *const f32,
    ids: *const u64,
    segs: *const (u32, u32),
    nseg: usize,
    topk: &mut TopK,
) {
    let bv: [__m512; 8] = std::array::from_fn(|i| _mm512_loadu_ps(b.add(i * 16)));

    for r in 0..nseg {
        let (s, len) = *segs.add(r);
        let len = len as usize;
        prefetch_next_segment(codes, segs, r, nseg);

        let base = codes.add(s as usize * DIM);
        let np = norms.add(s as usize);
        let idp = ids.add(s as usize);

        let mut i = 0usize;
        while i + 2 <= len {
            if i + PF_DIST < len {
                let pf = base.add((i + PF_DIST) * DIM);
                _mm_prefetch(pf as *const i8, _MM_HINT_T1);
                _mm_prefetch(pf.add(64) as *const i8, _MM_HINT_T1);
            }
            let c0 = base.add(i * DIM);
            let c1 = base.add((i + 1) * DIM);
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            for j in 0..8 {
                let r0 = _mm_loadu_si128(c0.add(j * 16) as *const __m128i);
                a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r0)), bv[j], a0);
                let r1 = _mm_loadu_si128(c1.add(j * 16) as *const __m128i);
                a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r1)), bv[j], a1);
            }
            let d0 = qa - _mm512_reduce_add_ps(a0) + *np.add(i);
            let d1 = qa - _mm512_reduce_add_ps(a1) + *np.add(i + 1);
            topk.consider(d0.max(0.0), *idp.add(i));
            topk.consider(d1.max(0.0), *idp.add(i + 1));
            i += 2;
        }
        while i < len {
            let c0 = base.add(i * DIM);
            let mut a0 = _mm512_setzero_ps();
            for j in 0..8 {
                let r0 = _mm_loadu_si128(c0.add(j * 16) as *const __m128i);
                a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r0)), bv[j], a0);
            }
            let d0 = qa - _mm512_reduce_add_ps(a0) + *np.add(i);
            topk.consider(d0.max(0.0), *idp.add(i));
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Index build (k-means coarse quantizer + SQ8 + cluster-major reordering)
// ---------------------------------------------------------------------------

fn build_index(data: &[f32], ids: &[u64]) -> Index {
    let n = ids.len();
    let avx = has_avx512();

    // Number of clusters ~ sqrt(n), power of two.
    let mut k = ((n as f64).sqrt() as usize).next_power_of_two();
    k = k.clamp(1, 4096);
    while k > 1 && n / k < 16 {
        k /= 2;
    }

    // Training sample (strided, deterministic).
    let sample_n = n.min(128 * k);
    let sample_idx: Vec<usize> = (0..sample_n)
        .map(|i| ((i as u64 * n as u64) / sample_n as u64) as usize)
        .collect();

    // Initialize centroids from strided samples.
    let mut centroids = vec![0f32; k * DIM];
    for c in 0..k {
        let si = sample_idx[c * sample_n / k];
        centroids[c * DIM..(c + 1) * DIM].copy_from_slice(&data[si * DIM..(si + 1) * DIM]);
    }

    for iter in 0..KMEANS_ITERS {
        kmeans_step(data, &sample_idx, &mut centroids, k, avx, iter);
    }

    // Assign every vector to its nearest centroid.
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

    // Per-dimension min/max for scalar quantization.
    let (mins, maxs) = dim_minmax(data, n);
    let mut off = [0f32; DIM];
    let mut scale = [0f32; DIM];
    for j in 0..DIM {
        off[j] = mins[j];
        scale[j] = (maxs[j] - mins[j]) / 255.0;
    }

    // Quantize all vectors and compute per-vector weighted norms.
    let mut codes = vec![0u8; n * DIM];
    let mut norms = vec![0f32; n];
    quantize_all(data, &mut codes, &mut norms, &off, &scale, n);

    // Reorder codes/norms/ids into cluster-major layout.
    let mut ocodes = vec![0u8; n * DIM];
    let mut onorms = vec![0f32; n];
    let mut oids = vec![0u64; n];
    let mut cursor = starts.clone();
    for i in 0..n {
        let c = assign[i] as usize;
        let pos = cursor[c] as usize;
        cursor[c] += 1;
        oids[pos] = ids[i];
        onorms[pos] = norms[i];
        ocodes[pos * DIM..(pos + 1) * DIM].copy_from_slice(&codes[i * DIM..(i + 1) * DIM]);
    }

    Index {
        k,
        centroids,
        starts,
        codes: ocodes,
        norms: onorms,
        ids: oids,
        off,
        scale,
    }
}

fn dim_minmax(data: &[f32], n: usize) -> ([f32; DIM], [f32; DIM]) {
    let chunkv = ((n + CHUNKS - 1) / CHUNKS).max(1);
    data.par_chunks(chunkv * DIM)
        .map(|chunk| {
            let mut mn = [f32::INFINITY; DIM];
            let mut mx = [f32::NEG_INFINITY; DIM];
            for row in chunk.chunks_exact(DIM) {
                for j in 0..DIM {
                    if row[j] < mn[j] {
                        mn[j] = row[j];
                    }
                    if row[j] > mx[j] {
                        mx[j] = row[j];
                    }
                }
            }
            (mn, mx)
        })
        .reduce(
            || ([f32::INFINITY; DIM], [f32::NEG_INFINITY; DIM]),
            |(a1, b1), (a2, b2)| {
                let mut mn = [0f32; DIM];
                let mut mx = [0f32; DIM];
                for j in 0..DIM {
                    mn[j] = a1[j].min(a2[j]);
                    mx[j] = b1[j].max(b2[j]);
                }
                (mn, mx)
            },
        )
}

fn quantize_all(
    data: &[f32],
    codes: &mut [u8],
    norms: &mut [f32],
    off: &[f32; DIM],
    scale: &[f32; DIM],
    n: usize,
) {
    let mut inv = [0f32; DIM];
    for j in 0..DIM {
        inv[j] = if scale[j] > 0.0 { 1.0 / scale[j] } else { 0.0 };
    }
    let codes_base = codes.as_mut_ptr() as usize;
    let norms_base = norms.as_mut_ptr() as usize;
    let nch = CHUNKS.min(n.max(1));
    let chunk = (n + nch - 1) / nch;

    (0..nch).into_par_iter().for_each(move |ci| {
        let s = ci * chunk;
        let e = (s + chunk).min(n);
        let codes_p = codes_base as *mut u8;
        let norms_p = norms_base as *mut f32;
        for i in s..e {
            let row = &data[i * DIM..(i + 1) * DIM];
            let mut norm = 0f32;
            for j in 0..DIM {
                let mut cv = 0u8;
                if inv[j] > 0.0 {
                    cv = ((row[j] - off[j]) * inv[j]).round().clamp(0.0, 255.0) as u8;
                }
                unsafe { *codes_p.add(i * DIM + j) = cv };
                let w = scale[j] * cv as f32;
                norm += w * w;
            }
            unsafe { *norms_p.add(i) = norm };
        }
    });
}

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

    // Pass raw pointers to rayon closures as usize (Send + Sync).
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

    // Merge partial sums and recompute centroids.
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
            // Reseed empty cluster with a (deterministic) sample point.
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
