//! Vector database with an IVF (inverted file) index built via hierarchical k-means.
//!
//! Design:
//! - Vectors accumulate in a flat "pending" buffer (ids + contiguous f32 data).
//! - Once enough data exists, an IVF index is built (in background or lazily on search):
//!   * Hierarchical k-means (32 top clusters x 32 sub clusters ~ 1024 centroids) trained
//!     on a subsample.
//!   * Every vector is assigned to its exact nearest centroid.
//!   * Vectors are counting-sorted into contiguous per-cluster blocks for cache-friendly scans.
//!   * A per-vector int16-quantized copy (min/scale + 16-bit codes) is kept for fast
//!     approximate scanning; candidates are re-ranked with exact f32 distances.
//! - Search probes the NPROBE nearest clusters, scans quantized data with AVX-512 kernels
//!   into a wide candidate heap, then re-ranks candidates exactly. Any still-unindexed
//!   pending vectors are brute-forced.

use crate::api::SearchResult;
use crate::distance;
use rayon::prelude::*;
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const DIM: usize = 128;

// Index / build tuning
const MIN_INDEX_SIZE: usize = 60_000; // below this, brute force only
const REBUILD_MIN: usize = 100_000; // pending size that triggers rebuild when index exists
const BG_TRIGGER: usize = 990_000; // start background build during bulk loading
const TRAIN_SAMPLE: usize = 160_000;
const K_TOP: usize = 32;
const K_SUB: usize = 32;
const IT_TOP: usize = 12;
const IT_SUB: usize = 8;
const NPROBE: usize = 72;
const CHUNK_POINTS: usize = 8192;
const MAX_CENTROIDS: usize = 1024;
const WIDE_HEAP_CAP: usize = 128;

struct Index {
    centroids: Vec<f32>, // kc * DIM
    starts: Vec<u32>,    // kc + 1 offsets (in vectors)
    ids: Vec<u64>,       // n, cluster order
    data: Vec<f32>,      // n * DIM, cluster order (exact, for re-ranking)
    qdata: Vec<u16>,     // n * DIM u16 codes, cluster order (fast approximate scan)
    qparams: Vec<f32>,   // 2 per vector: [min, scale]
    n: usize,
    kc: usize,
}

impl Index {
    fn empty() -> Self {
        Index {
            centroids: Vec::new(),
            starts: vec![0],
            ids: Vec::new(),
            data: Vec::new(),
            qdata: Vec::new(),
            qparams: Vec::new(),
            n: 0,
            kc: 0,
        }
    }
}

struct Shared {
    index: Arc<Index>,
    pend_ids: Vec<u64>,
    pend_data: Vec<f32>,
}

fn needs_build(g: &Shared) -> bool {
    let total = g.index.n + g.pend_ids.len();
    if g.index.n == 0 {
        total >= MIN_INDEX_SIZE
    } else {
        g.pend_ids.len() >= REBUILD_MIN
    }
}

pub struct VectorDB {
    shared: Arc<RwLock<Shared>>,
    build_lock: Arc<Mutex<()>>,
    bg_started: AtomicBool,
}

impl VectorDB {
    pub fn new() -> Self {
        // Build work runs on at most 4 threads (the cores we are pinned to).
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build_global();
        VectorDB {
            shared: Arc::new(RwLock::new(Shared {
                index: Arc::new(Index::empty()),
                pend_ids: Vec::new(),
                pend_data: Vec::new(),
            })),
            build_lock: Arc::new(Mutex::new(())),
            bg_started: AtomicBool::new(false),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        if vector.len() != DIM {
            return;
        }
        let mut g = self.shared.write().unwrap();
        g.pend_ids.push(id);
        g.pend_data.extend_from_slice(&vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut count = 0usize;
        let mut maybe_bg = false;
        {
            let mut g = self.shared.write().unwrap();
            g.pend_ids.reserve(vectors.len());
            g.pend_data.reserve(vectors.len() * DIM);
            for (id, v) in vectors {
                if v.len() != DIM {
                    continue;
                }
                g.pend_ids.push(id);
                g.pend_data.extend_from_slice(&v);
                count += 1;
            }
            let total = g.index.n + g.pend_ids.len();
            if g.index.n == 0 && total >= BG_TRIGGER {
                maybe_bg = true;
            }
        }
        if maybe_bg && !self.bg_started.swap(true, Ordering::SeqCst) {
            let shared = self.shared.clone();
            let bl = self.build_lock.clone();
            std::thread::spawn(move || {
                ensure_built_inner(&shared, &bl);
            });
        }
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let k = top_k.max(1) as usize;
        if vector.len() != DIM {
            return self.search_generic(vector, k);
        }
        self.ensure_built();
        let g = self.shared.read().unwrap();
        let mut heap = TopK::new(k);
        if g.index.n > 0 {
            unsafe { ivf_probe(&g.index, vector, &mut heap) };
        }
        if !g.pend_ids.is_empty() {
            // Pending vectors are scanned exactly (they are few).
            unsafe {
                scan_block_exact(
                    vector.as_ptr(),
                    g.pend_data.as_ptr(),
                    g.pend_ids.as_ptr(),
                    g.pend_ids.len(),
                    &mut heap,
                );
            }
        }
        heap.into_results()
    }

    fn ensure_built(&self) {
        ensure_built_inner(&self.shared, &self.build_lock)
    }

    /// Slow fallback for unexpected vector dimensionality.
    fn search_generic(&self, vector: &[f32], k: usize) -> Vec<SearchResult> {
        let g = self.shared.read().unwrap();
        let mut cand: Vec<(f64, u64)> = Vec::new();
        for i in 0..g.index.n {
            let d = distance::l2_distance(vector, &g.index.data[i * DIM..(i + 1) * DIM]);
            cand.push((d, g.index.ids[i]));
        }
        for i in 0..g.pend_ids.len() {
            let d = distance::l2_distance(vector, &g.pend_data[i * DIM..(i + 1) * DIM]);
            cand.push((d, g.pend_ids[i]));
        }
        cand.sort_by(|a, b| a.0.total_cmp(&b.0));
        cand.truncate(k);
        cand.into_iter()
            .map(|(d, id)| SearchResult { id, distance: d })
            .collect()
    }
}

fn ensure_built_inner(shared: &Arc<RwLock<Shared>>, build_lock: &Arc<Mutex<()>>) {
    {
        let g = shared.read().unwrap();
        if !needs_build(&g) {
            return;
        }
    }
    let _bl = build_lock.lock().unwrap();
    loop {
        let need = {
            let g = shared.read().unwrap();
            needs_build(&g)
        };
        if !need {
            return;
        }
        // Snapshot: existing index rows + pending rows form the full dataset.
        let (all_ids, all_data, pend_len) = {
            let g = shared.read().unwrap();
            let total = g.index.n + g.pend_ids.len();
            let mut ids = Vec::with_capacity(total);
            ids.extend_from_slice(&g.index.ids);
            ids.extend_from_slice(&g.pend_ids);
            let mut data = Vec::with_capacity(total * DIM);
            data.extend_from_slice(&g.index.data);
            data.extend_from_slice(&g.pend_data);
            (ids, data, g.pend_ids.len())
        };
        if all_ids.len() < MIN_INDEX_SIZE {
            return;
        }
        let index = build_index(all_ids, all_data); // heavy; no locks held
        {
            let mut g = shared.write().unwrap();
            g.index = Arc::new(index);
            let drain_n = pend_len.min(g.pend_ids.len());
            g.pend_ids.drain(..drain_n);
            g.pend_data.drain(..drain_n * DIM);
        }
        // loop re-checks: if more inserts piled up meanwhile, rebuild once more
    }
}

// ---------------------------------------------------------------------------
// Search kernels (AVX-512)
// ---------------------------------------------------------------------------

/// Squared L2 between query (128 floats) and one candidate vector.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn dist_one(qp: *const f32, vp: *const f32) -> f32 {
    let mut acc = _mm512_setzero_ps();
    for c in 0..8 {
        let d = _mm512_sub_ps(_mm512_loadu_ps(qp.add(c * 16)), _mm512_loadu_ps(vp.add(c * 16)));
        acc = _mm512_fmadd_ps(d, d, acc);
    }
    _mm512_reduce_add_ps(acc)
}

/// Squared L2 between query and 16 consecutive candidate vectors (each 128 floats).
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn dist16(qp: *const f32, vp: *const f32, out: *mut f32) {
    let q = [
        _mm512_loadu_ps(qp),
        _mm512_loadu_ps(qp.add(16)),
        _mm512_loadu_ps(qp.add(32)),
        _mm512_loadu_ps(qp.add(48)),
        _mm512_loadu_ps(qp.add(64)),
        _mm512_loadu_ps(qp.add(80)),
        _mm512_loadu_ps(qp.add(96)),
        _mm512_loadu_ps(qp.add(112)),
    ];
    let mut acc = [_mm512_setzero_ps(); 16];
    for c in 0..8 {
        let qc = q[c];
        for j in 0..16 {
            let v = _mm512_loadu_ps(vp.add(j * DIM + c * 16));
            let d = _mm512_sub_ps(v, qc);
            acc[j] = _mm512_fmadd_ps(d, d, acc[j]);
        }
    }
    for j in 0..16 {
        *out.add(j) = _mm512_reduce_add_ps(acc[j]);
    }
}

/// Approximate squared L2 between query and one int16-quantized candidate vector.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn dist_one_q16(qp: *const f32, up: *const u16, mn: f32, sc: f32) -> f32 {
    let mnv = _mm512_set1_ps(mn);
    let scv = _mm512_set1_ps(sc);
    let mut acc = _mm512_setzero_ps();
    let p = up as *const f32;
    for c in 0..4 {
        let r = _mm512_castps_si512(_mm512_loadu_ps(p.add(c * 16)));
        let lo = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(r)));
        let hi = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(r, 1)));
        let b0 = _mm512_sub_ps(mnv, _mm512_loadu_ps(qp.add(c * 32)));
        let t0 = _mm512_fmadd_ps(scv, lo, b0);
        acc = _mm512_fmadd_ps(t0, t0, acc);
        let b1 = _mm512_sub_ps(mnv, _mm512_loadu_ps(qp.add(c * 32 + 16)));
        let t1 = _mm512_fmadd_ps(scv, hi, b1);
        acc = _mm512_fmadd_ps(t1, t1, acc);
    }
    _mm512_reduce_add_ps(acc)
}

/// Scan `m` int16-quantized candidate vectors, updating the wide (approximate) heap.
/// `base` is the cluster-ordered position of the first vector.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn scan_block_q16(
    qp: *const f32,
    up: *const u16,
    params: *const f32,
    base: usize,
    m: usize,
    heap: &mut WideHeap,
) {
    let q = [
        _mm512_loadu_ps(qp),
        _mm512_loadu_ps(qp.add(16)),
        _mm512_loadu_ps(qp.add(32)),
        _mm512_loadu_ps(qp.add(48)),
        _mm512_loadu_ps(qp.add(64)),
        _mm512_loadu_ps(qp.add(80)),
        _mm512_loadu_ps(qp.add(96)),
        _mm512_loadu_ps(qp.add(112)),
    ];
    let mut i = 0usize;
    while i + 8 <= m {
        let mut acc = [_mm512_setzero_ps(); 8];
        for j in 0..8 {
            let mn = _mm512_set1_ps(*params.add(2 * (i + j)));
            let sc = _mm512_set1_ps(*params.add(2 * (i + j) + 1));
            let p = up.add((i + j) * DIM) as *const f32;
            for c in 0..4 {
                let r = _mm512_castps_si512(_mm512_loadu_ps(p.add(c * 16)));
                let lo = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(r)));
                let hi = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(
                    _mm512_extracti64x4_epi64(r, 1),
                ));
                let b0 = _mm512_sub_ps(mn, *q.get_unchecked(c * 2));
                let t0 = _mm512_fmadd_ps(sc, lo, b0);
                *acc.get_unchecked_mut(j) =
                    _mm512_fmadd_ps(t0, t0, *acc.get_unchecked(j));
                let b1 = _mm512_sub_ps(mn, *q.get_unchecked(c * 2 + 1));
                let t1 = _mm512_fmadd_ps(sc, hi, b1);
                *acc.get_unchecked_mut(j) =
                    _mm512_fmadd_ps(t1, t1, *acc.get_unchecked(j));
            }
        }
        for j in 0..8 {
            let dv = _mm512_reduce_add_ps(*acc.get_unchecked(j));
            if dv < heap.worst {
                heap.insert(dv, (base + i + j) as u32);
            }
        }
        i += 8;
    }
    while i < m {
        let mn = *params.add(2 * i);
        let sc = *params.add(2 * i + 1);
        let dv = dist_one_q16(qp, up.add(i * DIM), mn, sc);
        if dv < heap.worst {
            heap.insert(dv, (base + i) as u32);
        }
        i += 1;
    }
}

/// Scan `m` candidate vectors exactly (f32), updating the top-k heap.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn scan_block_exact(
    qp: *const f32,
    dp: *const f32,
    idp: *const u64,
    m: usize,
    heap: &mut TopK,
) {
    let mut i = 0usize;
    while i + 16 <= m {
        let mut d = [0f32; 16];
        dist16(qp, dp.add(i * DIM), d.as_mut_ptr());
        for j in 0..16 {
            let dv = *d.get_unchecked(j);
            if dv < heap.worst {
                heap.insert(dv, *idp.add(i + j));
            }
        }
        i += 16;
    }
    while i < m {
        let dv = dist_one(qp, dp.add(i * DIM));
        if dv < heap.worst {
            heap.insert(dv, *idp.add(i));
        }
        i += 1;
    }
}

/// Nearest centroid id for point p among kc centroids.
#[target_feature(enable = "avx512f")]
unsafe fn nearest_of(p: *const f32, cents: *const f32, kc: usize) -> u32 {
    let mut best = 0usize;
    let mut bd = f32::MAX;
    let mut i = 0usize;
    while i + 16 <= kc {
        let mut d = [0f32; 16];
        dist16(p, cents.add(i * DIM), d.as_mut_ptr());
        for j in 0..16 {
            if *d.get_unchecked(j) < bd {
                bd = *d.get_unchecked(j);
                best = i + j;
            }
        }
        i += 16;
    }
    while i < kc {
        let dv = dist_one(p, cents.add(i * DIM));
        if dv < bd {
            bd = dv;
            best = i;
        }
        i += 1;
    }
    best as u32
}

// ---------------------------------------------------------------------------
// Top-k structures
// ---------------------------------------------------------------------------

struct TopK {
    k: usize,
    n: usize,
    d: Vec<f32>,
    id: Vec<u64>,
    worst: f32,
}

impl TopK {
    fn new(k: usize) -> Self {
        TopK {
            k,
            n: 0,
            d: vec![0.0; k],
            id: vec![0; k],
            worst: f32::INFINITY,
        }
    }

    #[inline(always)]
    fn insert(&mut self, dist: f32, id: u64) {
        if self.n < self.k {
            self.d[self.n] = dist;
            self.id[self.n] = id;
            self.n += 1;
            if self.n == self.k {
                let mut w = self.d[0];
                for t in 1..self.k {
                    if self.d[t] > w {
                        w = self.d[t];
                    }
                }
                self.worst = w;
            }
        } else {
            let mut mi = 0usize;
            let mut mv = self.d[0];
            for t in 1..self.k {
                if self.d[t] > mv {
                    mv = self.d[t];
                    mi = t;
                }
            }
            self.d[mi] = dist;
            self.id[mi] = id;
            let mut w = self.d[0];
            for t in 1..self.k {
                if self.d[t] > w {
                    w = self.d[t];
                }
            }
            self.worst = w;
        }
    }

    fn into_results(self) -> Vec<SearchResult> {
        let mut v: Vec<(f32, u64)> = (0..self.n).map(|i| (self.d[i], self.id[i])).collect();
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        v.into_iter()
            .map(|(d, id)| SearchResult {
                id,
                distance: (d as f64).sqrt(),
            })
            .collect()
    }
}

/// Wider heap holding approximate distances + positions for later exact re-ranking.
struct WideHeap {
    cap: usize,
    n: usize,
    d: Vec<f32>,
    pos: Vec<u32>,
    worst: f32,
}

impl WideHeap {
    fn new(cap: usize) -> Self {
        WideHeap {
            cap,
            n: 0,
            d: vec![0.0; cap],
            pos: vec![0; cap],
            worst: f32::INFINITY,
        }
    }

    #[inline(always)]
    fn insert(&mut self, dist: f32, pos: u32) {
        if self.n < self.cap {
            self.d[self.n] = dist;
            self.pos[self.n] = pos;
            self.n += 1;
            if self.n == self.cap {
                let mut w = self.d[0];
                for t in 1..self.cap {
                    if self.d[t] > w {
                        w = self.d[t];
                    }
                }
                self.worst = w;
            }
        } else {
            let mut mi = 0usize;
            let mut mv = self.d[0];
            for t in 1..self.cap {
                if self.d[t] > mv {
                    mv = self.d[t];
                    mi = t;
                }
            }
            self.d[mi] = dist;
            self.pos[mi] = pos;
            let mut w = self.d[0];
            for t in 1..self.cap {
                if self.d[t] > w {
                    w = self.d[t];
                }
            }
            self.worst = w;
        }
    }
}

// ---------------------------------------------------------------------------
// IVF probing
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx512f")]
unsafe fn prefetch_cluster(idx: &Index, c: u32) {
    let s = *idx.starts.get_unchecked(c as usize) as usize;
    let base = idx.qdata.as_ptr().add(s * DIM) as *const i8;
    let mut off = 0isize;
    while off < 2048 {
        _mm_prefetch(base.offset(off), _MM_HINT_T0);
        off += 64;
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn ivf_probe(idx: &Index, q: &[f32], out_heap: &mut TopK) {
    let kc = idx.kc;
    let qp = q.as_ptr();

    // 1. Distance from query to every centroid (stack arrays, no per-query allocs).
    let mut cd = [0f32; MAX_CENTROIDS];
    let cp = idx.centroids.as_ptr();
    let mut i = 0usize;
    while i + 16 <= kc {
        let mut d = [0f32; 16];
        dist16(qp, cp.add(i * DIM), d.as_mut_ptr());
        for j in 0..16 {
            *cd.get_unchecked_mut(i + j) = *d.get_unchecked(j);
        }
        i += 16;
    }
    while i < kc {
        *cd.get_unchecked_mut(i) = dist_one(qp, cp.add(i * DIM));
        i += 1;
    }
    let mut order = [0u32; MAX_CENTROIDS];
    for j in 0..kc {
        *order.get_unchecked_mut(j) = j as u32;
    }
    let order_slice = order.get_unchecked_mut(..kc);
    order_slice.sort_unstable_by(|&a, &b| cd[a as usize].total_cmp(&cd[b as usize]));
    let np = NPROBE.min(kc);
    let mut probe = [0u32; MAX_CENTROIDS];
    for j in 0..np {
        *probe.get_unchecked_mut(j) = *order_slice.get_unchecked(j);
    }
    let probe_slice = probe.get_unchecked_mut(..np);
    // Probe in memory order for sequential access patterns.
    probe_slice.sort_unstable_by_key(|&c| *idx.starts.get_unchecked(c as usize));

    // 2. Approximate scan of probed clusters (int16 codes).
    let wide_cap = (out_heap.k * 4).max(WIDE_HEAP_CAP);
    let mut wide = WideHeap::new(wide_cap);
    if np > 0 {
        prefetch_cluster(idx, *probe_slice.get_unchecked(0));
    }
    for j in 0..np {
        let c = *probe_slice.get_unchecked(j);
        if j + 1 < np {
            prefetch_cluster(idx, *probe_slice.get_unchecked(j + 1));
        }
        let s = *idx.starts.get_unchecked(c as usize) as usize;
        let e = *idx.starts.get_unchecked(c as usize + 1) as usize;
        if e > s {
            scan_block_q16(
                qp,
                idx.qdata.as_ptr().add(s * DIM),
                idx.qparams.as_ptr().add(s * 2),
                s,
                e - s,
                &mut wide,
            );
        }
    }

    // 3. Exact re-rank of wide candidates.
    let dp = idx.data.as_ptr();
    for t in 0..wide.n {
        let pos = *wide.pos.get_unchecked(t) as usize;
        let exact = dist_one(qp, dp.add(pos * DIM));
        out_heap.insert(exact, *idx.ids.get_unchecked(pos));
    }
}

// ---------------------------------------------------------------------------
// Index building (hierarchical k-means + exact assignment + counting sort)
// ---------------------------------------------------------------------------

fn kmeans(pts: &[f32], n: usize, k: usize, iters: usize) -> Vec<f32> {
    let k = k.min(n).max(1);
    let mut cents = Vec::with_capacity(k * DIM);
    for i in 0..k {
        let off = ((i as u64 * n as u64 / k as u64) as usize) * DIM;
        cents.extend_from_slice(&pts[off..off + DIM]);
    }
    let chunk_pts = 4096usize;
    // Pass raw pointer into rayon closures as usize (Send + Sync, Copy capture).
    let cp = cents.as_ptr() as usize;
    for _it in 0..iters {
        let parts: Vec<(Vec<f32>, Vec<u32>)> = pts
            .par_chunks(chunk_pts * DIM)
            .map(|ch| {
                let cents_ptr = cp as *const f32;
                let m = ch.len() / DIM;
                let mut sums = vec![0f32; k * DIM];
                let mut counts = vec![0u32; k];
                for i in 0..m {
                    let p = &ch[i * DIM..i * DIM + DIM];
                    let c = unsafe { nearest_of(p.as_ptr(), cents_ptr, k) } as usize;
                    counts[c] += 1;
                    let s = &mut sums[c * DIM..c * DIM + DIM];
                    for t in 0..DIM {
                        s[t] += p[t];
                    }
                }
                (sums, counts)
            })
            .collect();
        let mut sums = vec![0f32; k * DIM];
        let mut counts = vec![0u32; k];
        for (s, c) in &parts {
            for t in 0..k * DIM {
                sums[t] += s[t];
            }
            for j in 0..k {
                counts[j] += c[j];
            }
        }
        for j in 0..k {
            if counts[j] > 0 {
                let inv = 1.0 / counts[j] as f32;
                for t in 0..DIM {
                    cents[j * DIM + t] = sums[j * DIM + t] * inv;
                }
            }
        }
    }
    cents
}

/// Quantize f32 rows to per-vector min/scale + u16 codes.
/// Scalar and deliberately simple: runs once at build time (not on the query path).
fn quantize(data: &[f32]) -> (Vec<u16>, Vec<f32>) {
    let n = data.len() / DIM;
    let mut codes = vec![0u16; n * DIM];
    let mut params = vec![0f32; n * 2];
    let cp = codes.as_mut_ptr() as usize;
    let pp = params.as_mut_ptr() as usize;
    let dp = data.as_ptr() as usize;
    (0..n).into_par_iter().for_each(|v| {
        unsafe {
            let src = dp as *const f32;
            let base = v * DIM;
            let mut mn = *src.add(base);
            let mut mx = mn;
            for d in 1..DIM {
                let x = *src.add(base + d);
                if x < mn {
                    mn = x;
                }
                if x > mx {
                    mx = x;
                }
            }
            let range = mx - mn;
            let scale = if range > 0.0 { range / 65534.0 } else { 1.0 };
            let inv = if range > 0.0 { 65534.0 / range } else { 0.0 };
            let pm = pp as *mut f32;
            *pm.add(2 * v) = mn;
            *pm.add(2 * v + 1) = scale;
            let cd = cp as *mut u16;
            for d in 0..DIM {
                let t = (*src.add(base + d) - mn) * inv;
                *cd.add(base + d) = t.round().clamp(0.0, 65535.0) as u16;
            }
        }
    });
    (codes, params)
}

fn build_index(ids: Vec<u64>, data: Vec<f32>) -> Index {
    let n = ids.len();

    // 1. Subsample for training (uniform stride).
    let s_target = TRAIN_SAMPLE.min(n);
    let step = (n / s_target).max(1);
    let mut sample = Vec::with_capacity(s_target * DIM);
    for i in 0..s_target {
        let off = (i * step) * DIM;
        sample.extend_from_slice(&data[off..off + DIM]);
    }
    let s = sample.len() / DIM;

    // 2. Level-1 k-means on the sample.
    let cents1 = kmeans(&sample, s, K_TOP, IT_TOP);
    let c1p = cents1.as_ptr() as usize;
    let assign1: Vec<u32> = sample
        .par_chunks(CHUNK_POINTS * DIM)
        .map(|ch| {
            let cents_ptr = c1p as *const f32;
            let m = ch.len() / DIM;
            let mut out = Vec::with_capacity(m);
            for i in 0..m {
                out.push(unsafe { nearest_of(ch.as_ptr().add(i * DIM), cents_ptr, K_TOP) });
            }
            out
        })
        .collect::<Vec<_>>()
        .concat();

    // 3. Level-2 k-means within each level-1 cluster.
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); K_TOP];
    for (i, &c) in assign1.iter().enumerate() {
        members[c as usize].push(i as u32);
    }
    let sub: Vec<Vec<f32>> = (0..K_TOP)
        .into_par_iter()
        .map(|j| {
            let mj = &members[j];
            if mj.is_empty() {
                return Vec::new();
            }
            let m = mj.len();
            let mut buf = Vec::with_capacity(m * DIM);
            for &idx in mj {
                let off = idx as usize * DIM;
                buf.extend_from_slice(&sample[off..off + DIM]);
            }
            kmeans(&buf, m, K_SUB.min(m), IT_SUB)
        })
        .collect();
    let mut centroids: Vec<f32> = Vec::with_capacity(K_TOP * K_SUB * DIM);
    for c in &sub {
        centroids.extend_from_slice(c);
    }
    let kc = centroids.len() / DIM;
    assert!(kc <= MAX_CENTROIDS, "too many centroids: {}", kc);

    // 4. Exact assignment of every vector to its nearest centroid.
    let centp = centroids.as_ptr() as usize;
    let assign: Vec<u32> = data
        .par_chunks(CHUNK_POINTS * DIM)
        .map(|ch| {
            let cents_ptr = centp as *const f32;
            let m = ch.len() / DIM;
            let mut out = Vec::with_capacity(m);
            for i in 0..m {
                out.push(unsafe { nearest_of(ch.as_ptr().add(i * DIM), cents_ptr, kc) });
            }
            out
        })
        .collect::<Vec<_>>()
        .concat();

    // 5. Counting sort into contiguous cluster blocks.
    let mut counts = vec![0usize; kc];
    for &c in &assign {
        counts[c as usize] += 1;
    }
    let mut starts = Vec::with_capacity(kc + 1);
    starts.push(0u32);
    let mut acc = 0u32;
    for c in &counts {
        acc += *c as u32;
        starts.push(acc);
    }
    let cursors: Vec<AtomicU32> = starts[..kc].iter().map(|&x| AtomicU32::new(x)).collect();
    let mut out_ids: Vec<u64> = vec![0; n];
    let mut out_data: Vec<f32> = vec![0.0; n * DIM];
    let idp = out_ids.as_mut_ptr() as usize;
    let dp = out_data.as_mut_ptr() as usize;
    let idsrc = ids.as_ptr() as usize;
    let dsrc = data.as_ptr() as usize;
    assign.par_chunks(CHUNK_POINTS).enumerate().for_each(|(ci, ch)| {
        let idp = idp as *mut u64;
        let dp = dp as *mut f32;
        let idsrc = idsrc as *const u64;
        let dsrc = dsrc as *const f32;
        let base = ci * CHUNK_POINTS;
        for (t, &c) in ch.iter().enumerate() {
            let gi = base + t;
            let pos = cursors[c as usize].fetch_add(1, Ordering::Relaxed) as usize;
            unsafe {
                idp.add(pos).write(*idsrc.add(gi));
                std::ptr::copy_nonoverlapping(dsrc.add(gi * DIM), dp.add(pos * DIM), DIM);
            }
        }
    });

    // 6. int16-quantized copy for fast approximate scans.
    let (qdata, qparams) = quantize(&out_data);

    Index {
        centroids,
        starts,
        ids: out_ids,
        data: out_data,
        qdata,
        qparams,
        n,
        kc,
    }
}
