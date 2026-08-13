use crate::api::*;
use crate::distance::l2_sq;
use rayon::prelude::*;
use std::sync::{Arc, RwLock};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

const DIM: usize = 128;
const NLIST: usize = 8192;
const NPROBE: usize = 76;
const NSUPER: usize = 128;
const SUPER_PROBE: usize = 10; // supers probed during build-time assignment
const QSUPER: usize = 20; // supers probed at query time
const KMEANS_ITERS: usize = 6;
const TRAIN_SIZE: usize = 120_000;
const MIN_INDEX_SIZE: usize = 20_000;

struct Store {
    ids: Vec<u64>,
    data: Vec<f32>, // n * DIM
}

struct Ivf {
    offsets: Vec<u32>, // NLIST + 1 (in vectors)
    ids: Vec<u64>,     // grouped by cluster
    data: Vec<f32>,    // grouped by cluster, n * DIM (for rerank)
    codes: Vec<i8>,    // grouped by cluster, n * DIM (SQ8, shifted by -128)
    norms: Vec<i32>,   // per point: sum of (unshifted u8 code)^2
    // Quantized centroids for fast probe selection:
    cent_codes: Vec<i8>, // NLIST * DIM (shifted by -128)
    cent_norms: Vec<i32>,
    qmin: f32,
    qscale: f32, // code = (v - qmin) * qscale
    // Query-time coarse level:
    sup_cents: Vec<f32>,   // NSUPER * DIM
    sup_offsets: Vec<u32>, // NSUPER + 1
    sup_members: Vec<u32>, // centroid ids grouped by super
    has_vnni: bool,
}

pub struct VectorDB {
    store: RwLock<Store>,
    index: RwLock<Option<Arc<Ivf>>>,
}

#[inline(always)]
fn dist128(a: &[f32], b: &[f32]) -> f32 {
    l2_sq(a, b)
}

/// Dot product of a u8 query code (128 bytes) with an i8 point code (128
/// bytes, values shifted by -128), using AVX512-VNNI.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vnni", enable = "avx512f", enable = "avx512bw")]
unsafe fn dot_u8i8_128(q: *const u8, b: *const i8) -> i32 {
    let q0 = _mm512_loadu_si512(q as *const __m512i);
    let q1 = _mm512_loadu_si512(q.add(64) as *const __m512i);
    let b0 = _mm512_loadu_si512(b as *const __m512i);
    let b1 = _mm512_loadu_si512(b.add(64) as *const __m512i);
    let acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q0, b0);
    let acc = _mm512_dpbusd_epi32(acc, q1, b1);
    _mm512_reduce_add_epi32(acc)
}

/// Four dot products at once (points at b, b+128, b+256, b+384).
/// Returns the 4 sums. Amortizes horizontal reduction cost.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vnni", enable = "avx512f", enable = "avx512bw")]
unsafe fn dot_u8i8_128_x4(q: *const u8, b: *const i8, out: *mut i32) {
    let q0 = _mm512_loadu_si512(q as *const __m512i);
    let q1 = _mm512_loadu_si512(q.add(64) as *const __m512i);

    let mut acc0 = _mm512_dpbusd_epi32(
        _mm512_setzero_si512(),
        q0,
        _mm512_loadu_si512(b as *const __m512i),
    );
    acc0 = _mm512_dpbusd_epi32(acc0, q1, _mm512_loadu_si512(b.add(64) as *const __m512i));
    let mut acc1 = _mm512_dpbusd_epi32(
        _mm512_setzero_si512(),
        q0,
        _mm512_loadu_si512(b.add(128) as *const __m512i),
    );
    acc1 = _mm512_dpbusd_epi32(acc1, q1, _mm512_loadu_si512(b.add(192) as *const __m512i));
    let mut acc2 = _mm512_dpbusd_epi32(
        _mm512_setzero_si512(),
        q0,
        _mm512_loadu_si512(b.add(256) as *const __m512i),
    );
    acc2 = _mm512_dpbusd_epi32(acc2, q1, _mm512_loadu_si512(b.add(320) as *const __m512i));
    let mut acc3 = _mm512_dpbusd_epi32(
        _mm512_setzero_si512(),
        q0,
        _mm512_loadu_si512(b.add(384) as *const __m512i),
    );
    acc3 = _mm512_dpbusd_epi32(acc3, q1, _mm512_loadu_si512(b.add(448) as *const __m512i));

    *out = _mm512_reduce_add_epi32(acc0);
    *out.add(1) = _mm512_reduce_add_epi32(acc1);
    *out.add(2) = _mm512_reduce_add_epi32(acc2);
    *out.add(3) = _mm512_reduce_add_epi32(acc3);
}

#[inline]
fn dot_u8i8_fallback(q: &[u8; DIM], b: &[i8]) -> i32 {
    let mut s = 0i32;
    for j in 0..DIM {
        s += q[j] as i32 * b[j] as i32;
    }
    s
}

/// Max-heap based top-k accumulator (keeps k smallest keys).
struct TopK {
    k: usize,
    heap: Vec<(f32, u64)>, // max-heap by key
}

impl TopK {
    fn new(k: usize) -> Self {
        TopK {
            k,
            heap: Vec::with_capacity(k + 1),
        }
    }

    #[inline(always)]
    fn worst(&self) -> f32 {
        if self.heap.len() < self.k {
            f32::INFINITY
        } else {
            self.heap[0].0
        }
    }

    #[inline]
    fn push(&mut self, d: f32, id: u64) {
        if self.heap.len() < self.k {
            self.heap.push((d, id));
            let mut i = self.heap.len() - 1;
            while i > 0 {
                let p = (i - 1) / 2;
                if self.heap[p].0 < self.heap[i].0 {
                    self.heap.swap(p, i);
                    i = p;
                } else {
                    break;
                }
            }
        } else if d < self.heap[0].0 {
            self.heap[0] = (d, id);
            let mut i = 0usize;
            let n = self.heap.len();
            loop {
                let l = 2 * i + 1;
                let r = 2 * i + 2;
                let mut m = i;
                if l < n && self.heap[l].0 > self.heap[m].0 {
                    m = l;
                }
                if r < n && self.heap[r].0 > self.heap[m].0 {
                    m = r;
                }
                if m == i {
                    break;
                }
                self.heap.swap(i, m);
                i = m;
            }
        }
    }

    fn into_vec(self) -> Vec<(f32, u64)> {
        self.heap
    }

    fn into_sorted_results(self) -> Vec<SearchResult> {
        let mut v = self.heap;
        v.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        v.into_iter()
            .map(|(d, id)| SearchResult {
                id,
                distance: (d as f64).sqrt(),
            })
            .collect()
    }
}

impl VectorDB {
    pub fn new() -> Self {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(4).build_global();
        VectorDB {
            store: RwLock::new(Store {
                ids: Vec::new(),
                data: Vec::new(),
            }),
            index: RwLock::new(None),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        {
            let mut s = self.store.write().unwrap();
            push_vec(&mut s, id, &vector);
        }
        *self.index.write().unwrap() = None;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let n = vectors.len();
        {
            let mut s = self.store.write().unwrap();
            s.ids.reserve(n);
            s.data.reserve(n * DIM);
            for (id, v) in &vectors {
                push_vec(&mut s, *id, v);
            }
        }
        *self.index.write().unwrap() = None;
        n
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let k = top_k as usize;
        if k == 0 {
            return Vec::new();
        }
        if vector.len() == DIM {
            if let Some(ivf) = self.get_index() {
                return ivf.search(vector, k);
            }
        }
        // Fallback: brute force over the store.
        let s = self.store.read().unwrap();
        let n = s.ids.len();
        let mut tk = TopK::new(k);
        for i in 0..n {
            let row = &s.data[i * DIM..(i + 1) * DIM];
            let d = if vector.len() == DIM {
                dist128(vector, row)
            } else {
                let m = vector.len().min(DIM);
                l2_sq(&vector[..m], &row[..m])
            };
            tk.push(d, s.ids[i]);
        }
        tk.into_sorted_results()
    }

    fn get_index(&self) -> Option<Arc<Ivf>> {
        {
            let g = self.index.read().unwrap();
            if let Some(i) = &*g {
                return Some(i.clone());
            }
        }
        let mut g = self.index.write().unwrap();
        if let Some(i) = &*g {
            return Some(i.clone());
        }
        let s = self.store.read().unwrap();
        if s.ids.len() < MIN_INDEX_SIZE {
            return None;
        }
        let ivf = Arc::new(build_ivf(&s));
        *g = Some(ivf.clone());
        Some(ivf)
    }
}

fn push_vec(s: &mut Store, id: u64, v: &[f32]) {
    s.ids.push(id);
    if v.len() == DIM {
        s.data.extend_from_slice(v);
    } else {
        let m = v.len().min(DIM);
        s.data.extend_from_slice(&v[..m]);
        s.data.extend(std::iter::repeat(0.0f32).take(DIM - m));
    }
}

/// Exact nearest centroid among a flat array of centroids.
#[inline]
fn nearest_flat(centroids: &[f32], v: &[f32]) -> (usize, f32) {
    let mut best = 0usize;
    let mut best_d = f32::INFINITY;
    let nc = centroids.len() / DIM;
    for c in 0..nc {
        let d = dist128(v, &centroids[c * DIM..(c + 1) * DIM]);
        if d < best_d {
            best_d = d;
            best = c;
        }
    }
    (best, best_d)
}

/// Coarse level over centroids for fast approximate assignment.
struct Supers {
    cents: Vec<f32>,        // NSUPER * DIM
    members: Vec<Vec<u32>>, // per super: list of centroid indices
}

fn build_supers(centroids: &[f32]) -> Supers {
    let nc = centroids.len() / DIM;
    let mut sc = vec![0.0f32; NSUPER * DIM];
    for s in 0..NSUPER {
        let ci = s * nc / NSUPER;
        sc[s * DIM..(s + 1) * DIM].copy_from_slice(&centroids[ci * DIM..(ci + 1) * DIM]);
    }
    let mut assign = vec![0u32; nc];
    for _ in 0..5 {
        assign.par_iter_mut().enumerate().for_each(|(c, a)| {
            *a = nearest_flat(&sc, &centroids[c * DIM..(c + 1) * DIM]).0 as u32;
        });
        let mut sums = vec![0.0f64; NSUPER * DIM];
        let mut counts = vec![0u32; NSUPER];
        for c in 0..nc {
            let s = assign[c] as usize;
            counts[s] += 1;
            for j in 0..DIM {
                sums[s * DIM + j] += centroids[c * DIM + j] as f64;
            }
        }
        for s in 0..NSUPER {
            if counts[s] > 0 {
                let inv = 1.0 / counts[s] as f64;
                for j in 0..DIM {
                    sc[s * DIM + j] = (sums[s * DIM + j] * inv) as f32;
                }
            }
        }
    }
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); NSUPER];
    for c in 0..nc {
        members[assign[c] as usize].push(c as u32);
    }
    Supers { cents: sc, members }
}

/// Approximate nearest centroid: probe the SUPER_PROBE nearest supers.
#[inline]
fn pruned_nearest(sup: &Supers, centroids: &[f32], v: &[f32]) -> usize {
    let mut sd: Vec<(f32, u32)> = Vec::with_capacity(NSUPER);
    for s in 0..NSUPER {
        sd.push((dist128(v, &sup.cents[s * DIM..(s + 1) * DIM]), s as u32));
    }
    let np = SUPER_PROBE.min(NSUPER);
    sd.select_nth_unstable_by(np - 1, |a, b| a.0.total_cmp(&b.0));
    let mut best = 0usize;
    let mut best_d = f32::INFINITY;
    for &(_, s) in &sd[..np] {
        for &c in &sup.members[s as usize] {
            let c = c as usize;
            let d = dist128(v, &centroids[c * DIM..(c + 1) * DIM]);
            if d < best_d {
                best_d = d;
                best = c;
            }
        }
    }
    best
}

fn quantize_i8(data: &[f32], vmin: f32, qscale: f32) -> (Vec<i8>, Vec<i32>) {
    let codes: Vec<i8> = data
        .par_chunks(DIM * 1024)
        .flat_map_iter(|chunk| {
            chunk
                .iter()
                .map(|&x| {
                    let u = (((x - vmin) * qscale) + 0.5).clamp(0.0, 255.0) as u8;
                    (u as i32 - 128) as i8
                })
                .collect::<Vec<i8>>()
        })
        .collect();
    let norms: Vec<i32> = codes
        .par_chunks(DIM)
        .map(|row| {
            let mut acc = 0i32;
            for &b in row {
                let u = b as i32 + 128;
                acc += u * u;
            }
            acc
        })
        .collect();
    (codes, norms)
}

fn build_ivf(s: &Store) -> Ivf {
    let n = s.ids.len();

    // --- Sample training set ---
    let step = (n / TRAIN_SIZE).max(1);
    let train_idx: Vec<usize> = (0..n).step_by(step).take(TRAIN_SIZE).collect();
    let ntrain = train_idx.len();

    // --- Init centroids: evenly spaced training points ---
    let mut centroids = vec![0.0f32; NLIST * DIM];
    for c in 0..NLIST {
        let ti = train_idx[c * ntrain / NLIST];
        centroids[c * DIM..(c + 1) * DIM]
            .copy_from_slice(&s.data[ti * DIM..(ti + 1) * DIM]);
    }

    // --- Lloyd iterations with pruned assignment ---
    for _ in 0..KMEANS_ITERS {
        let sup = build_supers(&centroids);
        let (sums, counts) = train_idx
            .par_chunks(2048)
            .map(|chunk| {
                let mut sums = vec![0.0f32; NLIST * DIM];
                let mut counts = vec![0u32; NLIST];
                for &ti in chunk {
                    let v = &s.data[ti * DIM..(ti + 1) * DIM];
                    let c = pruned_nearest(&sup, &centroids, v);
                    counts[c] += 1;
                    let cs = &mut sums[c * DIM..(c + 1) * DIM];
                    for j in 0..DIM {
                        cs[j] += v[j];
                    }
                }
                (sums, counts)
            })
            .reduce(
                || (vec![0.0f32; NLIST * DIM], vec![0u32; NLIST]),
                |(mut s1, mut c1), (s2, c2)| {
                    for i in 0..s1.len() {
                        s1[i] += s2[i];
                    }
                    for i in 0..c1.len() {
                        c1[i] += c2[i];
                    }
                    (s1, c1)
                },
            );
        let mut reseed = 1usize;
        for c in 0..NLIST {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                for j in 0..DIM {
                    centroids[c * DIM + j] = sums[c * DIM + j] * inv;
                }
            } else {
                let ti = train_idx[(reseed * 7919) % ntrain];
                reseed += 1;
                centroids[c * DIM..(c + 1) * DIM]
                    .copy_from_slice(&s.data[ti * DIM..(ti + 1) * DIM]);
            }
        }
    }

    // --- Assign all points (pruned) ---
    let sup = build_supers(&centroids);
    let assign: Vec<u32> = (0..n)
        .into_par_iter()
        .map(|i| pruned_nearest(&sup, &centroids, &s.data[i * DIM..(i + 1) * DIM]) as u32)
        .collect();

    // --- Counting sort into grouped layout ---
    let mut counts = vec![0u32; NLIST];
    for &a in &assign {
        counts[a as usize] += 1;
    }
    let mut offsets = vec![0u32; NLIST + 1];
    for c in 0..NLIST {
        offsets[c + 1] = offsets[c] + counts[c];
    }
    let mut cursor: Vec<u32> = offsets[..NLIST].to_vec();
    let mut ids = vec![0u64; n];
    let mut data = vec![0.0f32; n * DIM];
    for i in 0..n {
        let c = assign[i] as usize;
        let pos = cursor[c] as usize;
        cursor[c] += 1;
        ids[pos] = s.ids[i];
        data[pos * DIM..(pos + 1) * DIM].copy_from_slice(&s.data[i * DIM..(i + 1) * DIM]);
    }

    // --- SQ8 quantization (uniform global min/max), stored shifted to i8 ---
    let mut vmin = f32::INFINITY;
    let mut vmax = f32::NEG_INFINITY;
    for &x in data.iter() {
        if x < vmin {
            vmin = x;
        }
        if x > vmax {
            vmax = x;
        }
    }
    let range = (vmax - vmin).max(1e-9);
    let qscale = 255.0 / range;
    let (codes, norms) = quantize_i8(&data, vmin, qscale);
    let (cent_codes, cent_norms) = quantize_i8(&centroids, vmin, qscale);

    // --- Flatten super membership for query-time coarse search ---
    let mut sup_offsets = vec![0u32; NSUPER + 1];
    for s2 in 0..NSUPER {
        sup_offsets[s2 + 1] = sup_offsets[s2] + sup.members[s2].len() as u32;
    }
    let mut sup_members = Vec::with_capacity(NLIST);
    for s2 in 0..NSUPER {
        sup_members.extend_from_slice(&sup.members[s2]);
    }

    let has_vnni = {
        #[cfg(target_arch = "x86_64")]
        {
            is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512bw")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };

    Ivf {
        offsets,
        ids,
        data,
        codes,
        norms,
        cent_codes,
        cent_norms,
        qmin: vmin,
        qscale,
        sup_cents: sup.cents,
        sup_offsets,
        sup_members,
        has_vnni,
    }
}

impl Ivf {
    fn search(&self, q: &[f32], k: usize) -> Vec<SearchResult> {
        // --- Quantize query (u8) ---
        let mut qc = [0u8; DIM];
        for j in 0..DIM {
            qc[j] = (((q[j] - self.qmin) * self.qscale) + 0.5).clamp(0.0, 255.0) as u8;
        }

        // --- Coarse level: pick QSUPER nearest supers (f32; only NSUPER) ---
        let mut sd: [(f32, u32); NSUPER] = [(0.0, 0); NSUPER];
        for s in 0..NSUPER {
            sd[s] = (
                dist128(q, &self.sup_cents[s * DIM..(s + 1) * DIM]),
                s as u32,
            );
        }
        let qs = QSUPER.min(NSUPER);
        sd.select_nth_unstable_by(qs - 1, |a, b| a.0.total_cmp(&b.0));

        // --- Score member centroids of chosen supers via SQ8/VNNI ---
        let mut cd: Vec<(f32, u32)> = Vec::with_capacity(NLIST / 4);
        let cc_ptr = self.cent_codes.as_ptr();
        for &(_, s) in &sd[..qs] {
            let start = self.sup_offsets[s as usize] as usize;
            let end = self.sup_offsets[s as usize + 1] as usize;
            if self.has_vnni {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    for &c in &self.sup_members[start..end] {
                        let ci = c as usize;
                        let dot = dot_u8i8_128(qc.as_ptr(), cc_ptr.add(ci * DIM));
                        let score = (self.cent_norms[ci] - 2 * dot) as f32;
                        cd.push((score, c));
                    }
                }
            } else {
                for &c in &self.sup_members[start..end] {
                    let ci = c as usize;
                    let dot =
                        dot_u8i8_fallback(&qc, &self.cent_codes[ci * DIM..(ci + 1) * DIM]);
                    let score = (self.cent_norms[ci] - 2 * dot) as f32;
                    cd.push((score, c));
                }
            }
        }
        let nprobe = NPROBE.min(cd.len());
        if nprobe < cd.len() {
            cd.select_nth_unstable_by(nprobe - 1, |a, b| a.0.total_cmp(&b.0));
        }

        // --- Candidate scan on SQ8 codes (4-wide VNNI) ---
        // score = ||b||^2 - 2*dot(q, b); same ranking as quantized L2^2
        // (per-query constant dropped).
        let ncand = (4 * k).max(40);
        let mut cand = TopK::new(ncand);
        let codes_ptr = self.codes.as_ptr();
        let norms = &self.norms[..];
        for &(_, c) in &cd[..nprobe] {
            let start = self.offsets[c as usize] as usize;
            let end = self.offsets[c as usize + 1] as usize;
            if self.has_vnni {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    let mut i = start;
                    let mut dots = [0i32; 4];
                    while i + 4 <= end {
                        if i + 8 < end {
                            _mm_prefetch(
                                codes_ptr.add((i + 8) * DIM) as *const i8,
                                _MM_HINT_T0,
                            );
                            _mm_prefetch(
                                codes_ptr.add((i + 8) * DIM + 256) as *const i8,
                                _MM_HINT_T0,
                            );
                        }
                        dot_u8i8_128_x4(qc.as_ptr(), codes_ptr.add(i * DIM), dots.as_mut_ptr());
                        let w = cand.worst();
                        for j in 0..4 {
                            let score = (*norms.get_unchecked(i + j) - 2 * dots[j]) as f32;
                            if score < w {
                                cand.push(score, (i + j) as u64);
                            }
                        }
                        i += 4;
                    }
                    while i < end {
                        let dot = dot_u8i8_128(qc.as_ptr(), codes_ptr.add(i * DIM));
                        let score = (*norms.get_unchecked(i) - 2 * dot) as f32;
                        if score < cand.worst() {
                            cand.push(score, i as u64);
                        }
                        i += 1;
                    }
                }
            } else {
                for i in start..end {
                    let dot = dot_u8i8_fallback(&qc, &self.codes[i * DIM..(i + 1) * DIM]);
                    let score = (norms[i] - 2 * dot) as f32;
                    if score < cand.worst() {
                        cand.push(score, i as u64);
                    }
                }
            }
        }

        // --- Rerank candidates with exact f32 distances ---
        let mut tk = TopK::new(k);
        for (_, idx) in cand.into_vec() {
            let i = idx as usize;
            let d = dist128(q, &self.data[i * DIM..(i + 1) * DIM]);
            tk.push(d, self.ids[i]);
        }
        tk.into_sorted_results()
    }
}
