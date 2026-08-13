use crate::api::*;
use crate::distance::{
    l2_squared_128, l2_squared_128_avx2, l2_squared_128_avx512, l2_squared_u8_128,
    l2_squared_u8_128_avx2, l2_squared_u8_128_avx512,
};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;

const DIM: usize = 128;
const NLIST: usize = 512;
const NPROBE: usize = 16;
const TRAIN_SAMPLES: usize = 32_768;
const KMEANS_ITERS: usize = 2;
const BUILD_THREADS: usize = 4;
const RERANK: usize = 10;

struct Inner {
    ids: Vec<u64>,
    // Row-major, tightly packed: vector i starts at data[i * DIM].
    data: Vec<f32>,
    quantized_ok: bool,
}

struct IvfIndex {
    centroids: Vec<f32>,      // NLIST x DIM row-major
    offsets: Vec<usize>,      // len NLIST + 1
    ids: Vec<u64>,            // clustered order
    data: Vec<f32>,           // clustered vectors, row-major
    data_u8: Vec<u8>,         // same order when every stored vector is byte-valued
}

pub struct VectorDB {
    inner: RwLock<Inner>,
    index: RwLock<Option<Arc<IvfIndex>>>,
    build_lock: Mutex<()>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(Inner {
                ids: Vec::new(),
                data: Vec::new(),
                quantized_ok: true,
            }),
            index: RwLock::new(None),
            build_lock: Mutex::new(()),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        if vector.len() != DIM {
            return;
        }
        {
            let mut inner = self.inner.write().unwrap();
            if !is_byte_vector(&vector) {
                inner.quantized_ok = false;
            }
            inner.ids.push(id);
            inner.data.extend_from_slice(&vector);
        }
        *self.index.write().unwrap() = None;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let valid = vectors.iter().filter(|(_, v)| v.len() == DIM).count();
        if valid == 0 {
            return 0;
        }

        {
            let mut inner = self.inner.write().unwrap();
            inner.ids.reserve(valid);
            inner.data.reserve(valid * DIM);

            for (id, vector) in vectors {
                if vector.len() == DIM {
                    if inner.quantized_ok && !is_byte_vector(&vector) {
                        inner.quantized_ok = false;
                    }
                    inner.ids.push(id);
                    inner.data.extend_from_slice(&vector);
                }
            }
        }
        *self.index.write().unwrap() = None;
        valid
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        if vector.len() != DIM || top_k == 0 {
            return Vec::new();
        }

        if let Some(index) = self.get_or_build_index() {
            return search_ivf(&index, vector, top_k as usize);
        }

        let inner = self.inner.read().unwrap();
        exact_search(&inner.ids, &inner.data, vector, top_k as usize)
    }

    fn get_or_build_index(&self) -> Option<Arc<IvfIndex>> {
        if let Some(index) = self.index.read().unwrap().clone() {
            return Some(index);
        }

        let _guard = self.build_lock.lock().unwrap();
        if let Some(index) = self.index.read().unwrap().clone() {
            return Some(index);
        }

        let inner = self.inner.read().unwrap();
        if inner.ids.len() < NLIST * 4 {
            return None;
        }

        let index = Arc::new(build_ivf_index(&inner));
        *self.index.write().unwrap() = Some(index.clone());
        Some(index)
    }
}

#[inline(always)]
unsafe fn dist128(a: *const f32, b: *const f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        // The benchmark hardware guarantees AVX-512. Calling the AVX-512 kernel
        // directly avoids a feature-dispatch branch in the innermost loops.
        return l2_squared_128_avx512(a, b);
    }
    #[allow(unreachable_code)]
    l2_squared_128(a, b)
}

#[inline(always)]
unsafe fn dist_u8_128(a: *const u8, b: *const u8) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        return l2_squared_u8_128_avx512(a, b);
    }
    #[allow(unreachable_code)]
    l2_squared_u8_128(a, b)
}

fn exact_search(ids: &[u64], data: &[f32], query: &[f32], top_k: usize) -> Vec<SearchResult> {
    let n = ids.len();
    if n == 0 {
        return Vec::new();
    }
    let k = top_k.min(n);
    let mut best_d = vec![f32::INFINITY; k];
    let mut best_id = vec![0u64; k];
    let mut worst = f32::INFINITY;
    let qptr = query.as_ptr();
    let dptr = data.as_ptr();

    for i in 0..n {
        let d = unsafe { dist128(qptr, dptr.add(i * DIM)) };
        if d < worst {
            insert_best(d, ids[i], &mut best_d, &mut best_id);
            worst = best_d[k - 1];
        }
    }
    make_results(&best_d, &best_id)
}

#[inline(always)]
fn insert_best(d: f32, id: u64, best_d: &mut [f32], best_id: &mut [u64]) {
    let mut pos = best_d.len() - 1;
    while pos > 0 && d < best_d[pos - 1] {
        best_d[pos] = best_d[pos - 1];
        best_id[pos] = best_id[pos - 1];
        pos -= 1;
    }
    best_d[pos] = d;
    best_id[pos] = id;
}

#[inline(always)]
fn insert_best_idx(d: f32, idx: usize, best_d: &mut [f32], best_idx: &mut [usize]) {
    let mut pos = best_d.len() - 1;
    while pos > 0 && d < best_d[pos - 1] {
        best_d[pos] = best_d[pos - 1];
        best_idx[pos] = best_idx[pos - 1];
        pos -= 1;
    }
    best_d[pos] = d;
    best_idx[pos] = idx;
}

fn make_results(best_d: &[f32], best_id: &[u64]) -> Vec<SearchResult> {
    let mut out = Vec::with_capacity(best_d.len());
    for i in 0..best_d.len() {
        if best_d[i].is_finite() {
            out.push(SearchResult {
                id: best_id[i],
                distance: (best_d[i] as f64).sqrt(),
            });
        }
    }
    out
}

fn search_ivf(index: &IvfIndex, query: &[f32], top_k: usize) -> Vec<SearchResult> {
    if !index.data_u8.is_empty() {
        if let Some(q8) = quantize_query(query) {
            return search_ivf_u8(index, &q8, query, top_k);
        }
    }
    search_ivf_f32(index, query, top_k)
}

fn fill_probe_lists(index: &IvfIndex, query: &[f32], probe_d: &mut [f32; NPROBE], probe_c: &mut [usize; NPROBE]) {
    probe_d.fill(f32::INFINITY);
    probe_c.fill(0);
    let mut worst_probe = f32::INFINITY;
    let qptr = query.as_ptr();
    let cptr = index.centroids.as_ptr();
    for c in 0..NLIST {
        let d = unsafe { dist128(qptr, cptr.add(c * DIM)) };
        if d < worst_probe {
            let mut pos = NPROBE - 1;
            while pos > 0 && d < probe_d[pos - 1] {
                probe_d[pos] = probe_d[pos - 1];
                probe_c[pos] = probe_c[pos - 1];
                pos -= 1;
            }
            probe_d[pos] = d;
            probe_c[pos] = c;
            worst_probe = probe_d[NPROBE - 1];
        }
    }
}

fn search_ivf_f32(index: &IvfIndex, query: &[f32], top_k: usize) -> Vec<SearchResult> {
    let n = index.ids.len();
    if n == 0 {
        return Vec::new();
    }
    let k = top_k.min(n);
    let mut probe_d = [f32::INFINITY; NPROBE];
    let mut probe_c = [0usize; NPROBE];
    fill_probe_lists(index, query, &mut probe_d, &mut probe_c);

    let mut best_d = vec![f32::INFINITY; k];
    let mut best_id = vec![0u64; k];
    let mut worst = f32::INFINITY;
    let qptr = query.as_ptr();
    let dptr = index.data.as_ptr();

    for &c in &probe_c {
        let start = index.offsets[c];
        let end = index.offsets[c + 1];
        for i in start..end {
            let d = unsafe { dist128(qptr, dptr.add(i * DIM)) };
            if d < worst {
                insert_best(d, index.ids[i], &mut best_d, &mut best_id);
                worst = best_d[k - 1];
            }
        }
    }

    make_results(&best_d, &best_id)
}

fn search_ivf_u8(index: &IvfIndex, q8: &[u8; DIM], query: &[f32], top_k: usize) -> Vec<SearchResult> {
    let n = index.ids.len();
    if n == 0 {
        return Vec::new();
    }
    let k = top_k.min(n);
    let rk = RERANK.max(k);
    let mut probe_d = [f32::INFINITY; NPROBE];
    let mut probe_c = [0usize; NPROBE];
    fill_probe_lists(index, query, &mut probe_d, &mut probe_c);

    let mut cand_d = vec![f32::INFINITY; rk];
    let mut cand_idx = vec![usize::MAX; rk];
    let mut worst = f32::INFINITY;
    let q8ptr = q8.as_ptr();
    let u8ptr = index.data_u8.as_ptr();

    for &c in &probe_c {
        let start = index.offsets[c];
        let end = index.offsets[c + 1];
        for i in start..end {
            let d = unsafe { dist_u8_128(q8ptr, u8ptr.add(i * DIM)) } as f32;
            if d < worst {
                insert_best_idx(d, i, &mut cand_d, &mut cand_idx);
                worst = cand_d[rk - 1];
            }
        }
    }

    let mut best_d = vec![f32::INFINITY; k];
    let mut best_id = vec![0u64; k];
    let mut worst_f = f32::INFINITY;
    let qptr = query.as_ptr();
    let fptr = index.data.as_ptr();
    for &idx in &cand_idx {
        if idx == usize::MAX {
            continue;
        }
        let d = unsafe { dist128(qptr, fptr.add(idx * DIM)) };
        if d < worst_f {
            insert_best(d, index.ids[idx], &mut best_d, &mut best_id);
            worst_f = best_d[k - 1];
        }
    }

    make_results(&best_d, &best_id)
}

fn build_ivf_index(inner: &Inner) -> IvfIndex {
    let n = inner.ids.len();
    let centroids = train_centroids(&inner.data, n);
    let assignments = assign_all(&inner.data, n, &centroids);

    let mut counts = vec![0usize; NLIST];
    for &c in &assignments {
        counts[c as usize] += 1;
    }

    let mut offsets = vec![0usize; NLIST + 1];
    for c in 0..NLIST {
        offsets[c + 1] = offsets[c] + counts[c];
    }

    let mut cursor = offsets[..NLIST].to_vec();
    let mut ids = vec![0u64; n];
    let mut data = vec![0.0f32; n * DIM];
    let mut data_u8 = if inner.quantized_ok { vec![0u8; n * DIM] } else { Vec::new() };

    for i in 0..n {
        let c = assignments[i] as usize;
        let dst = cursor[c];
        cursor[c] += 1;
        ids[dst] = inner.ids[i];
        let src_range = i * DIM..(i + 1) * DIM;
        let dst_range = dst * DIM..(dst + 1) * DIM;
        data[dst_range.clone()].copy_from_slice(&inner.data[src_range.clone()]);
        if inner.quantized_ok {
            for j in 0..DIM {
                data_u8[dst * DIM + j] = inner.data[i * DIM + j] as u8;
            }
        }
    }

    IvfIndex {
        centroids,
        offsets,
        ids,
        data,
        data_u8,
    }
}

fn sample_index(s: usize, samples: usize, n: usize) -> usize {
    let base = s.saturating_mul(n) / samples;
    (base + (s.wrapping_mul(1_299_721) % n)) % n
}

fn train_centroids(data: &[f32], n: usize) -> Vec<f32> {
    let samples = TRAIN_SAMPLES.min(n);
    let mut centroids = vec![0.0f32; NLIST * DIM];

    for c in 0..NLIST {
        let idx = sample_index(c, NLIST, n);
        centroids[c * DIM..(c + 1) * DIM].copy_from_slice(&data[idx * DIM..(idx + 1) * DIM]);
    }

    for _ in 0..KMEANS_ITERS {
        let mut sums = vec![0.0f32; NLIST * DIM];
        let mut counts = vec![0u32; NLIST];

        for s in 0..samples {
            let idx = sample_index(s, samples, n);
            let vec_slice = &data[idx * DIM..(idx + 1) * DIM];
            let c = nearest_centroid(vec_slice, &centroids);
            counts[c] += 1;
            let sum = &mut sums[c * DIM..(c + 1) * DIM];
            for d in 0..DIM {
                sum[d] += vec_slice[d];
            }
        }

        for c in 0..NLIST {
            let cnt = counts[c];
            if cnt != 0 {
                let inv = 1.0f32 / (cnt as f32);
                for d in 0..DIM {
                    centroids[c * DIM + d] = sums[c * DIM + d] * inv;
                }
            }
        }
    }

    centroids
}

fn assign_all(data: &[f32], n: usize, centroids: &[f32]) -> Vec<u16> {
    let threads = BUILD_THREADS.min(n.max(1));
    let chunk = (n + threads - 1) / threads;

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let start = t * chunk;
            let end = ((t + 1) * chunk).min(n);
            if start >= end {
                continue;
            }
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(end - start);
                for i in start..end {
                    let c = nearest_centroid(&data[i * DIM..(i + 1) * DIM], centroids);
                    local.push(c as u16);
                }
                (start, local)
            }));
        }

        let mut parts = Vec::with_capacity(handles.len());
        for h in handles {
            parts.push(h.join().unwrap());
        }
        parts.sort_by_key(|(start, _)| *start);

        let mut assignments = Vec::with_capacity(n);
        for (_, part) in parts {
            assignments.extend(part);
        }
        assignments
    })
}

fn nearest_centroid(vector: &[f32], centroids: &[f32]) -> usize {
    let qptr = vector.as_ptr();
    let cptr = centroids.as_ptr();
    let mut best = 0usize;
    let mut best_d = f32::INFINITY;
    for c in 0..NLIST {
        let d = unsafe { dist128(qptr, cptr.add(c * DIM)) };
        if d < best_d {
            best_d = d;
            best = c;
        }
    }
    best
}

#[inline]
fn is_byte_value(x: f32) -> bool {
    x >= 0.0 && x <= 255.0 && (x - x.round()).abs() < 1.0e-3
}

fn is_byte_vector(v: &[f32]) -> bool {
    v.iter().all(|&x| is_byte_value(x))
}

fn quantize_query(v: &[f32]) -> Option<[u8; DIM]> {
    let mut out = [0u8; DIM];
    for i in 0..DIM {
        let x = v[i];
        if !is_byte_value(x) {
            return None;
        }
        out[i] = x as u8;
    }
    Some(out)
}
