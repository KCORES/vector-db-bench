use crate::api::*;
use crate::distance::*;
use rayon::prelude::*;
use std::sync::RwLock;

const NLIST: usize = 4096;
const NPROBE: usize = 48;
const RERANK: usize = 80;
const KMEANS_SAMPLE: usize = 65536;
const KMEANS_ITERS: usize = 16;
const BRUTE_FORCE_THRESHOLD: usize = 20_000;

struct IvfSqIndex {
    nlist: usize,
    centroids: Vec<f32>,
    offsets: Vec<u32>,
    ids: Vec<u64>,
    data: Vec<f32>,
    codes: Vec<i8>,
    scale: [f32; DIM],
    zp: [f32; DIM],
}

struct Inner {
    ids: Vec<u64>,
    data: Vec<f32>,
    index: Option<IvfSqIndex>,
    dirty: bool,
}

pub struct VectorDB {
    inner: RwLock<Inner>,
}

impl Inner {
    fn push(&mut self, id: u64, vector: &[f32]) {
        self.ids.push(id);
        if vector.len() == DIM {
            self.data.extend_from_slice(vector);
        } else {
            let mut buf = [0.0f32; DIM];
            let n = vector.len().min(DIM);
            buf[..n].copy_from_slice(&vector[..n]);
            self.data.extend_from_slice(&buf);
        }
        self.dirty = true;
    }

    fn len(&self) -> usize {
        self.ids.len()
    }
}

impl VectorDB {
    pub fn new() -> Self {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build_global();
        Self {
            inner: RwLock::new(Inner {
                ids: Vec::with_capacity(1_048_576),
                data: Vec::with_capacity(1_048_576 * DIM),
                index: None,
                dirty: false,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write().unwrap();
        inner.push(id, &vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut inner = self.inner.write().unwrap();
        let n = vectors.len();
        inner.ids.reserve(n);
        inner.data.reserve(n * DIM);
        for (id, v) in vectors {
            inner.push(id, &v);
        }
        n
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        if top_k == 0 {
            return Vec::new();
        }
        {
            let inner = self.inner.read().unwrap();
            if inner.len() == 0 {
                return Vec::new();
            }
            let need_build =
                inner.dirty || (inner.index.is_none() && inner.len() >= BRUTE_FORCE_THRESHOLD);
            if !need_build {
                return Self::search_inner(&inner, vector, top_k);
            }
        }
        {
            let mut inner = self.inner.write().unwrap();
            if inner.dirty || (inner.index.is_none() && inner.len() >= BRUTE_FORCE_THRESHOLD) {
                if inner.len() >= BRUTE_FORCE_THRESHOLD {
                    inner.index = Some(build_ivfsq(&inner.ids, &inner.data));
                }
                inner.dirty = false;
            }
        }
        let inner = self.inner.read().unwrap();
        Self::search_inner(&inner, vector, top_k)
    }

    fn search_inner(inner: &Inner, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        if inner.len() == 0 {
            return Vec::new();
        }
        let mut q = [0.0f32; DIM];
        let copy_n = vector.len().min(DIM);
        q[..copy_n].copy_from_slice(&vector[..copy_n]);
        if let Some(ref index) = inner.index {
            return search_ivfsq(index, &q, top_k);
        }
        brute_force(&inner.ids, &inner.data, &q, top_k)
    }
}

fn brute_force(ids: &[u64], data: &[f32], query: &[f32], top_k: u32) -> Vec<SearchResult> {
    let n = ids.len();
    let k = (top_k as usize).min(n);
    if k == 0 {
        return Vec::new();
    }
    let mut best_d = vec![f32::MAX; k];
    let mut best_id = vec![0u64; k];
    #[cfg(target_arch = "x86_64")]
    unsafe {
        crate::distance::scan_list_avx512(
            query.as_ptr(),
            data.as_ptr(),
            n,
            ids.as_ptr(),
            best_d.as_mut_ptr(),
            best_id.as_mut_ptr(),
            k,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        for i in 0..n {
            let d = l2_squared_ptrs(query.as_ptr(), unsafe { data.as_ptr().add(i * DIM) });
            if d < best_d[0] {
                insert_k(&mut best_d, &mut best_id, d, ids[i], k);
            }
        }
    }
    collect_results(&best_d, &best_id, k)
}

fn search_ivfsq(index: &IvfSqIndex, query: &[f32], top_k: u32) -> Vec<SearchResult> {
    let n = index.ids.len();
    let k = (top_k as usize).min(n);
    if k == 0 {
        return Vec::new();
    }
    let nprobe = NPROBE.min(index.nlist);
    let rerank_k = RERANK.max(k).min(n);

    let mut cent_d = [f32::MAX; 64];
    let mut cent_i = [0u32; 64];
    let cptr = index.centroids.as_ptr();
    let qptr = query.as_ptr();
    for c in 0..index.nlist {
        let d = l2_squared_ptrs(qptr, unsafe { cptr.add(c * DIM) });
        if d < cent_d[0] {
            insert_u32(&mut cent_d[..nprobe], &mut cent_i[..nprobe], d, c as u32, nprobe);
        }
    }

    let mut heap_d = [f32::MAX; 128];
    let mut heap_id = [0u32; 128];
    let mut heap_len = 0usize;
    let rk = rerank_k.min(128);

    for p in 0..nprobe {
        let list = cent_i[p] as usize;
        let start = index.offsets[list] as usize;
        let end = index.offsets[list + 1] as usize;
        if start >= end {
            continue;
        }
        unsafe {
            crate::distance::scan_sq8_into_heap(
                qptr,
                index.codes.as_ptr().add(start * DIM),
                end - start,
                start as u32,
                index.scale.as_ptr(),
                index.zp.as_ptr(),
                heap_d.as_mut_ptr(),
                heap_id.as_mut_ptr(),
                &mut heap_len,
                rk,
            );
        }
    }

    let mut best_d = [f32::MAX; 32];
    let mut best_id = [0u64; 32];
    let kk = k.min(32);
    let dptr = index.data.as_ptr();
    for i in 0..heap_len {
        let idx = heap_id[i] as usize;
        let d = l2_squared_ptrs(qptr, unsafe { dptr.add(idx * DIM) });
        if d < best_d[0] {
            insert_k(&mut best_d[..kk], &mut best_id[..kk], d, index.ids[idx], kk);
        }
    }
    collect_results(&best_d[..kk], &best_id[..kk], kk)
}

#[inline]
fn insert_k(best_d: &mut [f32], best_id: &mut [u64], d: f32, id: u64, k: usize) {
    let mut pos = 0;
    while pos < k && d < unsafe { *best_d.get_unchecked(pos) } {
        pos += 1;
    }
    if pos == 0 {
        return;
    }
    unsafe {
        std::ptr::copy(best_d.as_ptr().add(1), best_d.as_mut_ptr(), pos - 1);
        std::ptr::copy(best_id.as_ptr().add(1), best_id.as_mut_ptr(), pos - 1);
        *best_d.get_unchecked_mut(pos - 1) = d;
        *best_id.get_unchecked_mut(pos - 1) = id;
    }
}

#[inline]
fn insert_u32(best_d: &mut [f32], best_id: &mut [u32], d: f32, id: u32, k: usize) {
    let mut pos = 0;
    while pos < k && d < unsafe { *best_d.get_unchecked(pos) } {
        pos += 1;
    }
    if pos == 0 {
        return;
    }
    unsafe {
        std::ptr::copy(best_d.as_ptr().add(1), best_d.as_mut_ptr(), pos - 1);
        std::ptr::copy(best_id.as_ptr().add(1), best_id.as_mut_ptr(), pos - 1);
        *best_d.get_unchecked_mut(pos - 1) = d;
        *best_id.get_unchecked_mut(pos - 1) = id;
    }
}

fn collect_results(best_d: &[f32], best_id: &[u64], k: usize) -> Vec<SearchResult> {
    let mut pairs: Vec<(f32, u64)> = best_d[..k]
        .iter()
        .zip(best_id[..k].iter())
        .filter(|(d, _)| **d < f32::MAX / 2.0)
        .map(|(d, id)| (*d, *id))
        .collect();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    pairs
        .into_iter()
        .map(|(d, id)| SearchResult {
            id,
            distance: (d as f64).sqrt(),
        })
        .collect()
}

fn build_ivfsq(ids: &[u64], data: &[f32]) -> IvfSqIndex {
    let n = ids.len();
    let nlist = NLIST.min(n).max(1);

    let sample_n_target = KMEANS_SAMPLE.min(n);
    let stride = (n / sample_n_target).max(1);
    let mut sample = Vec::with_capacity(sample_n_target * DIM);
    let mut si = 0;
    while sample.len() / DIM < sample_n_target && si < n {
        sample.extend_from_slice(&data[si * DIM..(si + 1) * DIM]);
        si += stride;
    }
    let sample_n = sample.len() / DIM;

    let mut centroids = vec![0.0f32; nlist * DIM];
    let init_stride = (sample_n / nlist).max(1);
    for c in 0..nlist {
        let src = (c * init_stride + (c * 17) % init_stride.max(1)) % sample_n;
        centroids[c * DIM..(c + 1) * DIM]
            .copy_from_slice(&sample[src * DIM..(src + 1) * DIM]);
    }

    let mut assigns = vec![0u32; sample_n];
    for _iter in 0..KMEANS_ITERS {
        assigns.par_iter_mut().enumerate().for_each(|(i, a)| {
            let p = unsafe { sample.as_ptr().add(i * DIM) };
            let mut best = f32::MAX;
            let mut best_c = 0u32;
            for c in 0..nlist {
                let d = l2_squared_ptrs(p, unsafe { centroids.as_ptr().add(c * DIM) });
                if d < best {
                    best = d;
                    best_c = c as u32;
                }
            }
            *a = best_c;
        });

        let mut sums = vec![0.0f32; nlist * DIM];
        let mut counts = vec![0u32; nlist];
        for i in 0..sample_n {
            let c = assigns[i] as usize;
            counts[c] += 1;
            let src = &sample[i * DIM..(i + 1) * DIM];
            let dst = &mut sums[c * DIM..(c + 1) * DIM];
            for d in 0..DIM {
                dst[d] += src[d];
            }
        }
        for c in 0..nlist {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                for d in 0..DIM {
                    centroids[c * DIM + d] = sums[c * DIM + d] * inv;
                }
            } else {
                let src = (c * 9973 + 17) % sample_n;
                centroids[c * DIM..(c + 1) * DIM]
                    .copy_from_slice(&sample[src * DIM..(src + 1) * DIM]);
            }
        }
    }

    let assignments: Vec<u32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let p = unsafe { data.as_ptr().add(i * DIM) };
            let mut best = f32::MAX;
            let mut best_c = 0u32;
            for c in 0..nlist {
                let d = l2_squared_ptrs(p, unsafe { centroids.as_ptr().add(c * DIM) });
                if d < best {
                    best = d;
                    best_c = c as u32;
                }
            }
            best_c
        })
        .collect();

    let mut lists: Vec<Vec<u32>> = vec![Vec::new(); nlist];
    for (i, &c) in assignments.iter().enumerate() {
        lists[c as usize].push(i as u32);
    }

    let mut offsets = vec![0u32; nlist + 1];
    for c in 0..nlist {
        offsets[c + 1] = offsets[c] + lists[c].len() as u32;
    }
    let total = offsets[nlist] as usize;
    let mut new_ids = vec![0u64; total];
    let mut new_data = vec![0.0f32; total * DIM];

    for c in 0..nlist {
        let start = offsets[c] as usize;
        for (j, &idx) in lists[c].iter().enumerate() {
            let idx = idx as usize;
            new_ids[start + j] = ids[idx];
            new_data[(start + j) * DIM..(start + j + 1) * DIM]
                .copy_from_slice(&data[idx * DIM..(idx + 1) * DIM]);
        }
    }

    let mut min_v = [f32::MAX; DIM];
    let mut max_v = [f32::MIN; DIM];
    for i in 0..total {
        let v = &new_data[i * DIM..(i + 1) * DIM];
        for d in 0..DIM {
            if v[d] < min_v[d] {
                min_v[d] = v[d];
            }
            if v[d] > max_v[d] {
                max_v[d] = v[d];
            }
        }
    }

    let mut scale = [0.0f32; DIM];
    let mut zp = [0.0f32; DIM];
    for d in 0..DIM {
        let range = (max_v[d] - min_v[d]).max(1e-12);
        scale[d] = range / 255.0;
        zp[d] = min_v[d] - scale[d] * (-128.0);
    }

    let mut codes = vec![0i8; total * DIM];
    codes.par_chunks_mut(DIM).enumerate().for_each(|(i, code)| {
        let v = &new_data[i * DIM..(i + 1) * DIM];
        for d in 0..DIM {
            let q = ((v[d] - zp[d]) / scale[d]).round().clamp(-128.0, 127.0) as i32;
            code[d] = q as i8;
        }
    });

    IvfSqIndex {
        nlist,
        centroids,
        offsets,
        ids: new_ids,
        data: new_data,
        codes,
        scale,
        zp,
    }
}
