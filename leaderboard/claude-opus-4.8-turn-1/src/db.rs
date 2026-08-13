use crate::api::*;
use crate::distance::l2_sq;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::RwLock;

const DIM: usize = 128;

pub struct VectorDB {
    inner: RwLock<Store>,
    index_built: AtomicBool,
}

struct Store {
    data: Vec<f32>,
    ids: Vec<u64>,
    index: Option<IvfIndex>,
}

struct IvfIndex {
    centroids: Vec<f32>,
    nlist: usize,
    list_offsets: Vec<u32>,
    list_data: Vec<f32>,
    list_ids: Vec<u64>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: RwLock::new(Store {
                data: Vec::new(),
                ids: Vec::new(),
                index: None,
            }),
            index_built: AtomicBool::new(false),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut s = self.inner.write().unwrap();
        s.ids.push(id);
        s.data.extend_from_slice(&vector);
        s.index = None;
        self.index_built.store(false, Ordering::SeqCst);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut s = self.inner.write().unwrap();
        let n = vectors.len();
        s.data.reserve(n * DIM);
        s.ids.reserve(n);
        for (id, v) in vectors {
            s.ids.push(id);
            s.data.extend_from_slice(&v);
        }
        s.index = None;
        self.index_built.store(false, Ordering::SeqCst);
        n
    }

    fn ensure_index(&self) {
        if self.index_built.load(Ordering::Acquire) {
            return;
        }
        let mut s = self.inner.write().unwrap();
        if s.index.is_some() {
            self.index_built.store(true, Ordering::Release);
            return;
        }
        let n = s.ids.len();
        if n == 0 {
            return;
        }
        let nlist = (((n as f64).sqrt() * 4.0) as usize).max(1).min(16384);
        let index = build_ivf(&s.data, &s.ids, n, nlist);
        s.index = Some(index);
        self.index_built.store(true, Ordering::Release);
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        self.ensure_index();
        let s = self.inner.read().unwrap();
        let k = top_k as usize;
        let n = s.ids.len();
        if n == 0 || k == 0 {
            return Vec::new();
        }
        match &s.index {
            Some(idx) => search_ivf(idx, vector, k),
            None => brute_force(&s.data, &s.ids, vector, k),
        }
    }
}

fn brute_force(data: &[f32], ids: &[u64], q: &[f32], k: usize) -> Vec<SearchResult> {
    let n = ids.len();
    let results: Vec<(f32, u32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let off = i * DIM;
            let d = l2_sq(q, &data[off..off + DIM]);
            (d, i as u32)
        })
        .collect();
    let mut v = results;
    let k2 = k.min(v.len());
    v.select_nth_unstable_by(k2 - 1, |a, b| a.0.partial_cmp(&b.0).unwrap());
    v.truncate(k2);
    v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    v.into_iter()
        .map(|(d, i)| SearchResult {
            id: ids[i as usize],
            distance: (d as f64).sqrt(),
        })
        .collect()
}

fn build_ivf(data: &[f32], ids: &[u64], n: usize, nlist: usize) -> IvfIndex {
    let mut centroids = vec![0f32; nlist * DIM];
    for c in 0..nlist {
        let pick = (c * n / nlist).min(n - 1);
        centroids[c * DIM..(c + 1) * DIM].copy_from_slice(&data[pick * DIM..pick * DIM + DIM]);
    }

    let iters = 12;
    let mut assign = vec![0u32; n];
    for _ in 0..iters {
        assign.par_iter_mut().enumerate().for_each(|(i, a)| {
            let off = i * DIM;
            let v = &data[off..off + DIM];
            let mut best = 0u32;
            let mut bestd = f32::MAX;
            for c in 0..nlist {
                let d = l2_sq(v, &centroids[c * DIM..c * DIM + DIM]);
                if d < bestd {
                    bestd = d;
                    best = c as u32;
                }
            }
            *a = best;
        });
        let mut sums = vec![0f64; nlist * DIM];
        let mut counts = vec![0u64; nlist];
        for i in 0..n {
            let c = assign[i] as usize;
            counts[c] += 1;
            let off = i * DIM;
            let so = c * DIM;
            for d in 0..DIM {
                sums[so + d] += data[off + d] as f64;
            }
        }
        for c in 0..nlist {
            if counts[c] > 0 {
                let cnt = counts[c] as f64;
                for d in 0..DIM {
                    centroids[c * DIM + d] = (sums[c * DIM + d] / cnt) as f32;
                }
            }
        }
    }

    let mut counts = vec![0u32; nlist];
    for i in 0..n {
        counts[assign[i] as usize] += 1;
    }
    let mut list_offsets = vec![0u32; nlist + 1];
    for c in 0..nlist {
        list_offsets[c + 1] = list_offsets[c] + counts[c];
    }
    let mut cursor = list_offsets.clone();
    let mut list_data = vec![0f32; n * DIM];
    let mut list_ids = vec![0u64; n];
    for i in 0..n {
        let c = assign[i] as usize;
        let pos = cursor[c] as usize;
        cursor[c] += 1;
        list_data[pos * DIM..pos * DIM + DIM].copy_from_slice(&data[i * DIM..i * DIM + DIM]);
        list_ids[pos] = ids[i];
    }

    IvfIndex {
        centroids,
        nlist,
        list_offsets,
        list_data,
        list_ids,
    }
}

fn search_ivf(idx: &IvfIndex, q: &[f32], k: usize) -> Vec<SearchResult> {
    let nprobe = 50usize.min(idx.nlist);
    let mut cd: Vec<(f32, u32)> = (0..idx.nlist)
        .map(|c| {
            let d = l2_sq(q, &idx.centroids[c * DIM..c * DIM + DIM]);
            (d, c as u32)
        })
        .collect();
    cd.select_nth_unstable_by(nprobe - 1, |a, b| a.0.partial_cmp(&b.0).unwrap());
    cd.truncate(nprobe);

    let mut results: Vec<(f32, u32)> = Vec::with_capacity(nprobe * 320);
    let data = &idx.list_data;
    for (_, c) in &cd {
        let c = *c as usize;
        let start = idx.list_offsets[c] as usize;
        let end = idx.list_offsets[c + 1] as usize;
        let mut p = start;
        while p < end {
            let off = p * DIM;
            let d = l2_sq(q, &data[off..off + DIM]);
            results.push((d, p as u32));
            p += 1;
        }
    }

    if results.is_empty() {
        return Vec::new();
    }
    let k2 = k.min(results.len());
    results.select_nth_unstable_by(k2 - 1, |a, b| a.0.partial_cmp(&b.0).unwrap());
    results.truncate(k2);
    results.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    results
        .into_iter()
        .map(|(d, p)| SearchResult {
            id: idx.list_ids[p as usize],
            distance: (d as f64).sqrt(),
        })
        .collect()
}
