use crate::api::*;
use crate::distance::{l2_sq_batch_into, l2_sq_distance_f32};
use parking_lot::RwLock;
use rayon::prelude::*;
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};

const DIM: usize = 128;
const NUM_CENTROIDS: usize = 4096;
const NPROBE: usize = 52;
const KMEANS_ITERS: usize = 18;
const KMEANS_SAMPLE: usize = 400_000;

struct Storage {
    ids: Vec<u64>,
    data: Vec<f32>,
}

impl Storage {
    fn new() -> Self { Self { ids: Vec::new(), data: Vec::new() } }
    fn len(&self) -> usize { self.ids.len() }
    fn push(&mut self, id: u64, v: &[f32]) {
        self.ids.push(id);
        self.data.extend_from_slice(v);
    }
}

struct IvfIndex {
    centroids: Vec<f32>,
    offsets: Vec<u32>,
    ids: Vec<u64>,
    data: Vec<f32>,
    max_cluster_size: usize,
}

pub struct VectorDB {
    storage: RwLock<Storage>,
    index: RwLock<Option<IvfIndex>>,
    index_built: AtomicBool,
}

struct SearchBufs {
    cdists: Vec<(f32, u32)>,
    cdist_tmp: Vec<f32>,
    cluster_buf: Vec<f32>,
}

thread_local! {
    static SEARCH_BUFS: RefCell<SearchBufs> = RefCell::new(SearchBufs {
        cdists: Vec::new(),
        cdist_tmp: Vec::new(),
        cluster_buf: Vec::new(),
    });
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            storage: RwLock::new(Storage::new()),
            index: RwLock::new(None),
            index_built: AtomicBool::new(false),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        if vector.len() != DIM { return; }
        let mut s = self.storage.write();
        s.push(id, &vector);
        self.index_built.store(false, Ordering::Release);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut s = self.storage.write();
        let mut count = 0;
        s.ids.reserve(vectors.len());
        s.data.reserve(vectors.len() * DIM);
        for (id, v) in vectors {
            if v.len() == DIM {
                s.ids.push(id);
                s.data.extend_from_slice(&v);
                count += 1;
            }
        }
        self.index_built.store(false, Ordering::Release);
        count
    }

    fn ensure_index(&self) {
        if self.index_built.load(Ordering::Acquire) { return; }
        let mut idx_guard = self.index.write();
        if self.index_built.load(Ordering::Acquire) { return; }
        let storage = self.storage.read();
        let n = storage.len();
        if n == 0 {
            *idx_guard = None;
            self.index_built.store(true, Ordering::Release);
            return;
        }

        let k = NUM_CENTROIDS.min(n.max(1));
        let centroids = build_kmeans(&storage.data, n, k);

        let assignments: Vec<u32> = (0..n)
            .into_par_iter()
            .map(|i| {
                let v = &storage.data[i * DIM..(i + 1) * DIM];
                nearest_centroid(v, &centroids, k) as u32
            })
            .collect();

        let mut counts = vec![0u32; k];
        for &a in &assignments { counts[a as usize] += 1; }
        let mut offsets = vec![0u32; k + 1];
        for c in 0..k {
            offsets[c + 1] = offsets[c] + counts[c];
        }
        let max_cluster_size = *counts.iter().max().unwrap_or(&0) as usize;

        let mut ids_out = vec![0u64; n];
        let mut data_out = vec![0f32; n * DIM];
        let mut cursor = offsets[..k].to_vec();
        for i in 0..n {
            let c = assignments[i] as usize;
            let pos = cursor[c] as usize;
            cursor[c] += 1;
            ids_out[pos] = storage.ids[i];
            let src = &storage.data[i * DIM..(i + 1) * DIM];
            data_out[pos * DIM..(pos + 1) * DIM].copy_from_slice(src);
        }

        *idx_guard = Some(IvfIndex {
            centroids,
            offsets,
            ids: ids_out,
            data: data_out,
            max_cluster_size,
        });
        self.index_built.store(true, Ordering::Release);
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        if vector.len() != DIM { return Vec::new(); }
        self.ensure_index();
        let idx_guard = self.index.read();
        let idx = match idx_guard.as_ref() { Some(i) => i, None => return Vec::new() };
        let k = top_k as usize;
        if k == 0 { return Vec::new(); }

        let nc = idx.centroids.len() / DIM;

        SEARCH_BUFS.with(|cell| {
            let mut bufs = cell.borrow_mut();
            let bufs = &mut *bufs;

            // Compute centroid distances
            if bufs.cdist_tmp.len() < nc { bufs.cdist_tmp.resize(nc, 0.0); }
            l2_sq_batch_into(vector, &idx.centroids, nc, &mut bufs.cdist_tmp[..nc]);

            bufs.cdists.clear();
            bufs.cdists.reserve(nc);
            for i in 0..nc {
                let d = bufs.cdist_tmp[i];
                bufs.cdists.push((d, i as u32));
            }

            let nprobe = NPROBE.min(nc);
            bufs.cdists.select_nth_unstable_by(nprobe - 1, |a, b| a.0.partial_cmp(&b.0).unwrap());

            let mut top_d = [f32::INFINITY; 64];
            let mut top_id = [0u64; 64];
            debug_assert!(k <= 64);
            let mut worst = f32::INFINITY;

            if bufs.cluster_buf.len() < idx.max_cluster_size {
                bufs.cluster_buf.resize(idx.max_cluster_size.max(2048), 0.0);
            }

            for pi in 0..nprobe {
                let c = bufs.cdists[pi].1 as usize;
                let start = idx.offsets[c] as usize;
                let end = idx.offsets[c + 1] as usize;
                let m = end - start;
                if m == 0 { continue; }
                let base = &idx.data[start * DIM..end * DIM];
                let ids = &idx.ids[start..end];

                l2_sq_batch_into(vector, base, m, &mut bufs.cluster_buf[..m]);

                for i in 0..m {
                    let d = bufs.cluster_buf[i];
                    if d < worst {
                        let id = ids[i];
                        let mut p = k - 1;
                        while p > 0 && top_d[p - 1] > d {
                            top_d[p] = top_d[p - 1];
                            top_id[p] = top_id[p - 1];
                            p -= 1;
                        }
                        if p == 0 && top_d[0] > d {
                            top_d[0] = d;
                            top_id[0] = id;
                        } else {
                            top_d[p] = d;
                            top_id[p] = id;
                        }
                        worst = top_d[k - 1];
                    }
                }
            }

            let mut results = Vec::with_capacity(k);
            for i in 0..k {
                if top_d[i].is_finite() {
                    results.push(SearchResult { id: top_id[i], distance: (top_d[i] as f64).sqrt() });
                }
            }
            results
        })
    }
}

#[inline]
fn nearest_centroid(v: &[f32], centroids: &[f32], k: usize) -> usize {
    let mut best = 0usize;
    let mut best_d = f32::INFINITY;
    for c in 0..k {
        let cent = &centroids[c * DIM..(c + 1) * DIM];
        let d = l2_sq_distance_f32(v, cent);
        if d < best_d { best_d = d; best = c; }
    }
    best
}

fn build_kmeans(data: &[f32], n: usize, k: usize) -> Vec<f32> {
    let mut centroids = vec![0f32; k * DIM];
    let stride = (n / k).max(1);
    for c in 0..k {
        let idx = (c * stride).min(n - 1);
        centroids[c * DIM..(c + 1) * DIM]
            .copy_from_slice(&data[idx * DIM..(idx + 1) * DIM]);
    }

    let sample_n = KMEANS_SAMPLE.min(n);
    let sample_stride = (n / sample_n).max(1);

    for _iter in 0..KMEANS_ITERS {
        let (sums, counts): (Vec<f32>, Vec<u32>) = (0..sample_n)
            .into_par_iter()
            .fold(
                || (vec![0f32; k * DIM], vec![0u32; k]),
                |mut acc, si| {
                    let i = (si * sample_stride).min(n - 1);
                    let v = &data[i * DIM..(i + 1) * DIM];
                    let c = nearest_centroid(v, &centroids, k);
                    let off = c * DIM;
                    for d in 0..DIM {
                        acc.0[off + d] += v[d];
                    }
                    acc.1[c] += 1;
                    acc
                },
            )
            .reduce(
                || (vec![0f32; k * DIM], vec![0u32; k]),
                |mut a, b| {
                    for i in 0..(k * DIM) { a.0[i] += b.0[i]; }
                    for i in 0..k { a.1[i] += b.1[i]; }
                    a
                },
            );

        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                for d in 0..DIM {
                    centroids[c * DIM + d] = sums[c * DIM + d] * inv;
                }
            }
        }
    }

    centroids
}
