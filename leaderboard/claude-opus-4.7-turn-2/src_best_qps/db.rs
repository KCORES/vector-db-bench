use crate::api::*;
use crate::distance::l2_sq_distance_f32;
use parking_lot::RwLock;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

const DIM: usize = 128;
const NUM_CENTROIDS: usize = 4096;
const NPROBE: usize = 48;
const KMEANS_ITERS: usize = 18;
const KMEANS_SAMPLE: usize = 400_000;

struct Storage {
    ids: Vec<u64>,
    data: Vec<f32>,
}

impl Storage {
    fn new() -> Self {
        Self { ids: Vec::new(), data: Vec::new() }
    }
    fn len(&self) -> usize { self.ids.len() }
    fn push(&mut self, id: u64, v: &[f32]) {
        self.ids.push(id);
        self.data.extend_from_slice(v);
    }
}

struct IvfIndex {
    centroids: Vec<f32>, // NUM_CENTROIDS * DIM
    cluster_ids: Vec<Vec<u64>>,
    cluster_data: Vec<Vec<f32>>,
}

pub struct VectorDB {
    storage: RwLock<Storage>,
    index: RwLock<Option<IvfIndex>>,
    index_built: AtomicBool,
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

        let mut counts = vec![0usize; k];
        for &a in &assignments { counts[a as usize] += 1; }
        let mut cluster_ids: Vec<Vec<u64>> = (0..k).map(|c| Vec::with_capacity(counts[c])).collect();
        let mut cluster_data: Vec<Vec<f32>> =
            (0..k).map(|c| Vec::with_capacity(counts[c] * DIM)).collect();

        for i in 0..n {
            let c = assignments[i] as usize;
            cluster_ids[c].push(storage.ids[i]);
            cluster_data[c].extend_from_slice(&storage.data[i * DIM..(i + 1) * DIM]);
        }

        *idx_guard = Some(IvfIndex { centroids, cluster_ids, cluster_data });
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
        let mut cdists: Vec<(f32, u32)> = Vec::with_capacity(nc);
        for c in 0..nc {
            let cent = &idx.centroids[c * DIM..(c + 1) * DIM];
            let d = l2_sq_distance_f32(vector, cent);
            cdists.push((d, c as u32));
        }
        let nprobe = NPROBE.min(nc);
        cdists.select_nth_unstable_by(nprobe - 1, |a, b| a.0.partial_cmp(&b.0).unwrap());
        let probes_slice = &mut cdists[..nprobe];

        let mut top_d = vec![f32::INFINITY; k];
        let mut top_id = vec![0u64; k];
        let mut worst = f32::INFINITY;

        for probe in probes_slice.iter() {
            let c = probe.1 as usize;
            let ids = &idx.cluster_ids[c];
            let data = &idx.cluster_data[c];
            let m = ids.len();
            let mut i = 0;
            while i < m {
                let v = &data[i * DIM..(i + 1) * DIM];
                let d = l2_sq_distance_f32(vector, v);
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
                i += 1;
            }
        }

        let mut results: Vec<SearchResult> = Vec::with_capacity(k);
        for i in 0..k {
            if top_d[i].is_finite() {
                results.push(SearchResult { id: top_id[i], distance: (top_d[i] as f64).sqrt() });
            }
        }
        results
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
