use crate::api::*;
use crate::distance::{l2_sq_f32, l2_sq_ptr};
use std::sync::RwLock;

const DIM: usize = 128;
const K: usize = 4096;
const PROBE: usize = 96;
const KMEANS_ITERS: usize = 3;

struct Storage {
    data: Vec<f32>,
    ids: Vec<u64>,
    n: usize,
    centroids: Vec<f32>,
    sorted_data: Vec<f32>,
    sorted_ids: Vec<u64>,
    cluster_offsets: Vec<usize>,
    is_indexed: bool,
}

pub struct VectorDB {
    storage: RwLock<Storage>,
}

fn nearest_centroid(vec: &[f32], centroids: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_dist = f32::MAX;
    for c in 0..K {
        let cent = &centroids[c * DIM..(c + 1) * DIM];
        let d = l2_sq_f32(vec, cent);
        if d < best_dist {
            best_dist = d;
            best = c;
        }
    }
    best
}

impl Storage {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            ids: Vec::new(),
            n: 0,
            centroids: Vec::new(),
            sorted_data: Vec::new(),
            sorted_ids: Vec::new(),
            cluster_offsets: Vec::new(),
            is_indexed: false,
        }
    }

    fn build_index(&mut self) {
        if self.is_indexed || self.n < K {
            return;
        }

        let n = self.n;

        self.centroids.resize(K * DIM, 0.0);
        let stride = n / K;
        for i in 0..K {
            let src = i * stride * DIM;
            self.centroids[i * DIM..(i + 1) * DIM]
                .copy_from_slice(&self.data[src..src + DIM]);
        }

        for _iter in 0..KMEANS_ITERS {
            let mut assignments = vec![0usize; n];
            for i in 0..n {
                let vec = &self.data[i * DIM..(i + 1) * DIM];
                assignments[i] = nearest_centroid(vec, &self.centroids);
            }

            let mut sums = vec![0.0f32; K * DIM];
            let mut counts = vec![0usize; K];
            for (i, &c) in assignments.iter().enumerate() {
                let vec = &self.data[i * DIM..(i + 1) * DIM];
                let sum = &mut sums[c * DIM..(c + 1) * DIM];
                for d in 0..DIM {
                    sum[d] += vec[d];
                }
                counts[c] += 1;
            }
            for c in 0..K {
                if counts[c] > 0 {
                    let inv = 1.0 / counts[c] as f32;
                    for d in 0..DIM {
                        self.centroids[c * DIM + d] = sums[c * DIM + d] * inv;
                    }
                }
            }
        }

        let mut assignments = vec![0usize; n];
        for i in 0..n {
            let vec = &self.data[i * DIM..(i + 1) * DIM];
            assignments[i] = nearest_centroid(vec, &self.centroids);
        }

        let mut cluster_counts = vec![0usize; K];
        for &c in &assignments {
            cluster_counts[c] += 1;
        }

        self.cluster_offsets = vec![0usize; K + 1];
        for c in 0..K {
            self.cluster_offsets[c + 1] = self.cluster_offsets[c] + cluster_counts[c];
        }

        self.sorted_data = vec![0.0f32; n * DIM];
        self.sorted_ids = vec![0u64; n];
        let mut write_pos = vec![0usize; K];
        for (i, &c) in assignments.iter().enumerate() {
            let pos = self.cluster_offsets[c] + write_pos[c];
            self.sorted_data[pos * DIM..(pos + 1) * DIM]
                .copy_from_slice(&self.data[i * DIM..(i + 1) * DIM]);
            self.sorted_ids[pos] = self.ids[i];
            write_pos[c] += 1;
        }

        self.is_indexed = true;
    }
}

fn do_search(storage: &Storage, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
    let n = storage.n;
    if n == 0 {
        return Vec::new();
    }
    let k = (top_k as usize).min(n);
    if k == 0 {
        return Vec::new();
    }

    let data_ptr = storage.sorted_data.as_ptr();
    let ids_ptr = storage.sorted_ids.as_ptr();
    let query_ptr = vector.as_ptr();
    let offsets = &storage.cluster_offsets;
    let centroids_ptr = storage.centroids.as_ptr();

    let mut centroid_dists: Vec<(f32, usize)> = (0..K)
        .map(|c| {
            let d = unsafe { l2_sq_ptr(centroids_ptr.add(c * DIM), query_ptr) };
            (d, c)
        })
        .collect();

    let probe = PROBE.min(K);
    centroid_dists.select_nth_unstable_by(probe - 1, |a, b| {
        a.0.partial_cmp(&b.0).unwrap()
    });

    let mut top: Vec<(f32, u64)> = Vec::with_capacity(k);
    let mut top_max_idx = 0usize;

    for i in 0..probe {
        let cluster_id = centroid_dists[i].1;
        let start = offsets[cluster_id];
        let end = offsets[cluster_id + 1];

        // Process vectors in this cluster with software prefetching
        let mut j = start;
        // Prefetch first few vectors
        while j + 4 < end {
            unsafe {
                use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                _mm_prefetch(data_ptr.add((j + 4) * DIM) as *const i8, _MM_HINT_T0);
            }
            let dist = unsafe { l2_sq_ptr(data_ptr.add(j * DIM), query_ptr) };
            let id = unsafe { *ids_ptr.add(j) };

            if top.len() < k {
                top.push((dist, id));
                if top.len() == k {
                    top_max_idx = 0;
                    for jj in 1..k {
                        if top[jj].0 > top[top_max_idx].0 {
                            top_max_idx = jj;
                        }
                    }
                }
            } else if dist < top[top_max_idx].0 {
                top[top_max_idx] = (dist, id);
                top_max_idx = 0;
                for jj in 1..k {
                    if top[jj].0 > top[top_max_idx].0 {
                        top_max_idx = jj;
                    }
                }
            }
            j += 1;
        }
        // Process remaining vectors without prefetch
        while j < end {
            let dist = unsafe { l2_sq_ptr(data_ptr.add(j * DIM), query_ptr) };
            let id = unsafe { *ids_ptr.add(j) };

            if top.len() < k {
                top.push((dist, id));
                if top.len() == k {
                    top_max_idx = 0;
                    for jj in 1..k {
                        if top[jj].0 > top[top_max_idx].0 {
                            top_max_idx = jj;
                        }
                    }
                }
            } else if dist < top[top_max_idx].0 {
                top[top_max_idx] = (dist, id);
                top_max_idx = 0;
                for jj in 1..k {
                    if top[jj].0 > top[top_max_idx].0 {
                        top_max_idx = jj;
                    }
                }
            }
            j += 1;
        }
    }

    top.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    top.into_iter()
        .map(|(d, id)| SearchResult {
            id,
            distance: d as f64,
        })
        .collect()
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            storage: RwLock::new(Storage::new()),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut guard = self.storage.write().unwrap();
        guard.data.extend_from_slice(&vector);
        guard.ids.push(id);
        guard.n += 1;
        guard.is_indexed = false;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        if count == 0 {
            return 0;
        }
        let mut guard = self.storage.write().unwrap();
        for (id, vec) in vectors {
            guard.data.extend_from_slice(&vec);
            guard.ids.push(id);
            guard.n += 1;
        }
        guard.is_indexed = false;
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        {
            let guard = self.storage.read().unwrap();
            if guard.is_indexed {
                return do_search(&guard, vector, top_k);
            }
        }
        let mut guard = self.storage.write().unwrap();
        if !guard.is_indexed {
            guard.build_index();
        }
        do_search(&guard, vector, top_k)
    }
}
