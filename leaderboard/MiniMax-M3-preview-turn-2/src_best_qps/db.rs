use crate::api::*;
use crate::distance::l2_distance;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, Ordering};

const K: usize = 1024;
const N_PROBE: usize = 32;
const DIM: usize = 128;

struct Inner {
    vectors: Vec<f32>,
    ids: Vec<u64>,
    cluster: Vec<u32>,
    centroids: Vec<f32>,
    centroid_counts: Vec<u32>,
    n_centroids: usize,
    reordered: bool,
    cluster_offsets: Vec<usize>,
}

impl Inner {
    fn new() -> Self {
        Self {
            vectors: Vec::new(),
            ids: Vec::new(),
            cluster: Vec::new(),
            centroids: Vec::with_capacity(K * DIM),
            centroid_counts: Vec::with_capacity(K),
            n_centroids: 0,
            reordered: false,
            cluster_offsets: Vec::new(),
        }
    }

    fn insert(&mut self, id: u64, vector: Vec<f32>) {
        self.vectors.extend_from_slice(&vector);
        self.ids.push(id);

        if self.n_centroids < K {
            self.centroids.extend_from_slice(&vector);
            self.centroid_counts.push(1);
            self.cluster.push(self.n_centroids as u32);
            self.n_centroids += 1;
        } else {
            let mut best = 0u32;
            let mut best_dist = f32::INFINITY;
            for c in 0..K {
                let off = c * DIM;
                let d = l2_distance(&vector, &self.centroids[off..off + DIM]) as f32;
                if d < best_dist {
                    best_dist = d;
                    best = c as u32;
                }
            }
            self.cluster.push(best);

            // Online k-means update
            let count = self.centroid_counts[best as usize];
            let alpha = 1.0 / (count as f32 + 1.0);
            let off = best as usize * DIM;
            for d in 0..DIM {
                self.centroids[off + d] += alpha * (vector[d] - self.centroids[off + d]);
            }
            self.centroid_counts[best as usize] = count + 1;
        }
    }

    fn reorder(&mut self) {
        let n = self.ids.len();
        let mut counts = vec![0u32; K];
        for &c in &self.cluster {
            counts[c as usize] += 1;
        }

        let mut offsets = vec![0usize; K + 1];
        for c in 0..K {
            offsets[c + 1] = offsets[c] + counts[c] as usize;
        }

        let mut new_vectors = vec![0.0f32; self.vectors.len()];
        let mut new_ids = vec![0u64; n];
        let mut cursor = offsets[..K].to_vec();
        for i in 0..n {
            let c = self.cluster[i] as usize;
            let dst = cursor[c];
            cursor[c] += 1;
            new_ids[dst] = self.ids[i];
            new_vectors[dst * DIM..(dst + 1) * DIM]
                .copy_from_slice(&self.vectors[i * DIM..(i + 1) * DIM]);
        }

        self.vectors = new_vectors;
        self.ids = new_ids;
        self.cluster_offsets = offsets;
        self.reordered = true;
    }

    fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let k = top_k as usize;
        if self.vectors.is_empty() {
            return Vec::new();
        }

        let n_probe = N_PROBE.min(self.n_centroids);

        let mut centroid_dists: Vec<(f32, u32)> = (0..self.n_centroids)
            .map(|c| {
                let off = c * DIM;
                (
                    l2_distance(query, &self.centroids[off..off + DIM]) as f32,
                    c as u32,
                )
            })
            .collect();
        centroid_dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        let mut heap: Vec<(f32, u64)> = Vec::with_capacity(k + 1);

        for i in 0..n_probe {
            let cluster = centroid_dists[i].1 as usize;
            let start = self.cluster_offsets[cluster];
            let end = self.cluster_offsets[cluster + 1];
            for off_idx in start..end {
                let off = off_idx * DIM;
                let d = l2_distance(query, &self.vectors[off..off + DIM]) as f32;
                let id = self.ids[off_idx];

                if heap.len() < k {
                    heap.push((d, id));
                    if heap.len() == k {
                        for j in (0..heap.len() / 2).rev() {
                            sift_down(&mut heap, j);
                        }
                    }
                } else if d < heap[0].0 {
                    heap[0] = (d, id);
                    sift_down(&mut heap, 0);
                }
            }
        }

        heap.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        heap.into_iter()
            .map(|(d, id)| SearchResult {
                id,
                distance: d as f64,
            })
            .collect()
    }
}

fn sift_down(heap: &mut [(f32, u64)], mut i: usize) {
    loop {
        let l = 2 * i + 1;
        let r = 2 * i + 2;
        let mut largest = i;
        if l < heap.len() && heap[l].0 > heap[largest].0 {
            largest = l;
        }
        if r < heap.len() && heap[r].0 > heap[largest].0 {
            largest = r;
        }
        if largest == i {
            break;
        }
        heap.swap(i, largest);
        i = largest;
    }
}

pub struct VectorDB {
    inner: RwLock<Inner>,
    reordered: AtomicBool,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(Inner::new()),
            reordered: AtomicBool::new(false),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        self.inner.write().unwrap().insert(id, vector);
        self.reordered.store(false, Ordering::Relaxed);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let n = vectors.len();
        let mut guard = self.inner.write().unwrap();
        for (id, v) in vectors {
            guard.insert(id, v);
        }
        self.reordered.store(false, Ordering::Relaxed);
        n
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        if !self.reordered.load(Ordering::Acquire) {
            let mut guard = self.inner.write().unwrap();
            if !self.reordered.load(Ordering::Relaxed) {
                guard.reorder();
                self.reordered.store(true, Ordering::Release);
            }
            return guard.search(vector, top_k);
        }
        let guard = self.inner.read().unwrap();
        guard.search(vector, top_k)
    }
}
