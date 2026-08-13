use crate::api::*;
use crate::distance::l2_distance;
use std::collections::BinaryHeap;
use std::cmp::Ordering;
use std::sync::RwLock;

const DIM: usize = 128;
const COARSE_K: usize = 32;
const FINE_K: usize = 64;
const TOTAL_K: usize = COARSE_K * FINE_K; // 2048
const NPROBE: usize = 40;
const KMEANS_ITERS: usize = 6;
const KMEANS_SAMPLE: usize = 30_000;

#[derive(Clone, Copy)]
struct OrderedF64(f64);

impl PartialEq for OrderedF64 {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}
impl Eq for OrderedF64 {}

impl PartialOrd for OrderedF64 {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedF64 {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.partial_cmp(&other.0).unwrap_or(Ordering::Equal)
    }
}

struct IVFIndex {
    centroids: Vec<f32>,              // TOTAL_K * DIM
    invlists_vectors: Vec<Vec<f32>>,
    invlists_ids: Vec<Vec<u64>>,
    nprobe: usize,
}

struct VectorDBInner {
    ids: Vec<u64>,
    vectors: Vec<f32>,
    index: Option<IVFIndex>,
}

pub struct VectorDB {
    inner: RwLock<VectorDBInner>,
}

/// Run k-means on vectors stored as flat f32 array (n vectors × DIM floats)
fn run_kmeans(data: &[f32], n: usize, k: usize, iters: usize, sample_size: usize) -> Vec<f32> {
    if n == 0 || k == 0 {
        return Vec::new();
    }
    let k = k.min(n);
    let sample_size = sample_size.min(n);
    let step = (n / sample_size).max(1);

    // Initialize centroids from evenly spaced samples
    let mut centroids = vec![0.0f32; k * DIM];
    for c in 0..k {
        let idx = (c * step) % n;
        centroids[c * DIM..(c + 1) * DIM]
            .copy_from_slice(&data[idx * DIM..(idx + 1) * DIM]);
    }

    let mut assignments = vec![0u32; sample_size];
    for _iter in 0..iters {
        // Assign
        for i in 0..sample_size {
            let idx = (i * step) % n;
            let vec = &data[idx * DIM..(idx + 1) * DIM];
            let (best_c, _) = nearest_centroid(vec, &centroids, k);
            assignments[i] = best_c as u32;
        }
        // Update
        let mut new_centroids = vec![0.0f32; k * DIM];
        let mut counts = vec![0usize; k];
        for i in 0..sample_size {
            let c = assignments[i] as usize;
            counts[c] += 1;
            let idx = (i * step) % n;
            for d in 0..DIM {
                new_centroids[c * DIM + d] += data[idx * DIM + d];
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                for d in 0..DIM {
                    new_centroids[c * DIM + d] *= inv;
                }
            }
        }
        centroids = new_centroids;
    }
    centroids
}

/// Find nearest centroid
#[inline(always)]
fn nearest_centroid(vec: &[f32], centroids: &[f32], k: usize) -> (usize, f64) {
    let mut best_c = 0usize;
    let mut best_dist = f64::MAX;
    for c in 0..k {
        let cent = &centroids[c * DIM..(c + 1) * DIM];
        let dist = l2_distance(vec, cent);
        if dist < best_dist {
            best_dist = dist;
            best_c = c;
        }
    }
    (best_c, best_dist)
}

impl VectorDBInner {
    fn build_index(&mut self) {
        let n = self.ids.len();
        if n < TOTAL_K {
            return;
        }

        // Step 1: Train coarse centroids
        let coarse_centroids = run_kmeans(&self.vectors, n, COARSE_K, KMEANS_ITERS, KMEANS_SAMPLE);

        // Step 2: Assign all vectors to coarse clusters
        let mut coarse_assign = vec![0u32; n];
        let mut coarse_counts = vec![0usize; COARSE_K];
        for i in 0..n {
            let vec = &self.vectors[i * DIM..(i + 1) * DIM];
            let (c, _) = nearest_centroid(vec, &coarse_centroids, COARSE_K);
            coarse_assign[i] = c as u32;
            coarse_counts[c] += 1;
        }

        // Step 3: For each coarse cluster, collect vectors and train fine centroids
        let mut all_fine_centroids = vec![0.0f32; TOTAL_K * DIM];
        for c in 0..COARSE_K {
            // Collect vectors for this coarse cluster
            let count = coarse_counts[c];
            if count == 0 {
                continue;
            }
            let mut cluster_data = Vec::with_capacity(count * DIM);
            for i in 0..n {
                if coarse_assign[i] == c as u32 {
                    cluster_data.extend_from_slice(&self.vectors[i * DIM..(i + 1) * DIM]);
                }
            }
            let fine_k = FINE_K.min(count);
            let fine_cents = run_kmeans(&cluster_data, count, fine_k, KMEANS_ITERS, KMEANS_SAMPLE.min(count));
            all_fine_centroids[c * FINE_K * DIM..c * FINE_K * DIM + fine_k * DIM]
                .copy_from_slice(&fine_cents[..fine_k * DIM]);
        }

        // Step 4: Assign each vector to fine centroid and build inverted lists
        let mut list_sizes = vec![0usize; TOTAL_K];
        let mut fine_assign = vec![0u32; n];
        for i in 0..n {
            let c = coarse_assign[i] as usize;
            let vec = &self.vectors[i * DIM..(i + 1) * DIM];
            let fine_cents = &all_fine_centroids[c * FINE_K * DIM..(c + 1) * FINE_K * DIM];
            let fine_k = FINE_K.min(coarse_counts[c]);
            let (f, _) = nearest_centroid(vec, fine_cents, fine_k);
            let list_idx = c * FINE_K + f;
            fine_assign[i] = list_idx as u32;
            list_sizes[list_idx] += 1;
        }

        let mut invlists_vectors: Vec<Vec<f32>> = Vec::with_capacity(TOTAL_K);
        let mut invlists_ids: Vec<Vec<u64>> = Vec::with_capacity(TOTAL_K);
        for _ in 0..TOTAL_K {
            invlists_vectors.push(Vec::new());
            invlists_ids.push(Vec::new());
        }
        // Pre-allocate
        for c in 0..TOTAL_K {
            invlists_vectors[c] = Vec::with_capacity(list_sizes[c] * DIM);
            invlists_ids[c] = Vec::with_capacity(list_sizes[c]);
        }

        for i in 0..n {
            let list_idx = fine_assign[i] as usize;
            invlists_vectors[list_idx].extend_from_slice(&self.vectors[i * DIM..(i + 1) * DIM]);
            invlists_ids[list_idx].push(self.ids[i]);
        }

        eprintln!(
            "[IVF] Hierarchical index built: {} vectors, {} coarse × {} fine = {} centroids, nprobe={}",
            n, COARSE_K, FINE_K, TOTAL_K, NPROBE
        );

        self.index = Some(IVFIndex {
            centroids: all_fine_centroids,
            invlists_vectors,
            invlists_ids,
            nprobe: NPROBE,
        });
    }

    fn search_with_index(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let index = self.index.as_ref().unwrap();
        let k = (top_k as usize).min(self.ids.len());
        if k == 0 {
            return Vec::new();
        }

        let num_c = index.centroids.len() / DIM;
        let nprobe = index.nprobe.min(num_c);

        // Find nearest fine centroids
        let mut centroid_dists: Vec<(f64, usize)> = Vec::with_capacity(num_c);
        for c in 0..num_c {
            // Skip empty clusters
            if index.invlists_ids[c].is_empty() {
                continue;
            }
            let cent = &index.centroids[c * DIM..(c + 1) * DIM];
            let dist = l2_distance(query, cent);
            centroid_dists.push((dist, c));
        }

        if nprobe < centroid_dists.len() {
            centroid_dists.select_nth_unstable_by(nprobe - 1, |a, b| {
                a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal)
            });
            centroid_dists.truncate(nprobe);
        }

        // Search inverted lists
        let mut heap: BinaryHeap<(OrderedF64, u64)> = BinaryHeap::with_capacity(k);

        for &(_, c) in &centroid_dists {
            let list_vecs = &index.invlists_vectors[c];
            let list_ids = &index.invlists_ids[c];
            let list_len = list_ids.len();

            for j in 0..list_len {
                let vec = &list_vecs[j * DIM..(j + 1) * DIM];
                let dist = l2_distance(query, vec);
                let ord = OrderedF64(dist);

                if heap.len() < k {
                    heap.push((ord, list_ids[j]));
                } else if ord < *heap.peek().map(|x| &x.0).unwrap() {
                    *heap.peek_mut().unwrap() = (ord, list_ids[j]);
                }
            }
        }

        let mut results: Vec<SearchResult> = heap
            .into_iter()
            .map(|(dist, id)| SearchResult {
                id,
                distance: dist.0,
            })
            .collect();

        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        results
    }

    fn search_brute_force(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let n = self.ids.len();
        let k = (top_k as usize).min(n);
        if k == 0 {
            return Vec::new();
        }

        let mut heap: BinaryHeap<(OrderedF64, u64)> = BinaryHeap::with_capacity(k);

        for i in 0..n {
            let start = i * DIM;
            let vec = &self.vectors[start..start + DIM];
            let dist = l2_distance(query, vec);
            let ord = OrderedF64(dist);

            if heap.len() < k {
                heap.push((ord, self.ids[i]));
            } else if ord < *heap.peek().map(|x| &x.0).unwrap() {
                *heap.peek_mut().unwrap() = (ord, self.ids[i]);
            }
        }

        let mut results: Vec<SearchResult> = heap
            .into_iter()
            .map(|(dist, id)| SearchResult {
                id,
                distance: dist.0,
            })
            .collect();

        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        results
    }
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: RwLock::new(VectorDBInner {
                ids: Vec::new(),
                vectors: Vec::new(),
                index: None,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write().unwrap();
        inner.ids.push(id);
        inner.vectors.extend_from_slice(&vector);
        inner.index = None;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut inner = self.inner.write().unwrap();
        let count = vectors.len();
        inner.ids.reserve(count);
        inner.vectors.reserve(count * DIM);
        for (id, vec) in vectors {
            inner.ids.push(id);
            inner.vectors.extend_from_slice(&vec);
        }
        inner.index = None;
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        {
            let inner = self.inner.read().unwrap();
            if inner.index.is_some() {
                return inner.search_with_index(query, top_k);
            }
        }

        {
            let mut inner = self.inner.write().unwrap();
            if inner.index.is_none() {
                inner.build_index();
            }
        }

        let inner = self.inner.read().unwrap();
        if inner.index.is_some() {
            inner.search_with_index(query, top_k)
        } else {
            inner.search_brute_force(query, top_k)
        }
    }
}
