use crate::api::*;
use crate::distance::l2_squared;
use std::sync::{Arc, RwLock};
use rayon::prelude::*;

pub struct VectorDB {
    storage: RwLock<VectorStorage>,
    index: RwLock<Option<Arc<IvfIndex>>>,
}

struct VectorStorage {
    ids: Vec<u64>,
    /// Flat storage: all vectors concatenated. Vector i is at [i*128 .. (i+1)*128]
    vectors: Vec<f32>,
    count: usize,
}

struct IvfIndex {
    centroids: Vec<[f32; 128]>,
    /// Inverted lists store indices into the flat vectors array
    inverted_lists: Vec<Vec<usize>>,
    nprobe: usize,
}

impl IvfIndex {
    fn build(vectors: &[f32], n_vectors: usize, num_centroids: usize, nprobe: usize) -> Self {
        let n = n_vectors;
        let k = num_centroids.min(n).max(1);

        // Initialize centroids by stratified sampling
        let mut centroids: Vec<[f32; 128]> = Vec::with_capacity(k);
        let step = n / k;
        for i in 0..k {
            let start = i * step * 128;
            let mut c = [0.0f32; 128];
            c.copy_from_slice(&vectors[start..start + 128]);
            centroids.push(c);
        }

        // Helper to get vector slice
        let get_vector = |idx: usize| -> &[f32] {
            let start = idx * 128;
            &vectors[start..start + 128]
        };

        // K-means iterations
        let num_iters = 15;
        for _iter in 0..num_iters {
            let assignments: Vec<usize> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let v = get_vector(i);
                    let mut best_idx = 0;
                    let mut best_dist = f64::INFINITY;
                    for (j, centroid) in centroids.iter().enumerate() {
                        let d = l2_squared(v, centroid);
                        if d < best_dist {
                            best_dist = d;
                            best_idx = j;
                        }
                    }
                    best_idx
                })
                .collect();

            let mut new_centroids: Vec<[f64; 128]> = vec![[0.0f64; 128]; k];
            let mut counts = vec![0usize; k];

            for (i, &cluster) in assignments.iter().enumerate() {
                counts[cluster] += 1;
                let v = get_vector(i);
                for dim in 0..128 {
                    new_centroids[cluster][dim] += v[dim] as f64;
                }
            }

            for cluster in 0..k {
                if counts[cluster] > 0 {
                    let inv = 1.0 / counts[cluster] as f64;
                    for dim in 0..128 {
                        centroids[cluster][dim] = (new_centroids[cluster][dim] * inv) as f32;
                    }
                }
            }
        }

        // Build inverted lists
        let mut inverted_lists: Vec<Vec<usize>> = vec![Vec::new(); k];
        let assignments: Vec<usize> = (0..n)
            .into_par_iter()
            .map(|i| {
                let v = get_vector(i);
                let mut best_idx = 0;
                let mut best_dist = f64::INFINITY;
                for (j, centroid) in centroids.iter().enumerate() {
                    let d = l2_squared(v, centroid);
                    if d < best_dist {
                        best_dist = d;
                        best_idx = j;
                    }
                }
                best_idx
            })
            .collect();

        for (i, &cluster) in assignments.iter().enumerate() {
            inverted_lists[cluster].push(i);
        }

        Self {
            centroids,
            inverted_lists,
            nprobe,
        }
    }

    fn search(
        &self,
        query: &[f32],
        top_k: usize,
        ids: &[u64],
        vectors: &[f32],
    ) -> Vec<SearchResult> {
        let nprobe = self.nprobe.min(self.centroids.len());

        // Find nprobe nearest centroids
        let mut centroid_dists: Vec<(f64, usize)> = self
            .centroids
            .iter()
            .enumerate()
            .map(|(i, c)| (l2_squared(query, c), i))
            .collect();

        centroid_dists.select_nth_unstable_by(nprobe - 1, |a, b| a.0.total_cmp(&b.0));
        centroid_dists.truncate(nprobe);

        // Pre-compute total capacity
        let total_cap: usize = centroid_dists
            .iter()
            .map(|&(_, cluster)| self.inverted_lists[cluster].len())
            .sum();

        let mut all_dists: Vec<(f64, u64)> = Vec::with_capacity(total_cap);

        // Compute distances
        for &(_, cluster) in &centroid_dists {
            let list = &self.inverted_lists[cluster];
            for &idx in list {
                let start = idx * 128;
                let d = l2_squared(query, &vectors[start..start + 128]);
                all_dists.push((d, ids[idx]));
            }
        }

        let k = top_k.min(all_dists.len());
        if k == 0 {
            return Vec::new();
        }

        all_dists.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
        all_dists.truncate(k);
        all_dists.sort_by(|a, b| a.0.total_cmp(&b.0));

        all_dists
            .into_iter()
            .map(|(d, id)| SearchResult {
                id,
                distance: d.sqrt(),
            })
            .collect()
    }
}

fn brute_force_search(
    query: &[f32],
    top_k: usize,
    ids: &[u64],
    vectors: &[f32],
    n: usize,
) -> Vec<SearchResult> {
    let k = top_k.min(n);

    let chunk_size = 4096;
    let num_chunks = (n + chunk_size - 1) / chunk_size;

    let partial_results: Vec<Vec<(f64, u64)>> = (0..num_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let start = chunk_idx * chunk_size;
            let end = (start + chunk_size).min(n);

            let mut chunk_results: Vec<(f64, u64)> = Vec::with_capacity(end - start);
            for i in start..end {
                let d = l2_squared(query, &vectors[i * 128..(i + 1) * 128]);
                chunk_results.push((d, ids[i]));
            }

            chunk_results.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
            chunk_results.truncate(k);
            chunk_results
        })
        .collect();

    let mut all: Vec<(f64, u64)> = partial_results.into_iter().flatten().collect();
    all.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
    all.truncate(k);
    all.sort_by(|a, b| a.0.total_cmp(&b.0));

    all.into_iter()
        .map(|(dist_sq, id)| SearchResult {
            id,
            distance: dist_sq.sqrt(),
        })
        .collect()
}

impl VectorStorage {
    fn new() -> Self {
        Self {
            ids: Vec::with_capacity(1_000_000),
            vectors: Vec::with_capacity(1_000_000 * 128),
            count: 0,
        }
    }

    fn insert(&mut self, id: u64, vector: Vec<f32>) {
        assert_eq!(vector.len(), 128, "Vector must be 128-dimensional");
        self.ids.push(id);
        self.vectors.extend_from_slice(&vector);
        self.count += 1;
    }

    fn bulk_insert(&mut self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        self.ids.reserve(count);
        self.vectors.reserve(count * 128);
        for (id, vec) in vectors {
            self.insert(id, vec);
        }
        count
    }
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            storage: RwLock::new(VectorStorage::new()),
            index: RwLock::new(None),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        self.storage.write().unwrap().insert(id, vector);
        *self.index.write().unwrap() = None;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = self.storage.write().unwrap().bulk_insert(vectors);
        *self.index.write().unwrap() = None;
        count
    }

    fn try_build_index(&self) {
        if self.index.read().unwrap().is_some() {
            return;
        }

        let storage = self.storage.read().unwrap();
        let n = storage.count;
        if n < 10000 {
            return;
        }

        let num_centroids = 2048.min(n / 10).max(10);
        let nprobe = 64.min(num_centroids);
        let index = IvfIndex::build(&storage.vectors, n, num_centroids, nprobe);
        drop(storage);

        let mut idx = self.index.write().unwrap();
        if idx.is_none() {
            *idx = Some(Arc::new(index));
        }
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let k = top_k as usize;

        {
            let idx = self.index.read().unwrap();
            if let Some(ref index) = *idx {
                let storage = self.storage.read().unwrap();
                return index.search(query, k, &storage.ids, &storage.vectors);
            }
        }

        self.try_build_index();

        {
            let idx = self.index.read().unwrap();
            if let Some(ref index) = *idx {
                let storage = self.storage.read().unwrap();
                return index.search(query, k, &storage.ids, &storage.vectors);
            }
        }

        let storage = self.storage.read().unwrap();
        brute_force_search(query, k, &storage.ids, &storage.vectors, storage.count)
    }
}
