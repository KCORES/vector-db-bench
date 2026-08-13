use crate::api::*;
use crate::distance::l2_sq_distance;
use rayon::prelude::*;
use std::sync::RwLock;

pub struct VectorDB {
    dim: usize,
    data: RwLock<Vec<f32>>,
    ids: RwLock<Vec<u64>>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            dim: 128,
            data: RwLock::new(Vec::new()),
            ids: RwLock::new(Vec::new()),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        debug_assert_eq!(vector.len(), self.dim);
        let mut data = self.data.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        data.extend_from_slice(&vector);
        ids.push(id);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut data = self.data.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        data.reserve(count * self.dim);
        ids.reserve(count);
        for (id, vector) in vectors {
            debug_assert_eq!(vector.len(), self.dim);
            data.extend_from_slice(&vector);
            ids.push(id);
        }
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        debug_assert_eq!(vector.len(), self.dim);
        let top_k = top_k as usize;
        let data = self.data.read().unwrap();
        let ids = self.ids.read().unwrap();
        let n = ids.len();

        if n == 0 {
            return Vec::new();
        }

        let dim = self.dim;

        // Compute SQUARED distances in parallel (no sqrt needed for comparison)
        let results: Vec<(u64, f64)> = ids
            .par_iter()
            .enumerate()
            .map(|(i, &id)| {
                let start = i * dim;
                let vec_i = &data[start..start + dim];
                let sq_dist = l2_sq_distance(vector, vec_i);
                (id, sq_dist)
            })
            .collect();

        // Use select_nth_unstable_by for O(N) top-k selection
        let mut results = results;
        if top_k < results.len() {
            results.select_nth_unstable_by(top_k, |a, b| a.1.total_cmp(&b.1));
            results.truncate(top_k);
            results.sort_by(|a, b| a.1.total_cmp(&b.1));
        } else {
            results.sort_by(|a, b| a.1.total_cmp(&b.1));
        }

        // Only sqrt the top-k distances for the final result
        results
            .into_iter()
            .map(|(id, sq_distance)| SearchResult {
                id,
                distance: sq_distance.sqrt(),
            })
            .collect()
    }
}
