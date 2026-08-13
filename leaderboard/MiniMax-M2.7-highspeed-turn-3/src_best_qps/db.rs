use crate::api::*;
use crate::distance::l2_distance;
use std::sync::RwLock;
use rayon::prelude::*;

pub struct VectorDB {
    ids: RwLock<Vec<u64>>,
    data: RwLock<Vec<f32>>,
    dim: usize,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            ids: RwLock::new(Vec::with_capacity(1_000_000)),
            data: RwLock::new(Vec::with_capacity(1_000_000 * 128)),
            dim: 128,
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut ids = self.ids.write().unwrap();
        let mut data = self.data.write().unwrap();
        ids.push(id);
        data.extend(vector);
    }

    pub fn bulk_insert(&self, vectors_to_insert: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors_to_insert.len();
        let mut ids = self.ids.write().unwrap();
        let mut data = self.data.write().unwrap();
        ids.reserve(count);
        data.reserve(count * self.dim);
        
        for (id, vector) in vectors_to_insert {
            ids.push(id);
            data.extend(vector);
        }
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let ids = self.ids.read().unwrap();
        let data = self.data.read().unwrap();
        let k = top_k as usize;
        let n = ids.len();
        let dim = self.dim;
        
        // Parallel distance computation
        let mut all_results: Vec<(u64, f64)> = (0..n).into_par_iter().map(|i| {
            let start = i * dim;
            let v = &data[start..start + dim];
            let dist = l2_distance(vector, v);
            (ids[i], dist)
        }).collect();
        
        // Partial sort to get top-k
        if k < all_results.len() {
            all_results.select_nth_unstable_by(k, |a, b| {
                a.1.partial_cmp(&b.1).unwrap()
            });
            all_results.truncate(k);
        }
        
        all_results.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        
        all_results
            .into_iter()
            .map(|(id, distance)| SearchResult { id, distance })
            .collect()
    }
}
