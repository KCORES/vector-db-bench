use crate::api::*;
use rayon::prelude::*;
use std::sync::RwLock;

pub struct VectorDB {
    ids: RwLock<Vec<u64>>,
    // Store vectors as flat array for better cache locality: [v1_0, v1_1, ..., v1_127, v2_0, ...]
    vectors: RwLock<Vec<f32>>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            ids: RwLock::new(Vec::new()),
            vectors: RwLock::new(Vec::new()),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut ids = self.ids.write().unwrap();
        let mut vectors = self.vectors.write().unwrap();
        ids.push(id);
        vectors.extend(vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut ids = self.ids.write().unwrap();
        let mut vecs = self.vectors.write().unwrap();
        
        for (id, vector) in vectors {
            ids.push(id);
            vecs.extend(vector);
        }
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let ids = self.ids.read().unwrap();
        let vectors = self.vectors.read().unwrap();
        let dim = 128;
        let n = ids.len();
        
        // Use a more efficient approach: compute distances and use partial sort
        let results: Vec<(u64, f64)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let start = i * dim;
                let end = start + dim;
                let dist = l2_distance_flat(query, &vectors[start..end]);
                (ids[i], dist)
            })
            .collect();
        
        // Convert to Vec for sorting
        let mut results = results;
        
        // Use select_nth_unstable_by for top-k instead of full sort when k << n
        let top_k = top_k as usize;
        if top_k < results.len() {
            results.select_nth_unstable_by(top_k, |a, b| a.1.partial_cmp(&b.1).unwrap());
            results.truncate(top_k);
            results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        } else {
            results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        }
        
        // Convert to SearchResult
        results.into_iter().map(|(id, distance)| SearchResult { id, distance }).collect()
    }
}

#[inline]
fn l2_distance_flat(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0_f64;
    for i in 0..a.len() {
        let diff = (a[i] - b[i]) as f64;
        sum += diff * diff;
    }
    sum.sqrt()
}
