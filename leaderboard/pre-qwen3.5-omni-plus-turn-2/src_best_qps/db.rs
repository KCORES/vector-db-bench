use crate::api::*;
use std::sync::RwLock;

pub struct VectorDB {
    ids: RwLock<Vec<u64>>,
    vectors: RwLock<Vec<Vec<f32>>>,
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
        vectors.push(vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut ids = self.ids.write().unwrap();
        let mut vecs = self.vectors.write().unwrap();
        
        for (id, vector) in vectors {
            ids.push(id);
            vecs.push(vector);
        }
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let ids = self.ids.read().unwrap();
        let vectors = self.vectors.read().unwrap();
        
        // Compute distances for all vectors
        let mut results: Vec<(u64, f64)> = ids
            .iter()
            .zip(vectors.iter())
            .map(|(id, vector)| (*id, crate::distance::l2_distance(query, vector)))
            .collect();
        
        // Sort by distance ascending
        results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        
        // Take top_k results
        let top_k = top_k as usize;
        results.truncate(top_k);
        
        // Convert to SearchResult
        results.into_iter().map(|(id, distance)| SearchResult { id, distance }).collect()
    }
}
