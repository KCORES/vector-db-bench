use crate::api::*;
use crate::distance::l2_distance;
use std::sync::RwLock;
use rayon::prelude::*;

pub struct VectorDB {
    // Store vectors contiguously for better cache performance
    // vectors_data contains all vector components in order: vec0[0..128], vec1[0..128], ...
    vectors_data: RwLock<Vec<f32>>,
    // Store IDs separately
    ids: RwLock<Vec<u64>>,
    // Dimension of vectors (fixed at 128)
    dim: usize,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            vectors_data: RwLock::new(Vec::new()),
            ids: RwLock::new(Vec::new()),
            dim: 128,
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut data = self.vectors_data.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        
        // Append vector data
        data.extend_from_slice(&vector);
        ids.push(id);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut data = self.vectors_data.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        
        let count = vectors.len();
        for (id, vector) in vectors {
            data.extend_from_slice(&vector);
            ids.push(id);
        }
        
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let data = self.vectors_data.read().unwrap();
        let ids = self.ids.read().unwrap();
        
        let dim = self.dim;
        let n = ids.len();
        let top_k = top_k as usize;
        
        if n == 0 {
            return Vec::new();
        }
        
        // Compute distances to all vectors
        let mut results: Vec<(usize, f64)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let start = i * dim;
                let end = start + dim;
                let dist = l2_distance(vector, &data[start..end]);
                (i, dist)
            })
            .collect();
        
        // Sort by distance and take top-k
        results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        results.truncate(top_k);
        
        // Convert to SearchResult
        results.into_iter()
            .map(|(idx, dist)| SearchResult {
                id: ids[idx],
                distance: dist,
            })
            .collect()
    }
}
