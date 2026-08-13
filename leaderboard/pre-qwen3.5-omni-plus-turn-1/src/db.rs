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

    #[inline]
    fn compute_distance_sq(query: &[f32], vec: &[f32]) -> f64 {
        let mut sum = 0.0_f64;
        // Unroll loop by 8
        let mut j = 0;
        while j + 8 <= 128 {
            let d0 = query[j] - vec[j];
            let d1 = query[j+1] - vec[j+1];
            let d2 = query[j+2] - vec[j+2];
            let d3 = query[j+3] - vec[j+3];
            let d4 = query[j+4] - vec[j+4];
            let d5 = query[j+5] - vec[j+5];
            let d6 = query[j+6] - vec[j+6];
            let d7 = query[j+7] - vec[j+7];
            sum += (d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 
                 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7) as f64;
            j += 8;
        }
        sum
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let ids = self.ids.read().unwrap();
        let vectors = self.vectors.read().unwrap();
        let n = ids.len();
        
        // Pre-allocate results vector
        let mut results: Vec<(u64, f64)> = Vec::with_capacity(n);
        
        // Compute distances for all vectors
        for i in 0..n {
            let dist_sq = Self::compute_distance_sq(query, &vectors[i]);
            results.push((ids[i], dist_sq));
        }
        
        // Use partial sort to get top_k smallest elements
        let top_k = top_k as usize;
        if top_k < n {
            results.select_nth_unstable_by(top_k, |a, b| a.1.partial_cmp(&b.1).unwrap());
            results.truncate(top_k);
            // Sort the top_k elements
            results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        } else {
            results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        }
        
        // Convert to SearchResult - apply sqrt for final output
        results.into_iter().map(|(id, dist_sq)| SearchResult { 
            id, 
            distance: dist_sq.sqrt() 
        }).collect()
    }
}
