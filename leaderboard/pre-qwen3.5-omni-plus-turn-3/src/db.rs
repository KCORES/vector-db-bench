use crate::api::*;
use std::sync::RwLock;

pub struct VectorDB {
    // Store vectors as a flat array for better cache locality
    // Each vector is 128 floats = 512 bytes
    ids: RwLock<Vec<u64>>,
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
        let mut ids = self.ids.write().unwrap();
        let mut vecs = self.vectors.write().unwrap();
        let count = vectors.len();
        for (id, vector) in vectors {
            ids.push(id);
            vecs.extend(vector);
        }
        count
    }

    #[inline]
    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let ids = self.ids.read().unwrap();
        let vectors = self.vectors.read().unwrap();
        
        let dim = 128;
        let n = ids.len();
        let top_k = top_k as usize;
        
        // Use a min-heap approach with partial sort
        // First compute all distances
        let mut results: Vec<(u64, f64)> = Vec::with_capacity(n);
        for i in 0..n {
            let id = ids[i];
            let start = i * dim;
            let end = start + dim;
            let dist = l2_distance_inline(query, &vectors[start..end]);
            results.push((id, dist));
        }
        
        // Use select_nth_unstable_by for O(n) partial sort instead of O(n log n) full sort
        if top_k < results.len() {
            results.select_nth_unstable_by(top_k, |a, b| a.1.partial_cmp(&b.1).unwrap());
            results.truncate(top_k);
            // Sort just the top_k elements
            results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        } else {
            results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        }
        
        // Convert to SearchResult
        results.into_iter().map(|(id, distance)| SearchResult { id, distance }).collect()
    }
}

#[inline(always)]
fn l2_distance_inline(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0_f64;
    let len = a.len();
    let mut i = 0;
    
    // Process 8 elements at a time
    while i + 8 <= len {
        let d0 = (a[i] - b[i]) as f64;
        let d1 = (a[i+1] - b[i+1]) as f64;
        let d2 = (a[i+2] - b[i+2]) as f64;
        let d3 = (a[i+3] - b[i+3]) as f64;
        let d4 = (a[i+4] - b[i+4]) as f64;
        let d5 = (a[i+5] - b[i+5]) as f64;
        let d6 = (a[i+6] - b[i+6]) as f64;
        let d7 = (a[i+7] - b[i+7]) as f64;
        sum += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
        i += 8;
    }
    
    // Handle remaining elements
    while i < len {
        let diff = (a[i] - b[i]) as f64;
        sum += diff * diff;
        i += 1;
    }
    
    sum.sqrt()
}
