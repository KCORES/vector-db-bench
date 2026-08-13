use crate::api::*;
use crate::distance::l2_distance;
use std::sync::RwLock;

pub struct VectorDB {
    vectors: RwLock<Vec<(u64, Vec<f32>)>>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            vectors: RwLock::new(Vec::new()),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut vectors = self.vectors.write().unwrap();
        vectors.push((id, vector));
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let len = vectors.len();
        let mut self_vectors = self.vectors.write().unwrap();
        self_vectors.extend(vectors);
        len
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let vectors = self.vectors.read().unwrap();
        
        let k = top_k as usize;
        if vectors.is_empty() {
            return Vec::new();
        }
        
        let mut results: Vec<SearchResult> = vectors.iter().map(|(id, vec)| {
            SearchResult {
                id: *id,
                distance: l2_distance(vector, vec),
            }
        }).collect();

        // Use select_nth_unstable to find top_k elements in O(N) time
        if results.len() > k {
            results.select_nth_unstable_by(k - 1, |a, b| a.distance.partial_cmp(&b.distance).unwrap());
            results.truncate(k);
        }
        
        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        results
    }
}
