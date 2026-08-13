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
        
        // Let's implement an optimized top_k selection with a bounded heap/list
        // to avoid allocating 1,000,000 vector elements.
        let mut best = Vec::with_capacity(k + 1);
        
        for (id, vec) in vectors.iter() {
            let dist = l2_distance(vector, vec);
            if best.len() < k {
                best.push(SearchResult { id: *id, distance: dist });
                if best.len() == k {
                    best.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
                }
            } else if dist < best[k - 1].distance {
                // Binary search or linear scan to insert
                let pos = match best.binary_search_by(|probe| probe.distance.partial_cmp(&dist).unwrap()) {
                    Ok(p) => p,
                    Err(p) => p,
                };
                best.insert(pos, SearchResult { id: *id, distance: dist });
                best.pop();
            }
        }
        
        best
    }
}
