use crate::api::*;
use std::collections::HashMap;
use std::sync::RwLock;
use crate::distance::l2_distance;
use rayon::prelude::*;

pub struct VectorDB {
    // Store vectors as a Vec of (id, vector) for cache-friendly iteration
    vectors: RwLock<Vec<(u64, Vec<f32>)>>,
    // Map from id to index in vectors for quick updates
    id_to_index: RwLock<HashMap<u64, usize>>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            vectors: RwLock::new(Vec::new()),
            id_to_index: RwLock::new(HashMap::new()),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut vectors = self.vectors.write().unwrap();
        let mut id_to_index = self.id_to_index.write().unwrap();
        
        if let Some(&index) = id_to_index.get(&id) {
            // Update existing vector
            vectors[index] = (id, vector);
        } else {
            // Insert new vector
            id_to_index.insert(id, vectors.len());
            vectors.push((id, vector));
        }
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut db_vectors = self.vectors.write().unwrap();
        let mut id_to_index = self.id_to_index.write().unwrap();
        let count = vectors.len();
        
        for (id, vector) in vectors {
            if let Some(&index) = id_to_index.get(&id) {
                db_vectors[index] = (id, vector);
            } else {
                id_to_index.insert(id, db_vectors.len());
                db_vectors.push((id, vector));
            }
        }
        
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let vectors = self.vectors.read().unwrap();
        let top_k = top_k as usize;
        
        // Collect all results with rayon, then sort and take top-k
        let mut results: Vec<_> = vectors
            .par_iter()
            .map(|&(id, ref vector)| SearchResult {
                id,
                distance: l2_distance(vector, query),
            })
            .collect();
        
        // Sort by distance ascending
        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        
        // Take top_k
        results.truncate(top_k);
        results
    }
}
