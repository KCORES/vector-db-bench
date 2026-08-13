use crate::api::*;
use std::collections::HashMap;
use std::sync::RwLock;
use crate::distance::l2_sq_distance;
use rayon::prelude::*;

pub struct VectorDB {
    ids: RwLock<Vec<u64>>,
    vectors: RwLock<Vec<f32>>,
    id_to_index: RwLock<HashMap<u64, usize>>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            ids: RwLock::new(Vec::new()),
            vectors: RwLock::new(Vec::new()),
            id_to_index: RwLock::new(HashMap::new()),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut ids = self.ids.write().unwrap();
        let mut vectors = self.vectors.write().unwrap();
        let mut id_to_index = self.id_to_index.write().unwrap();
        
        if let Some(&index) = id_to_index.get(&id) {
            let start = index * 128;
            vectors[start..start+128].copy_from_slice(&vector);
        } else {
            id_to_index.insert(id, ids.len());
            ids.push(id);
            vectors.extend_from_slice(&vector);
        }
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut ids = self.ids.write().unwrap();
        let mut db_vectors = self.vectors.write().unwrap();
        let mut id_to_index = self.id_to_index.write().unwrap();
        let count = vectors.len();
        
        for (id, vector) in vectors {
            if let Some(&index) = id_to_index.get(&id) {
                let start = index * 128;
                db_vectors[start..start+128].copy_from_slice(&vector);
            } else {
                id_to_index.insert(id, ids.len());
                ids.push(id);
                db_vectors.extend_from_slice(&vector);
            }
        }
        
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let ids = self.ids.read().unwrap();
        let vectors = self.vectors.read().unwrap();
        let top_k = top_k as usize;
        
        // First, collect results with squared distances
        let mut results: Vec<_> = (0..ids.len())
            .into_par_iter()
            .map(|i| {
                let start = i * 128;
                let vector = &vectors[start..start+128];
                (ids[i], l2_sq_distance(vector, query))
            })
            .collect();
        
        // Sort by squared distance ascending
        results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        
        // Take top_k and compute sqrt of distances
        results.truncate(top_k);
        results
            .into_iter()
            .map(|(id, sq_dist)| SearchResult {
                id,
                distance: sq_dist.sqrt(),
            })
            .collect()
    }
}
