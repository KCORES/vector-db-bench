use crate::api::*;
use crate::distance::l2_distance_squared;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::RwLock;
use std::cmp::Ordering;

pub struct VectorDB {
    // Contiguous storage: all vectors concatenated together (128 floats each)
    vectors: RwLock<Vec<f32>>,
    // IDs corresponding to each vector (same order as vectors)
    ids: RwLock<Vec<u64>>,
    // Map from id to index in vectors/ids
    id_to_idx: RwLock<HashMap<u64, usize>>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            vectors: RwLock::new(Vec::new()),
            ids: RwLock::new(Vec::new()),
            id_to_idx: RwLock::new(HashMap::new()),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut vectors = self.vectors.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        let mut id_to_idx = self.id_to_idx.write().unwrap();
        
        if let Some(&idx) = id_to_idx.get(&id) {
            // Update existing vector
            let start = idx * 128;
            vectors[start..start + 128].copy_from_slice(&vector);
        } else {
            // Insert new vector
            id_to_idx.insert(id, ids.len());
            ids.push(id);
            vectors.extend_from_slice(&vector);
        }
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut vecs = self.vectors.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        let mut id_to_idx = self.id_to_idx.write().unwrap();
        let count = vectors.len();
        
        for (id, vector) in vectors {
            if let Some(&idx) = id_to_idx.get(&id) {
                let start = idx * 128;
                vecs[start..start + 128].copy_from_slice(&vector);
            } else {
                id_to_idx.insert(id, ids.len());
                ids.push(id);
                vecs.extend_from_slice(&vector);
            }
        }
        
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let vectors = self.vectors.read().unwrap();
        let ids = self.ids.read().unwrap();
        let top_k = top_k as usize;
        
        // Calculate distances in parallel
        let mut distances: Vec<(u64, f64)> = ids
            .par_iter()
            .enumerate()
            .map(|(i, &id)| {
                let start = i * 128;
                let vector = &vectors[start..start + 128];
                (id, l2_distance_squared(query, vector))
            })
            .collect();
        
        // Sort by squared distance
        distances.par_sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
        
        // Take top_k and compute sqrt
        distances
            .into_iter()
            .take(top_k)
            .map(|(id, dist_sq)| SearchResult {
                id,
                distance: dist_sq.sqrt(),
            })
            .collect()
    }
}
