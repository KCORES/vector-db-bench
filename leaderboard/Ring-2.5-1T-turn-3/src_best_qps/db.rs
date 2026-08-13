use crate::api::*;
use crate::distance::{l2_distance};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

pub struct VectorDB {
    data: Arc<RwLock<Vec<(u64, Vec<f32>)>>>,
    id_to_index: Arc<RwLock<HashMap<u64, usize>>>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            data: Arc::new(RwLock::new(Vec::with_capacity(1_000_000))),
            id_to_index: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        assert_eq!(vector.len(), 128, "Vector must be 128-dimensional");
        
        let mut data = self.data.write().unwrap();
        let mut id_map = self.id_to_index.write().unwrap();
        
        // Check if ID already exists
        if let Some(&idx) = id_map.get(&id) {
            // Update existing vector
            data[idx].1 = vector;
        } else {
            // Insert new vector
            let idx = data.len();
            data.push((id, vector));
            id_map.insert(id, idx);
        }
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut data = self.data.write().unwrap();
        let mut id_map = self.id_to_index.write().unwrap();
        let mut inserted = 0;
        
        for (id, vector) in vectors {
            assert_eq!(vector.len(), 128, "Vector must be 128-dimensional");
            
            if let Some(&idx) = id_map.get(&id) {
                data[idx].1 = vector;
            } else {
                let idx = data.len();
                data.push((id, vector));
                id_map.insert(id, idx);
                inserted += 1;
            }
        }
        
        inserted
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        assert_eq!(query.len(), 128, "Query vector must be 128-dimensional");
        assert!(top_k > 0, "top_k must be greater than 0");
        
        let data = self.data.read().unwrap();
        let k = top_k as usize;
        
        if data.is_empty() || k == 0 {
            return Vec::new();
        }
        
        // Parallel distance computation using rayon
        let mut results: Vec<(u64, f64)> = data
            .par_iter()
            .map(|(id, vector)| {
                let distance = l2_distance(query, vector);
                (*id, distance)
            })
            .collect();
        
        // Sort and take top-k
        results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(k);
        
        results
            .into_iter()
            .map(|(id, distance)| SearchResult { id, distance })
            .collect()
    }
}