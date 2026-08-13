use crate::api::*;
use crate::distance::{l2_distance};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

/// Approximate Nearest Neighbor search using Locality Sensitive Hashing (LSH)
/// with random projections
pub struct VectorDB {
    // All vectors stored
    data: Arc<RwLock<Vec<(u64, Vec<f32>)>>>,
    
    // Map ID to index
    id_to_index: Arc<RwLock<HashMap<u64, usize>>>,
    
    // LSH index - hash tables with random projections
    lsh_index: Arc<RwLock<Option<Vec<HashMap<u64, Vec<usize>>>>>>,
    
    // Random projection vectors
    projections: Arc<RwLock<Option<Vec<Vec<f32>>>>>,
    
    // Number of hash tables
    num_tables: usize,
    
    // Hash function size  
    hash_size: usize,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            data: Arc::new(RwLock::new(Vec::with_capacity(1_000_000))),
            id_to_index: Arc::new(RwLock::new(HashMap::new())),
            lsh_index: Arc::new(RwLock::new(None)),
            projections: Arc::new(RwLock::new(None)),
            num_tables: 10,
            hash_size: 20,
        }
    }

    /// Build LSH index after bulk insertion
    fn build_lsh_index(&self, data: &[(u64, Vec<f32>)]) {
        use rand::{Rng, SeedableRng};
        use rand::rngs::StdRng;
        
        if data.is_empty() {
            return;
        }
        
        let mut rng = StdRng::from_entropy();
        
        // Generate random projection vectors
        let mut projections = Vec::with_capacity(self.num_tables);
        for _ in 0..self.num_tables {
            let proj: Vec<f32> = (0..128).map(|_| rng.gen_range(-1.0..1.0)).collect();
            projections.push(proj);
        }
        
        // Build hash tables
        let mut tables = Vec::with_capacity(self.num_tables);
        
        for proj in &projections {
            let mut table = HashMap::new();
            
            for (idx, (_, vector)) in data.iter().enumerate() {
                let hash = self.compute_hash(vector, proj);
                table.entry(hash)
                     .or_insert_with(Vec::new)
                     .push(idx);
            }
            
            tables.push(table);
        }
        
        // Atomically update the index
        *self.lsh_index.write().unwrap() = Some(tables);
        *self.projections.write().unwrap() = Some(projections);
    }
    
    /// Compute hash using random projection
    fn compute_hash(&self, vector: &[f32], projection: &[f32]) -> u64 {
        let mut hash: u64 = 0;
        
        // Use first hash_size bits
        for i in 0..self.hash_size {
            let mut dot = 0.0f32;
            // Simple dot product with rotation based on bit position
            for j in 0..128 {
                dot += vector[j] * projection[(j + i) % 128];
            }
            
            if dot > 0.0 {
                hash |= 1 << (i % 64);
            }
        }
        
        hash
    }
    
    /// Brute force search (used for small datasets or as fallback)
    fn brute_force_search(&self, query: &[f32], k: usize, data: &[(u64, Vec<f32>)]) -> Vec<SearchResult> {
        let mut results: Vec<(u64, f64)> = data
            .par_iter()
            .map(|(id, vector)| (*id, l2_distance(query, vector)))
            .collect();
        
        results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(k);
        
        results
            .into_iter()
            .map(|(id, distance)| SearchResult { id, distance })
            .collect()
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        assert_eq!(vector.len(), 128, "Vector must be 128-dimensional");
        
        let mut data = self.data.write().unwrap();
        let mut id_map = self.id_to_index.write().unwrap();
        
        if let Some(&idx) = id_map.get(&id) {
            data[idx].1 = vector;
        } else {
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
        
        // Build LSH index after bulk insert for performance
        let data_clone = data.clone();
        drop(data);
        drop(id_map);
        self.build_lsh_index(&data_clone);
        
        inserted
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        assert_eq!(query.len(), 128, "Query vector must be 128-dimensional");
        assert!(top_k > 0, "top_k must be greater than 0");
        
        let k = top_k as usize;
        let data = self.data.read().unwrap();
        
        if data.is_empty() || k == 0 {
            return Vec::new();
        }
        
        // For small datasets or when LSH not available, use brute force
        if data.len() < 1000 {
            return self.brute_force_search(query, k, &data);
        }
        
        // Try to use LSH
        let index_guard = self.lsh_index.read().unwrap();
        let proj_guard = self.projections.read().unwrap();
        
        match (&*index_guard, &*proj_guard) {
            (Some(index), Some(projections)) => {
                // Use LSH for approximate search
                let mut candidate_counts: HashMap<usize, u32> = HashMap::new();
                
                // Probe multiple buckets for each hash table
                for (table_idx, table) in index.iter().enumerate() {
                    let proj = &projections[table_idx];
                    let query_hash = self.compute_hash(query, proj);
                    
                    // Probe the query bucket
                    if let Some(indices) = table.get(&query_hash) {
                        for &idx in indices {
                            *candidate_counts.entry(idx).or_insert(0) += 1;
                        }
                    }
                    
                    // If we have enough diverse candidates, stop probing more tables
                    if candidate_counts.len() >= k * 3 {
                        break;
                    }
                }
                
                // If we have too few candidates, fall back to brute force
                if candidate_counts.len() < k {
                    drop(index_guard);
                    drop(proj_guard);
                    return self.brute_force_search(query, k, &data);
                }
                
                // Compute distances for candidates
                let candidates: Vec<usize> = candidate_counts.keys().cloned().collect();
                let mut results: Vec<(u64, f64)> = candidates
                    .par_iter()
                    .map(|&idx| {
                        let (id, vector) = &data[idx];
                        (*id, l2_distance(query, vector))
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
            _ => {
                // LSH not available, fall back to brute force
                drop(index_guard);
                drop(proj_guard);
                self.brute_force_search(query, k, &data)
            }
        }
    }
}