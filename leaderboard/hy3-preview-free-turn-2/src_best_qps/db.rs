use crate::api::*;
use rayon::prelude::*;
use std::sync::RwLock;

pub struct VectorDB {
    // Store all vectors contiguously in a flat array
    vectors: RwLock<Vec<f32>>,
    ids: RwLock<Vec<u64>>,
    dim: usize,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            vectors: RwLock::new(Vec::new()),
            ids: RwLock::new(Vec::new()),
            dim: 128,
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut vectors = self.vectors.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        vectors.extend_from_slice(&vector);
        ids.push(id);
    }

    pub fn bulk_insert(&self, new_vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut vectors = self.vectors.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        let count = new_vectors.len();
        
        for (id, vector) in new_vectors {
            vectors.extend_from_slice(&vector);
            ids.push(id);
        }
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        use crate::distance::l2_distance;
        
        let vectors = self.vectors.read().unwrap();
        let ids = self.ids.read().unwrap();
        let dim = self.dim;
        let top_k = top_k as usize;
        
        let num_vectors = ids.len();
        
        // Parallel search with chunked processing and local top-k
        let chunk_size = (num_vectors / (rayon::current_num_threads() * 4)).max(1000);
        
        let chunk_results: Vec<Vec<(usize, f64)>> = (0..num_vectors)
            .collect::<Vec<usize>>()
            .par_chunks(chunk_size)
            .map(|chunk| {
                let mut local_top = Vec::with_capacity(top_k + 1);
                
                for &i in chunk {
                    let start = i * dim;
                    let end = start + dim;
                    let v = &vectors[start..end];
                    let dist = l2_distance(query, v);
                    
                    if local_top.len() < top_k {
                        local_top.push((i, dist));
                        if local_top.len() == top_k {
                            // Sort in descending order by distance (max-heap style)
                            local_top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                        }
                    } else if dist < local_top[0].1 {
                        // Replace the largest distance (at index 0 after reverse sort)
                        local_top[0] = (i, dist);
                        // Bubble down to restore heap property
                        let mut idx = 0;
                        let len = local_top.len();
                        while idx < len {
                            let left = 2 * idx + 1;
                            let right = 2 * idx + 2;
                            let mut largest = idx;
                            
                            if left < len && local_top[left].1 > local_top[largest].1 {
                                largest = left;
                            }
                            if right < len && local_top[right].1 > local_top[largest].1 {
                                largest = right;
                            }
                            if largest != idx {
                                local_top.swap(idx, largest);
                                idx = largest;
                            } else {
                                break;
                            }
                        }
                    }
                }
                
                local_top
            })
            .collect();
        
        // Merge all chunk results and find global top-k
        let mut all_results: Vec<SearchResult> = chunk_results
            .into_iter()
            .flatten()
            .map(|(idx, dist)| SearchResult {
                id: ids[idx],
                distance: dist,
            })
            .collect();
        
        // Sort by distance ascending and take top-k
        all_results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        all_results.truncate(top_k);
        all_results
    }
}
