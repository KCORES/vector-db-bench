use crate::api::*;
use crate::distance::l2_distance;
use std::sync::RwLock;
use rayon::prelude::*;
use std::collections::BinaryHeap;
use std::cmp::Ordering;

// Structure to hold a candidate in the min-heap
// We use a min-heap so that the largest element is at the root
// When we have k elements and find a better one, we pop the worst
struct Candidate {
    id: u64,
    distance: f64,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        // Reverse ordering for min-heap (largest distance at root)
        other.distance.partial_cmp(&self.distance)
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.partial_cmp(other).unwrap_or(Ordering::Equal)
    }
}

pub struct VectorDB {
    // Store vectors contiguously for better cache performance
    vectors_data: RwLock<Vec<f32>>,
    // Store IDs separately
    ids: RwLock<Vec<u64>>,
    // Dimension of vectors (fixed at 128)
    dim: usize,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            vectors_data: RwLock::new(Vec::new()),
            ids: RwLock::new(Vec::new()),
            dim: 128,
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut data = self.vectors_data.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        
        // Append vector data
        data.extend_from_slice(&vector);
        ids.push(id);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut data = self.vectors_data.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        
        let count = vectors.len();
        for (id, vector) in vectors {
            data.extend_from_slice(&vector);
            ids.push(id);
        }
        
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let data = self.vectors_data.read().unwrap();
        let ids = self.ids.read().unwrap();
        
        let dim = self.dim;
        let n = ids.len();
        let top_k = top_k as usize;
        
        if n == 0 {
            return Vec::new();
        }
        
        // Use parallel iteration with chunks to reduce overhead
        let chunk_size = 4096; // Process vectors in chunks
        
        let local_top_k: Vec<_> = (0..n)
            .collect::<Vec<_>>()
            .par_chunks(chunk_size)
            .map(|chunk| {
                let mut local_heap: BinaryHeap<Candidate> = BinaryHeap::with_capacity(top_k + 1);
                
                for &i in chunk {
                    let start = i * dim;
                    let end = start + dim;
                    let dist = l2_distance(vector, &data[start..end]);
                    
                    if local_heap.len() < top_k {
                        local_heap.push(Candidate { id: ids[i], distance: dist });
                    } else if let Some(mut worst) = local_heap.peek_mut() {
                        if dist < worst.distance {
                            *worst = Candidate { id: ids[i], distance: dist };
                        }
                    }
                }
                
                local_heap.into_vec()
            })
            .collect();
        
        // Merge all local heaps
        let mut final_heap: BinaryHeap<Candidate> = BinaryHeap::with_capacity(top_k + 1);
        
        for mut local in local_top_k {
            for candidate in local.drain(..) {
                if final_heap.len() < top_k {
                    final_heap.push(candidate);
                } else if let Some(mut worst) = final_heap.peek_mut() {
                    if candidate.distance < worst.distance {
                        *worst = candidate;
                    }
                }
            }
        }
        
        // Convert to sorted vec (ascending by distance)
        let mut results: Vec<SearchResult> = final_heap
            .into_iter()
            .map(|c| SearchResult {
                id: c.id,
                distance: c.distance,
            })
            .collect();
        
        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        results
    }
}
