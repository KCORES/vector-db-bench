use crate::api::*;
use std::collections::{BinaryHeap, HashMap};
use std::sync::{Arc, RwLock};
use std::cmp::Ordering;

// For tracking k smallest distances using a max-heap
#[derive(Debug, Clone)]
struct HeapItem {
    distance: f64,
    id: u64,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
    }
}

impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        // For max-heap, we want larger distances to be "less" so they stay on top
        Some(other.distance.partial_cmp(&self.distance).unwrap_or(Ordering::Equal))
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // For max-heap, larger distances should be ordered first
        other.distance.partial_cmp(&self.distance).unwrap_or(Ordering::Equal)
    }
}

pub struct VectorDB {
    // Store vectors indexed by ID
    vectors: Arc<RwLock<HashMap<u64, Vec<f32>>>>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            vectors: Arc::new(RwLock::new(HashMap::with_capacity(1_200_000))),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut store = self.vectors.write().unwrap();
        store.insert(id, vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut store = self.vectors.write().unwrap();
        let mut count = 0;
        for (id, vec) in vectors {
            store.insert(id, vec);
            count += 1;
        }
        count
    }

    pub fn search(&self, query_vec: &[f32], top_k: u32) -> Vec<SearchResult> {
        let store = self.vectors.read().unwrap();
        let k = top_k as usize;
        
        if k == 0 || store.is_empty() {
            return Vec::new();
        }
        
        // Use max-heap to keep k smallest distances
        // Max-heap makes it easy to remove the largest element
        let mut heap = BinaryHeap::with_capacity(k + 1);
        
        for (id, stored_vec) in store.iter() {
            let distance = crate::distance::l2_distance(stored_vec, query_vec);
            
            if heap.len() < k {
                heap.push(HeapItem { distance, id: *id });
            } else {
                // If current distance is smaller than the largest in heap, replace it
                if let Some(top) = heap.peek() {
                    if distance < top.distance {
                        heap.pop();
                        heap.push(HeapItem { distance, id: *id });
                    }
                }
            }
        }
        
        // Convert heap to vector and sort by distance ascending
        let mut results: Vec<_> = heap.into_iter().map(|item| SearchResult {
            id: item.id,
            distance: item.distance,
        }).collect();
        
        // Sort by distance (should be small to large)
        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap_or(Ordering::Equal));
        
        // DEBUG: Print first few results
        #[cfg(debug_assertions)]
        {
            eprintln!("Search returned {} results", results.len());
            if !results.is_empty() {
                eprintln!("  First result: id={}, distance={}", 
                    results[0].id, results[0].distance);
                if results.len() > 1 {
                    eprintln!("  Second result: id={}, distance={}", 
                        results[1].id, results[1].distance);
                }
            }
        }
        
        results
    }
}