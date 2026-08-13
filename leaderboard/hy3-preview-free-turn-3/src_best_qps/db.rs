use crate::api::*;
use crate::distance::l2_distance;
use std::sync::RwLock;

const DIM: usize = 128;

pub struct VectorDB {
    data: RwLock<VectorData>,
}

struct VectorData {
    ids: Vec<u64>,
    vectors: Vec<f32>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            data: RwLock::new(VectorData {
                ids: Vec::new(),
                vectors: Vec::new(),
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut data = self.data.write().unwrap();
        data.ids.push(id);
        data.vectors.extend_from_slice(&vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut data = self.data.write().unwrap();
        let count = vectors.len();
        for (id, vector) in vectors {
            data.ids.push(id);
            data.vectors.extend_from_slice(&vector);
        }
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let data = self.data.read().unwrap();
        let top_k = top_k as usize;
        let num_vectors = data.ids.len();
        
        // Use a binary heap for efficient top-k selection
        use std::collections::BinaryHeap;
        use std::cmp::Ordering;
        
        #[derive(Debug, Clone, Copy)]
        struct HeapEntry {
            distance: f64,
            index: usize,
        }
        
        impl PartialEq for HeapEntry {
            fn eq(&self, other: &Self) -> bool {
                self.distance == other.distance
            }
        }
        
        impl Eq for HeapEntry {}
        
        impl PartialOrd for HeapEntry {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                // Max-heap: larger distance is "greater"
                self.distance.partial_cmp(&other.distance)
            }
        }
        
        impl Ord for HeapEntry {
            fn cmp(&self, other: &Self) -> Ordering {
                self.partial_cmp(other).unwrap_or(Ordering::Equal)
            }
        }
        
        // Use a min-heap by inverting the comparison
        // We'll use a max-heap but keep the largest (worst) at the top
        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(top_k + 1);
        
        // Compute distances and maintain top-k
        for i in 0..num_vectors {
            let offset = i * DIM;
            let v = &data.vectors[offset..offset + DIM];
            let distance = l2_distance(vector, v);
            
            if heap.len() < top_k {
                heap.push(HeapEntry { distance, index: i });
            } else if let Some(top) = heap.peek() {
                if distance < top.distance {
                    heap.pop();
                    heap.push(HeapEntry { distance, index: i });
                }
            }
        }
        
        // Convert to results and sort by distance
        let mut results: Vec<SearchResult> = heap
            .into_sorted_vec()
            .into_iter()
            .map(|entry| SearchResult {
                id: data.ids[entry.index],
                distance: entry.distance,
            })
            .collect();
        
        // Reverse because into_sorted_vec gives ascending order for min-heap behavior
        // Actually, BinaryHeap::into_sorted_vec() returns in ascending order for max-heap
        // Since we used a max-heap with distance, the largest distance comes first
        // We need to reverse it
        results.reverse();
        
        results
    }
}
