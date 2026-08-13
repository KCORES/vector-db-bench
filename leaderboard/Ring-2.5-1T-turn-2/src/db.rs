use crate::api::*;
use crate::distance::l2_distance;
use std::collections::BinaryHeap;
use std::sync::RwLock;

pub struct VectorDB {
    vectors: RwLock<Vec<(u64, Vec<f32>)>>,
}

// Wrapper for f64 to implement Ord (f64 doesn't implement Ord because of NaN)
#[derive(PartialEq, PartialOrd)]
struct OrderedF64(f64);

impl Eq for OrderedF64 {}

impl Ord for OrderedF64 {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.partial_cmp(other).unwrap_or(std::cmp::Ordering::Equal)
    }
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            vectors: RwLock::new(Vec::new()),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut vectors = self.vectors.write().unwrap();
        vectors.push((id, vector));
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut db_vectors = self.vectors.write().unwrap();
        db_vectors.extend(vectors.into_iter());
        db_vectors.len()
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let vectors = self.vectors.read().unwrap();
        let k = top_k as usize;
        let n = vectors.len();

        // Use a max-heap to keep track of the k closest points
        let mut heap = BinaryHeap::with_capacity(k);

        for (id, v) in vectors.iter() {
            let distance = l2_distance(vector, v);
            
            if heap.len() < k {
                heap.push((OrderedF64(distance), *id));
            } else if let Some(&(OrderedF64(max_dist), _)) = heap.peek() {
                if distance < max_dist {
                    heap.pop();
                    heap.push((OrderedF64(distance), *id));
                }
            }
        }

        // Convert heap to sorted results
        let mut results: Vec<(f64, u64)> = heap
            .into_sorted_vec()
            .into_iter()
            .map(|(OrderedF64(d), id)| (d, id))
            .collect();
        
        results.reverse(); // into_sorted_vec gives us reverse order
        results
            .into_iter()
            .map(|(distance, id)| SearchResult { id, distance })
            .collect()
    }
}