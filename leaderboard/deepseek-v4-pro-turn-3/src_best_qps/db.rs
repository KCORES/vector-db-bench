use crate::api::*;
use crate::distance::l2_distance;
use std::sync::RwLock;

const DIM: usize = 128;

pub struct VectorDB {
    data: RwLock<Vec<f32>>,
    ids: RwLock<Vec<u64>>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            data: RwLock::new(Vec::with_capacity(1_000_000 * DIM)),
            ids: RwLock::new(Vec::with_capacity(1_000_000)),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        assert_eq!(vector.len(), DIM);
        let mut data = self.data.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        data.extend_from_slice(&vector);
        ids.push(id);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut data = self.data.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        for (id, vec) in vectors {
            assert_eq!(vec.len(), DIM);
            data.extend_from_slice(&vec);
            ids.push(id);
        }
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let data = self.data.read().unwrap();
        let ids = self.ids.read().unwrap();

        let n = ids.len();
        if n == 0 {
            return Vec::new();
        }

        let k = (top_k as usize).min(n);

        // Brute-force search with max-heap for top-k
        use std::collections::BinaryHeap;
        use std::cmp::Ordering;

        #[derive(PartialEq)]
        struct HeapEntry {
            distance: f64,
            id: u64,
        }

        impl Eq for HeapEntry {}

        impl Ord for HeapEntry {
            fn cmp(&self, other: &Self) -> Ordering {
                self.distance.total_cmp(&other.distance)
            }
        }

        impl PartialOrd for HeapEntry {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        let mut heap = BinaryHeap::with_capacity(k + 1);

        // Process vectors, avoiding heap push when distance is worse than k-th best
        let mut worst_in_heap: f64 = f64::MAX;

        for i in 0..n {
            let start = i * DIM;
            let vec_slice = &data[start..start + DIM];
            let dist = l2_distance(vector, vec_slice);

            if dist < worst_in_heap {
                heap.push(HeapEntry { distance: dist, id: ids[i] });
                if heap.len() > k {
                    heap.pop();
                    worst_in_heap = heap.peek().map(|e| e.distance).unwrap_or(f64::MAX);
                } else if heap.len() == k {
                    worst_in_heap = heap.peek().map(|e| e.distance).unwrap_or(f64::MAX);
                }
            }
        }

        heap.into_sorted_vec()
            .into_iter()
            .map(|e| SearchResult { id: e.id, distance: e.distance })
            .collect()
    }
}
