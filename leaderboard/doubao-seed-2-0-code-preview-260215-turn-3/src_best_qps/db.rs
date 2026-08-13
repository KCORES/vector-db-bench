
use crate::api::*;
use crate::distance::l2_distance;
use crate::distance::l2_distance_squared;
use rayon::prelude::*;
use std::collections::BinaryHeap;
use std::sync::RwLock;

#[derive(PartialEq, Debug)]
struct HeapItem {
    distance: f64,
    id: u64,
}

// Implement ordering so that BinaryHeap becomes a max-heap based on distance
impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.distance.partial_cmp(&other.distance)
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.partial_cmp(other).unwrap_or(std::cmp::Ordering::Equal)
    }
}

pub struct VectorDB {
    ids: RwLock<Vec<u64>>,
    data: RwLock<Vec<f32>>,
}

impl VectorDB {
    pub fn new() -> Self {
        // Set rayon thread pool to 4 threads since we have 4 cores
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        rayon::spawn_fifo(|| {}); // Just to initialize the pool?
        VectorDB {
            ids: RwLock::new(Vec::new()),
            data: RwLock::new(Vec::new()),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut ids = self.ids.write().unwrap();
        let mut data = self.data.write().unwrap();
        ids.push(id);
        data.extend(vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut ids = self.ids.write().unwrap();
        let mut data = self.data.write().unwrap();
        let count = vectors.len();
        for (id, v) in vectors {
            ids.push(id);
            data.extend(v);
        }
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let ids = self.ids.read().unwrap();
        let data = self.data.read().unwrap();
        let top_k = top_k as usize;
        if top_k == 0 {
            return vec![];
        }

        // Use a binary heap as a max-heap to keep track of top-k smallest distances
        let mut heap = BinaryHeap::with_capacity(top_k);

        // Process vectors in parallel, collect partial heaps, then merge
        let partial_heaps: Vec<BinaryHeap<HeapItem>> = (0..ids.len())
            .into_par_iter()
            .fold(
                || BinaryHeap::with_capacity(top_k),
                |mut local_heap, i| {
                    let start = i * 128;
                    let end = start + 128;
                    let v = &data[start..end];
                    let distance = l2_distance_squared(v, vector);
                    if local_heap.len() < top_k {
                        local_heap.push(HeapItem { distance, id: ids[i] });
                    } else {
                        // Safe unwrap because we just checked len() >= top_k
                        let top = local_heap.peek().unwrap();
                        if distance < top.distance {
                            local_heap.pop();
                            local_heap.push(HeapItem { distance, id: ids[i] });
                        }
                    }
                    local_heap
                },
            )
            .collect();

        // Merge all partial heaps into the main heap
        for local_heap in partial_heaps {
            for item in local_heap {
                if heap.len() < top_k {
                    heap.push(item);
                } else {
                    let top = heap.peek().unwrap();
                    if item.distance < top.distance {
                        heap.pop();
                        heap.push(item);
                    }
                }
            }
        }

        // Convert heap to sorted vector (smallest first)
        let mut results: Vec<_> = heap.into_iter().collect();
        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());

        // Take square roots for final distances
        results
            .into_iter()
            .map(|item| SearchResult {
                id: item.id,
                distance: item.distance.sqrt(),
            })
            .collect()
    }
}
