use crate::api::*;
use crate::distance::l2_distance;
use rayon::prelude::*;
use std::collections::BinaryHeap;
use std::sync::RwLock;

/// Wrapper for f64 that implements Ord for use in BinaryHeap.
#[derive(Clone, Copy, PartialEq)]
struct OrdF64(f64);

impl Eq for OrdF64 {}

impl PartialOrd for OrdF64 {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdF64 {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .partial_cmp(&other.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    }
}

/// Internal data storage: IDs and flat vector array (AoS layout).
struct DBData {
    ids: Vec<u64>,
    /// Flat array: [v0_d0, v0_d1, ..., v0_d127, v1_d0, v1_d1, ..., v1_d127, ...]
    vectors: Vec<f32>,
}

pub struct VectorDB {
    data: RwLock<DBData>,
}

impl VectorDB {
    pub fn new() -> Self {
        // Limit rayon to 4 threads to match our pinned cores
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build_global()
            .ok();

        VectorDB {
            data: RwLock::new(DBData {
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
        data.ids.reserve(count);
        data.vectors.reserve(count * 128);
        for (id, vector) in vectors {
            data.ids.push(id);
            data.vectors.extend_from_slice(&vector);
        }
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let data = self.data.read().unwrap();
        let k = top_k as usize;
        let n = data.ids.len();

        if n == 0 || k == 0 {
            return Vec::new();
        }

        // Parallel scan with per-thread max-heaps of size k.
        // Each heap keeps the k smallest distances seen so far (max-heap: largest at top).
        // When heap is full, only insert if new distance < current max.
        let heap: BinaryHeap<(OrdF64, usize)> = data
            .vectors
            .par_chunks_exact(128)
            .enumerate()
            .fold(
                || BinaryHeap::with_capacity(k + 1),
                |mut heap, (idx, chunk)| {
                    let dist = l2_distance(chunk, vector);
                    if heap.len() < k {
                        heap.push((OrdF64(dist), idx));
                    } else if dist < heap.peek().unwrap().0 .0 {
                        // New distance is smaller than current worst — replace it
                        heap.pop();
                        heap.push((OrdF64(dist), idx));
                    }
                    heap
                },
            )
            .reduce(
                || BinaryHeap::with_capacity(k + 1),
                |mut a, b| {
                    for (OrdF64(d), idx) in b {
                        if a.len() < k {
                            a.push((OrdF64(d), idx));
                        } else if d < a.peek().unwrap().0 .0 {
                            a.pop();
                            a.push((OrdF64(d), idx));
                        }
                    }
                    a
                },
            );

        // Convert heap to sorted results (ascending by distance)
        let mut results: Vec<SearchResult> = heap
            .into_iter()
            .map(|(OrdF64(d), i)| SearchResult {
                id: data.ids[i],
                distance: d,
            })
            .collect();
        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        results
    }
}
