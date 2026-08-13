use crate::api::*;
use crate::distance;
use rayon::prelude::*;
use std::collections::BinaryHeap;
use std::sync::RwLock;

const DIM: usize = 128;

// Wrapper for f64 to use with BinaryHeap
#[derive(Clone, Copy)]
struct DistId(f64, u64);

impl PartialEq for DistId {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0 && self.1 == other.1
    }
}

impl Eq for DistId {}

impl PartialOrd for DistId {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DistId {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.partial_cmp(&other.0)
            .unwrap_or_else(|| std::cmp::Ordering::Equal)
            .then_with(|| self.1.cmp(&other.1))
    }
}

pub struct VectorDB {
    ids: RwLock<Vec<u64>>,
    vectors: RwLock<Vec<f32>>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            ids: RwLock::new(Vec::with_capacity(1_000_000)),
            vectors: RwLock::new(Vec::with_capacity(1_000_000 * DIM)),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut ids = self.ids.write().unwrap();
        let mut vectors = self.vectors.write().unwrap();
        ids.push(id);
        vectors.extend(vector);
    }

    pub fn bulk_insert(&self, new_vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = new_vectors.len();
        let mut ids = self.ids.write().unwrap();
        let mut vectors = self.vectors.write().unwrap();
        ids.reserve(count);
        vectors.reserve(count * DIM);
        for (id, vec) in new_vectors {
            ids.push(id);
            vectors.extend(vec);
        }
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let ids = self.ids.read().unwrap();
        let vectors = self.vectors.read().unwrap();
        
        if ids.is_empty() {
            return Vec::new();
        }

        let k = top_k as usize;
        let count = ids.len();
        
        let heap: BinaryHeap<DistId> = (0..count)
            .into_par_iter()
            .map(|i| {
                let dist = distance::l2_distance_flat(&vectors[i * DIM..], query);
                DistId(dist, ids[i])
            })
            .fold(
                || BinaryHeap::new(),
                |mut heap, dist_id| {
                    if heap.len() < k {
                        heap.push(dist_id);
                    } else if heap.peek() > Some(&dist_id) {
                        heap.pop();
                        heap.push(dist_id);
                    }
                    heap
                },
            )
            .reduce(
                || BinaryHeap::new(),
                |mut a, b| {
                    for dist_id in b {
                        if a.len() < k {
                            a.push(dist_id);
                        } else if a.peek() > Some(&dist_id) {
                            a.pop();
                            a.push(dist_id);
                        }
                    }
                    a
                },
            );

        let mut results: Vec<_> = heap.into_vec();
        results.sort();
        
        results
            .into_iter()
            .take(k)
            .map(|DistId(dist, id)| SearchResult { id, distance: dist })
            .collect()
    }
}
