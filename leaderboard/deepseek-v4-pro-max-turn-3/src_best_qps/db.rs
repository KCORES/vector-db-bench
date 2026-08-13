use crate::api::SearchResult;
use crate::distance::l2_distance;
use std::collections::BinaryHeap;
use std::sync::RwLock;

pub struct VectorDB {
    inner: RwLock<VectorDBInner>,
}

struct VectorDBInner {
    ids: Vec<u64>,
    vectors: Vec<f32>, // row-major: vectors[i * 128 + dim]
}

/// Entry in the max-heap for top-k selection.
#[derive(PartialEq)]
struct HeapEntry {
    distance: f64,
    id: u64,
}

impl Eq for HeapEntry {}

impl std::cmp::Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.distance.total_cmp(&other.distance)
    }
}

impl std::cmp::PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: RwLock::new(VectorDBInner {
                ids: Vec::with_capacity(1_000_000),
                vectors: Vec::with_capacity(1_000_000 * 128),
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write().unwrap();
        inner.ids.push(id);
        inner.vectors.extend_from_slice(&vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut inner = self.inner.write().unwrap();
        let count = vectors.len();
        for (id, vec) in vectors {
            inner.ids.push(id);
            inner.vectors.extend_from_slice(&vec);
        }
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let inner = self.inner.read().unwrap();
        let top_k = top_k as usize;
        let n = inner.ids.len();

        // Use a max-heap to keep top-k smallest distances
        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(top_k + 1);

        for (i, chunk) in inner.vectors.chunks(128).enumerate() {
            if i >= n {
                break;
            }
            let dist = l2_distance(query, chunk);
            let entry = HeapEntry {
                distance: dist,
                id: inner.ids[i],
            };

            if heap.len() < top_k {
                heap.push(entry);
            } else if dist < heap.peek().unwrap().distance {
                heap.pop();
                heap.push(entry);
            }
        }

        // Convert heap to sorted vec (ascending distance)
        let mut results: Vec<SearchResult> = heap
            .into_iter()
            .map(|e| SearchResult {
                id: e.id,
                distance: e.distance,
            })
            .collect();
        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        results
    }
}
