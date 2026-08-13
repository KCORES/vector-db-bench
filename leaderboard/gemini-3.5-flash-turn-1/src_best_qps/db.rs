use crate::api::*;
use crate::distance::l2_distance;
use parking_lot::RwLock;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

pub struct VectorDB {
    // Basic brute force implementation first to test everything works
    data: RwLock<Vec<(u64, Vec<f32>)>>,
}

#[derive(PartialEq)]
struct SearchResultHeapItem {
    id: u64,
    distance: f64,
}

impl Eq for SearchResultHeapItem {}

impl Ord for SearchResultHeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // We want a Max-Heap by default, so we want to keep the SMALLEST distances when we pop maximum distances.
        // Thus, the item with the LARGEST distance is the "maximum" item so we can pop it.
        self.distance.partial_cmp(&other.distance).unwrap_or(Ordering::Equal)
    }
}

impl PartialOrd for SearchResultHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            data: RwLock::new(Vec::with_capacity(1_000_000)),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        assert_eq!(vector.len(), 128);
        self.data.write().push((id, vector));
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        for (_, v) in &vectors {
            assert_eq!(v.len(), 128);
        }
        let count = vectors.len();
        self.data.write().extend(vectors);
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let data = self.data.read();
        if data.is_empty() {
            return Vec::new();
        }

        // We can do standard modern parallel scan with rayon, or a fast single-threaded/multi-threaded scan.
        // Since we have 4 cores, we can parallelize.
        let top_k = top_k as usize;

        // Perform parallel/serial brute force search
        // We can split data or use rayon if it's large.
        // Let's implement a simple chunked approach.
        let chunk_size = 4096;
        let mut results: Vec<SearchResultHeapItem> = data
            .par_chunks(chunk_size)
            .map(|chunk| {
                let mut heap: BinaryHeap<SearchResultHeapItem> = BinaryHeap::with_capacity(top_k);
                for (id, vec) in chunk {
                    let d = l2_distance(vector, vec);
                    if heap.len() < top_k {
                        heap.push(SearchResultHeapItem { id: *id, distance: d });
                    } else if d < heap.peek().unwrap().distance {
                        heap.pop();
                        heap.push(SearchResultHeapItem { id: *id, distance: d });
                    }
                }
                heap.into_vec()
            })
            .reduce(
                || Vec::with_capacity(top_k),
                |mut a, b| {
                    if a.is_empty() {
                        return b;
                    }
                    if b.is_empty() {
                        return a;
                    }
                    // Merge two heaps/vecs into one of max-size top_k
                    let mut heap: BinaryHeap<SearchResultHeapItem> = BinaryHeap::from(a);
                    for item in b {
                        if heap.len() < top_k {
                            heap.push(item);
                        } else if item.distance < heap.peek().unwrap().distance {
                            heap.pop();
                            heap.push(item);
                        }
                    }
                    heap.into_vec()
                },
            );

        results.sort_unstable_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap_or(Ordering::Equal));
        results
            .into_iter()
            .map(|item| SearchResult {
                id: item.id,
                distance: item.distance,
            })
            .collect()
    }
}
