use crate::api::*;
use crate::distance::l2_distance_128_unchecked;
use parking_lot::RwLock;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

pub struct VectorDB {
    state: RwLock<DBState>,
}

struct DBState {
    ids: Vec<u64>,
    vectors: Vec<f32>, // contiguous N * 128
}

#[derive(PartialEq)]
struct SearchResultHeapItem {
    id: u64,
    distance: f32,
}

impl Eq for SearchResultHeapItem {}

impl Ord for SearchResultHeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance.partial_cmp(&other.distance).unwrap_or(Ordering::Equal)
    }
}

impl PartialOrd for SearchResultHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

// Wrapper structure to safely send pointers across threads
#[derive(Copy, Clone)]
struct SendPtr<T>(*const T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            state: RwLock::new(DBState {
                ids: Vec::with_capacity(1_000_000),
                vectors: Vec::with_capacity(1_000_000 * 128),
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        assert_eq!(vector.len(), 128);
        let mut state = self.state.write();
        state.ids.push(id);
        state.vectors.extend(vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut state = self.state.write();
        for (id, vector) in vectors {
            assert_eq!(vector.len(), 128);
            state.ids.push(id);
            state.vectors.extend(vector);
        }
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let state = self.state.read();
        let num_vectors = state.ids.len();
        if num_vectors == 0 {
            return Vec::new();
        }

        let top_k = top_k as usize;
        let query_ptr = SendPtr(vector.as_ptr());
        let vectors_ptr = SendPtr(state.vectors.as_ptr());
        let ids_ptr = SendPtr(state.ids.as_ptr());

        // Let's divide work into chunks
        let chunk_size = 8192;
        let num_chunks = (num_vectors + chunk_size - 1) / chunk_size;

        let results: Vec<SearchResultHeapItem> = (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let mut heap: BinaryHeap<SearchResultHeapItem> = BinaryHeap::with_capacity(top_k);
                let start_idx = chunk_idx * chunk_size;
                let end_idx = (start_idx + chunk_size).min(num_vectors);

                let qp: *const f32 = query_ptr.0;
                let vp: *const f32 = vectors_ptr.0;
                let ip: *const u64 = ids_ptr.0;

                for i in start_idx..end_idx {
                    unsafe {
                        let vec_ptr = vp.add(i * 128);
                        let d = l2_distance_128_unchecked(qp, vec_ptr);
                        if heap.len() < top_k {
                            heap.push(SearchResultHeapItem {
                                id: *ip.add(i),
                                distance: d,
                            });
                        } else if d < heap.peek().unwrap().distance {
                            heap.pop();
                            heap.push(SearchResultHeapItem {
                                id: *ip.add(i),
                                distance: d,
                            });
                        }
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
                    let mut heap = BinaryHeap::from(a);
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

        let mut sorted_results = results;
        sorted_results.sort_unstable_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap_or(Ordering::Equal));

        sorted_results
            .into_iter()
            .map(|item| SearchResult {
                id: item.id,
                distance: item.distance as f64,
            })
            .collect()
    }
}
