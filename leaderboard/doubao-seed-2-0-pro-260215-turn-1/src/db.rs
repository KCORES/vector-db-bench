use crate::api::*;
use crate::distance::l2_distance;
use std::collections::BinaryHeap;
use std::sync::RwLock;
use ordered_float::OrderedFloat;
use rayon::prelude::*;

pub struct VectorDB {
    // (ids, concatenated 128-dim vectors)
    data: RwLock<(Vec<u64>, Vec<f32>)>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            data: RwLock::new((Vec::new(), Vec::new())),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        debug_assert_eq!(vector.len(), 128, "Vector must be 128-dimensional");
        let mut data = self.data.write().unwrap();
        data.0.push(id);
        data.1.extend(vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        if count == 0 {
            return 0;
        }
        let mut data = self.data.write().unwrap();
        data.0.reserve(count);
        data.1.reserve(count * 128);
        for (id, vec) in vectors {
            debug_assert_eq!(vec.len(), 128, "Vector must be 128-dimensional");
            data.0.push(id);
            data.1.extend(vec);
        }
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        debug_assert_eq!(vector.len(), 128, "Query vector must be 128-dimensional");
        let top_k = top_k as usize;
        if top_k == 0 {
            return Vec::new();
        }
        let guard = self.data.read().unwrap();
        let (ids, vectors) = &*guard;
        let num_vectors = ids.len();
        if num_vectors == 0 {
            return Vec::new();
        }

        // Parallel search: split into chunks, compute top-k per chunk, merge results
        let mut heap = (0..num_vectors)
            .into_par_iter()
            .fold(
                || BinaryHeap::with_capacity(top_k),
                |mut local_heap, i| {
                    let start = i * 128;
                    let end = start + 128;
                    let stored_vec = &vectors[start..end];
                    // SAFETY: Target hardware guarantees AVX-512F support
                    let dist = unsafe { l2_distance(vector, stored_vec) };
                    let ordered_dist = OrderedFloat(dist);

                    if local_heap.len() < top_k {
                        local_heap.push((ordered_dist, ids[i]));
                    } else if ordered_dist < local_heap.peek().unwrap().0 {
                        local_heap.pop();
                        local_heap.push((ordered_dist, ids[i]));
                    }

                    local_heap
                },
            )
            .reduce(
                || BinaryHeap::with_capacity(top_k),
                |mut a, mut b| {
                    // Merge all elements from b into a, keeping only top-k elements
                    while let Some((dist, id)) = b.pop() {
                        if a.len() < top_k {
                            a.push((dist, id));
                        } else if dist < a.peek().unwrap().0 {
                            a.pop();
                            a.push((dist, id));
                        }
                    }
                    a
                },
            );

        // Convert heap to sorted results (ascending order)
        let mut results = Vec::with_capacity(heap.len());
        while let Some((dist, id)) = heap.pop() {
            results.push(SearchResult {
                id,
                distance: dist.0,
            });
        }
        results.reverse();
        results
    }
}
