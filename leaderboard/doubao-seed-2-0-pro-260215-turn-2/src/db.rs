use crate::api::*;
use std::sync::RwLock;
use ordered_float::OrderedFloat;
use std::collections::BinaryHeap;
use rayon::prelude::*;
use aligned_vec::AlignedVec;

struct Inner {
    ids: Vec<u64>,
    vectors: AlignedVec<f32, 64>, // Aligned to 64 bytes for AVX-512 aligned loads
}

pub struct VectorDB {
    inner: RwLock<Inner>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(Inner {
                ids: Vec::new(),
                vectors: AlignedVec::new(),
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        assert_eq!(vector.len(), 128, "Vector must be 128-dimensional");
        let mut inner = self.inner.write().expect("RwLock write failed");
        inner.ids.push(id);
        inner.vectors.extend(vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        if count == 0 {
            return 0;
        }
        let mut inner = self.inner.write().expect("RwLock write failed");
        // Pre-allocate space to avoid repeated reallocations
        inner.ids.reserve(count);
        inner.vectors.reserve(count * 128);
        for (id, vec) in vectors {
            assert_eq!(vec.len(), 128, "Vector must be 128-dimensional");
            inner.ids.push(id);
            inner.vectors.extend(vec);
        }
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        assert_eq!(query.len(), 128, "Query vector must be 128-dimensional");
        let top_k = top_k as usize;
        if top_k == 0 {
            return Vec::new();
        }
        let inner = self.inner.read().expect("RwLock read failed");
        let num_vectors = inner.ids.len();
        if num_vectors == 0 {
            return Vec::new();
        }
        // Parallel search: split vectors into chunks, compute top-k per chunk, merge results
        let mut heap = inner.vectors.par_chunks(128)
            .zip(inner.ids.par_iter())
            .fold(
                || BinaryHeap::with_capacity(top_k),
                |mut heap, (vec, &id)| {
                    let squared_dist = crate::distance::l2_squared(query, vec);
                    let dist_ordered = OrderedFloat(squared_dist);
                    if heap.len() < top_k {
                        heap.push((dist_ordered, id));
                    } else if dist_ordered < heap.peek().unwrap().0 {
                        heap.pop();
                        heap.push((dist_ordered, id));
                    }
                    heap
                }
            )
            .reduce(
                || BinaryHeap::with_capacity(top_k),
                |mut merged_heap, heap| {
                    for (dist, id) in heap {
                        if merged_heap.len() < top_k {
                            merged_heap.push((dist, id));
                        } else if dist < merged_heap.peek().unwrap().0 {
                            merged_heap.pop();
                            merged_heap.push((dist, id));
                        }
                    }
                    merged_heap
                }
            );
        // Convert heap to sorted results (ascending order), compute actual L2 distance (sqrt)
        let mut results = Vec::with_capacity(heap.len());
        while let Some((squared_dist, id)) = heap.pop() {
            results.push(SearchResult {
                id,
                distance: squared_dist.0.sqrt(),
            });
        }
        // Heap pops largest first, reverse to get ascending order
        results.reverse();
        results
    }
}
