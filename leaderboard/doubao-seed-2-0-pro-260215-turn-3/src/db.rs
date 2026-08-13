use crate::api::SearchResult;
use crate::distance::l2_squared_ptr;
use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
use std::collections::BinaryHeap;
use std::sync::RwLock;

struct Storage {
    ids: Vec<u64>,
    vectors: Vec<f32>, // Contiguous storage: [v0_0, v0_1, ..., v0_127, v1_0, ...]
}

pub struct VectorDB {
    storage: RwLock<Storage>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            storage: RwLock::new(Storage {
                ids: Vec::new(),
                vectors: Vec::new(),
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        debug_assert_eq!(vector.len(), 128, "Vector must be 128-dimensional");
        let mut storage = self.storage.write().expect("RwLock poisoned");
        storage.ids.push(id);
        storage.vectors.extend(vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        if count == 0 {
            return 0;
        }

        let mut storage = self.storage.write().expect("RwLock poisoned");

        // Pre-reserve space to avoid multiple reallocations
        storage.ids.reserve(count);
        storage.vectors.reserve(count * 128);

        for (id, vec) in vectors {
            debug_assert_eq!(vec.len(), 128, "Vector must be 128-dimensional");
            storage.ids.push(id);
            storage.vectors.extend(vec);
        }

        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let storage = self.storage.read().expect("RwLock poisoned");

        let top_k = top_k as usize;
        let num_vectors = storage.ids.len();
        if top_k == 0 || num_vectors == 0 {
            return Vec::new();
        }

        debug_assert_eq!(query.len(), 128, "Query must be 128-dimensional");
        debug_assert_eq!(
            storage.vectors.len(),
            num_vectors * 128,
            "Vectors storage is corrupted"
        );

        let query_ptr = query.as_ptr();
        let vectors_ptr = storage.vectors.as_ptr();
        let ids = &storage.ids[..];

        // Max-heap to track the top k smallest squared distances.
        // We store the bitwise representation of the f32 squared distance as u32,
        // which preserves ordering for non-negative floats (our case).
        let mut heap = BinaryHeap::with_capacity(top_k + 1);

        for i in 0..num_vectors {
            // Prefetch the next vector to L1 cache to hide memory latency
            if i + 1 < num_vectors {
                let prefetch_addr = unsafe { vectors_ptr.add((i + 1) * 128) };
                unsafe {
                    _mm_prefetch::<_MM_HINT_T0>(prefetch_addr as *const i8);
                }
            }

            let vec_ptr = unsafe { vectors_ptr.add(i * 128) };
            let dist_sq = unsafe { l2_squared_ptr(query_ptr, vec_ptr) };
            // Convert to u32 bits (preserves order for non-negative f32)
            let dist_bits = dist_sq.to_bits();

            if heap.len() < top_k {
                heap.push((dist_bits, ids[i]));
            } else if dist_bits < heap.peek().unwrap().0 {
                heap.pop();
                heap.push((dist_bits, ids[i]));
            }
        }

        // Convert heap to sorted results (ascending distance)
        let mut results = Vec::with_capacity(top_k);
        while let Some((dist_bits, id)) = heap.pop() {
            let dist_sq = f32::from_bits(dist_bits);
            let dist = dist_sq.sqrt() as f64;
            results.push(SearchResult { id, distance: dist });
        }
        results.reverse();
        results
    }
}
