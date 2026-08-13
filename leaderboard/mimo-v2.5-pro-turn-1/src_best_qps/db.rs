use crate::api::*;
use crate::distance::l2_distance;
use rayon::prelude::*;
use std::collections::BinaryHeap;
use std::sync::RwLock;

const DIM: usize = 128;

struct DBState {
    ids: Vec<u64>,
    vectors: Vec<f32>, // flat: each vector is DIM consecutive f32s
}

pub struct VectorDB {
    state: RwLock<DBState>,
}

/// Wrapper for f64 that implements Ord (NaN treated as greater than everything)
#[derive(Clone, Copy, PartialEq)]
struct OrdF64(f64);

impl Eq for OrdF64 {}

impl PartialOrd for OrdF64 {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdF64 {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .partial_cmp(&other.0)
            .unwrap_or(std::cmp::Ordering::Greater)
    }
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            state: RwLock::new(DBState {
                ids: Vec::new(),
                vectors: Vec::new(),
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut state = self.state.write().unwrap();
        state.ids.push(id);
        state.vectors.extend_from_slice(&vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut state = self.state.write().unwrap();
        state.ids.reserve(count);
        state.vectors.reserve(count * DIM);
        for (id, vector) in vectors {
            state.ids.push(id);
            state.vectors.extend_from_slice(&vector);
        }
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let state = self.state.read().unwrap();
        let n = state.ids.len();
        let k = top_k as usize;

        if n == 0 {
            return Vec::new();
        }

        let ids = &state.ids[..];
        let vectors = &state.vectors[..];

        // Parallel search across chunks
        let num_threads = rayon::current_num_threads().max(1);
        let chunk_size = ((n + num_threads - 1) / num_threads).max(1);

        let local_results: Vec<Vec<(OrdF64, u64)>> = vectors
            .par_chunks(chunk_size * DIM)
            .zip(ids.par_chunks(chunk_size))
            .map(|(vec_chunk, id_chunk)| {
                let mut heap: BinaryHeap<(OrdF64, u64)> = BinaryHeap::with_capacity(k + 1);

                for (vec_slice, &id) in vec_chunk.chunks_exact(DIM).zip(id_chunk.iter()) {
                    let dist = OrdF64(l2_distance(query, vec_slice));
                    if heap.len() < k {
                        heap.push((dist, id));
                    } else {
                        let top = heap.peek().unwrap();
                        if (dist, id) < *top {
                            *heap.peek_mut().unwrap() = (dist, id);
                        }
                    }
                }

                heap.into_sorted_vec()
            })
            .collect();

        // Merge all local top-k results
        let mut global_heap: BinaryHeap<(OrdF64, u64)> = BinaryHeap::with_capacity(k + 1);
        for chunk_results in local_results {
            for item in chunk_results {
                if global_heap.len() < k {
                    global_heap.push(item);
                } else {
                    let top = global_heap.peek().unwrap();
                    if item < *top {
                        *global_heap.peek_mut().unwrap() = item;
                    }
                }
            }
        }

        // into_sorted_vec returns ascending order (smallest first)
        let sorted = global_heap.into_sorted_vec();

        sorted
            .into_iter()
            .map(|(dist, id)| SearchResult {
                id,
                distance: dist.0,
            })
            .collect()
    }
}
