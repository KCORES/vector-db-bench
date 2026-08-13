use crate::api::*;
use crate::distance::l2_distance_sq;
use rayon::prelude::*;
use std::sync::RwLock;

pub struct VectorDB {
    storage: RwLock<Storage>,
}

struct Storage {
    ids: Vec<u64>,
    vectors: Vec<f32>, // flat layout: 128 floats per vector, contiguous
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
        let mut s = self.storage.write().unwrap();
        s.ids.push(id);
        s.vectors.extend_from_slice(&vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut s = self.storage.write().unwrap();
        let count = vectors.len();
        s.ids.reserve(count);
        s.vectors.reserve(count * 128);
        for (id, vec) in vectors {
            s.ids.push(id);
            s.vectors.extend_from_slice(&vec);
        }
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let s = self.storage.read().unwrap();
        let n = s.ids.len();
        let top_k = top_k as usize;

        if n == 0 {
            return Vec::new();
        }

        let k = top_k.min(n);

        // Pre-allocate results buffer
        let mut results: Vec<(f64, u64)> = vec![(0.0, 0); n];

        // Process in parallel chunks - large chunks reduce rayon overhead
        let chunk_size = 4096;
        results
            .par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let base = chunk_idx * chunk_size;
                for (j, slot) in chunk.iter_mut().enumerate() {
                    let i = base + j;
                    if i < n {
                        let offset = i * 128;
                        let dist_sq =
                            l2_distance_sq(query, &s.vectors[offset..offset + 128]);
                        *slot = (dist_sq, s.ids[i]);
                    }
                }
            });

        // Select top-k
        if k < n {
            results.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
            results.truncate(k);
        }
        results.sort_by(|a, b| a.0.total_cmp(&b.0));

        results
            .into_iter()
            .map(|(dist_sq, id)| SearchResult {
                id,
                distance: dist_sq.sqrt(),
            })
            .collect()
    }
}
