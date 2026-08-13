use crate::api::SearchResult;
use crate::distance::l2_distance;
use rayon::prelude::*;
use std::sync::RwLock;

pub struct VectorDB {
    inner: RwLock<Inner>,
}

struct Inner {
    ids: Vec<u64>,
    vectors: Vec<f32>, // flat storage: vectors[i * 128 .. (i+1) * 128]
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: RwLock::new(Inner {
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

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let inner = self.inner.read().unwrap();
        let n = inner.ids.len();
        let top_k = top_k as usize;

        if n == 0 {
            return Vec::new();
        }

        // Parallel scan over all vectors using rayon
        // Use large chunks for better cache utilization per thread
        let num_threads = rayon::current_num_threads();
        let chunk_size = ((n + num_threads - 1) / num_threads).max(1024);

        let chunk_results: Vec<Vec<(f64, u64)>> = inner
            .ids
            .par_chunks(chunk_size)
            .zip(inner.vectors.par_chunks(chunk_size * 128))
            .map(|(ids_chunk, vecs_chunk)| {
                let count = ids_chunk.len();
                let mut local: Vec<(f64, u64)> = Vec::with_capacity(count);
                for i in 0..count {
                    let v = &vecs_chunk[i * 128..(i + 1) * 128];
                    let dist = l2_distance(vector, v);
                    local.push((dist, ids_chunk[i]));
                }

                // Keep top_k
                let keep = top_k.min(local.len());
                let nth = keep.saturating_sub(1);
                local.select_nth_unstable_by(nth, |a, b| a.0.partial_cmp(&b.0).unwrap());
                local.truncate(keep);
                local
            })
            .collect();

        // Merge results from all chunks
        let mut merged: Vec<(f64, u64)> = chunk_results.into_iter().flatten().collect();
        let keep = top_k.min(merged.len());
        let nth = keep.saturating_sub(1);
        merged.select_nth_unstable_by(nth, |a, b| a.0.partial_cmp(&b.0).unwrap());
        merged.truncate(keep);
        merged.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        merged
            .into_iter()
            .map(|(d, id)| SearchResult { id, distance: d })
            .collect()
    }
}
