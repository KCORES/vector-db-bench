use crate::api::*;
use crate::distance::l2_distance;
use std::collections::HashSet;
use std::sync::{Mutex, RwLock};

/// Vector database storing 128-dimensional float32 vectors.
/// Data is stored in SoA (struct-of-arrays) layout: a flat contiguous buffer
/// of all vectors plus a parallel array of IDs. This is cache-friendly for
/// brute-force scanning. L2 squared distance is used for ranking (monotonic
/// with true L2, so nearest-neighbor order is identical).
pub struct VectorDB {
    dim: usize,
    /// Flat contiguous storage of all vectors.
    data: Mutex<Vec<f32>>,
    /// Parallel array of IDs matching order of `data`.
    ids: Mutex<Vec<u64>>,
    /// Set of inserted IDs to detect duplicates.
    id_set: RwLock<HashSet<u64>>,
}

impl VectorDB {
    pub fn new() -> Self {
        const DIM: usize = 128;
        VectorDB {
            dim: DIM,
            data: Mutex::new(Vec::with_capacity(1_000_000 * DIM)),
            ids: Mutex::new(Vec::with_capacity(1_000_000)),
            id_set: RwLock::new(HashSet::with_capacity(1_000_000)),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        self.bulk_insert(vec![(id, vector)]);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        if count == 0 {
            return 0;
        }
        let dim = self.dim;
        let mut data = self.data.lock().unwrap();
        let mut ids = self.ids.lock().unwrap();
        let mut id_set = self.id_set.write().unwrap();

        let mut inserted = 0usize;
        for (id, vector) in vectors {
            if id_set.insert(id) {
                data.extend_from_slice(&vector);
                ids.push(id);
                inserted += 1;
            }
        }
        drop(id_set);
        drop(ids);
        drop(data);
        inserted
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let k = top_k as usize;
        if k == 0 {
            return Vec::new();
        }
        let dim = self.dim;
        let data = self.data.lock().unwrap();
        let ids = self.ids.lock().unwrap();
        let n = ids.len();
        if n == 0 {
            return Vec::new();
        }

        // Compute squared distances for all vectors
        let mut best: Vec<(f32, u64)> = Vec::with_capacity(n);
        for i in 0..n {
            let base = &data[i * dim..(i + 1) * dim];
            let dist = l2_distance(vector, base);
            best.push((dist, ids[i]));
        }

        // Partial sort to get top-k smallest distances
        let kk = k.min(n);
        let mut indices: Vec<usize> = (0..n).collect();
        indices.select_nth_unstable_by(kk - 1, |&a, &b| {
            best[a].0.partial_cmp(&best[b].0).unwrap_or(std::cmp::Ordering::Equal)
        });
        indices.truncate(kk);
        indices.sort_by(|&a, &b| {
            best[a].0.partial_cmp(&best[b].0).unwrap_or(std::cmp::Ordering::Equal)
        });

        indices
            .into_iter()
            .map(|i| SearchResult {
                id: best[i].1,
                distance: (best[i].0 as f64).sqrt(),
            })
            .collect()
    }
}
