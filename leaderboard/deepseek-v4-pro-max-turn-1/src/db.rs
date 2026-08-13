use crate::api::*;
use crate::distance::l2_distance;
use std::sync::{RwLock, Mutex};
use rayon::prelude::*;

const DIM: usize = 128;

pub struct VectorDB {
    ids: RwLock<Vec<u64>>,
    data: RwLock<Vec<f32>>,
    // Serialize search to avoid oversubscription (4 queries × 4 rayon threads = 16 on 4 cores)
    search_mutex: Mutex<()>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            ids: RwLock::new(Vec::with_capacity(1_000_000)),
            data: RwLock::new(Vec::with_capacity(1_000_000 * DIM)),
            search_mutex: Mutex::new(()),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut ids = self.ids.write().unwrap();
        let mut data = self.data.write().unwrap();
        ids.push(id);
        data.extend_from_slice(&vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut ids = self.ids.write().unwrap();
        let mut data = self.data.write().unwrap();
        for (id, vec) in vectors {
            ids.push(id);
            data.extend_from_slice(&vec);
        }
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        // Serialize search to avoid oversubscription
        let _lock = self.search_mutex.lock().unwrap();

        let ids = self.ids.read().unwrap();
        let data = self.data.read().unwrap();
        let n = ids.len();
        let k = top_k as usize;

        if n == 0 || k == 0 {
            return Vec::new();
        }

        let mut results: Vec<(f64, u64)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let v = &data[i * DIM..(i + 1) * DIM];
                let d = l2_distance(query, v);
                (d, ids[i])
            })
            .collect();

        if results.len() <= k {
            results.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        } else {
            results.select_nth_unstable_by(k - 1, |a, b| a.0.partial_cmp(&b.0).unwrap());
            results.truncate(k);
            results.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        }

        results
            .into_iter()
            .map(|(d, id)| SearchResult { id, distance: d })
            .collect()
    }
}
