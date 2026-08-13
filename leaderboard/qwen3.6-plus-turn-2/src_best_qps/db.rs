use crate::api::SearchResult;
use crate::distance::l2_distance;
use rayon::prelude::*;
use std::sync::RwLock;

/// Vector database with parallel brute-force search.
pub struct VectorDB {
    data: RwLock<Vec<f32>>,
    ids: RwLock<Vec<u64>>,
    dim: usize,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            data: RwLock::new(Vec::new()),
            ids: RwLock::new(Vec::new()),
            dim: 128,
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        assert_eq!(vector.len(), self.dim);
        let mut data = self.data.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        data.extend_from_slice(&vector);
        ids.push(id);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut data = self.data.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        data.reserve(count * self.dim);
        ids.reserve(count);
        for (id, vector) in vectors {
            assert_eq!(vector.len(), self.dim);
            data.extend_from_slice(&vector);
            ids.push(id);
        }
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        assert_eq!(query.len(), self.dim);
        let data = self.data.read().unwrap();
        let ids = self.ids.read().unwrap();
        let n = ids.len();

        if n == 0 {
            return Vec::new();
        }

        let top_k = top_k as usize;
        let dim = self.dim;
        let chunk_size = (n + rayon::current_num_threads() - 1) / rayon::current_num_threads();

        let results: Vec<SearchResult> = (0..n)
            .into_par_iter()
            .with_min_len(chunk_size)
            .map(|i| {
                let offset = i * dim;
                let dist = l2_distance(query, &data[offset..offset + dim]);
                SearchResult { id: ids[i], distance: dist }
            })
            .collect();

        let mut results = results;
        let keep = top_k.min(n);
        if keep < n {
            results.select_nth_unstable_by(keep - 1, |a, b| {
                a.distance.partial_cmp(&b.distance).unwrap()
            });
            results.truncate(keep);
        }
        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());

        results
    }
}
