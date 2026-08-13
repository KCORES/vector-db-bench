use crate::api::SearchResult;
use crate::distance::l2_distance;
use rayon::prelude::*;
use std::sync::RwLock;

const DIM: usize = 128;

/// Wrapper to make f64 comparable
#[derive(Clone)]
struct IndexedDistance {
    index: usize,
    distance: f64,
}

impl PartialEq for IndexedDistance {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
    }
}

impl Eq for IndexedDistance {}

impl PartialOrd for IndexedDistance {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for IndexedDistance {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.distance.partial_cmp(&other.distance).unwrap_or(std::cmp::Ordering::Equal)
    }
}

/// Vector database with flat storage and parallel search
pub struct VectorDB {
    ids: RwLock<Vec<u64>>,
    data: RwLock<Vec<f32>>,  // Contiguous storage: [v0_0, v0_1, ..., v0_127, v1_0, ...]
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            ids: RwLock::new(Vec::with_capacity(1_000_000)),
            data: RwLock::new(Vec::with_capacity(1_000_000 * DIM)),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut ids = self.ids.write().unwrap();
        let mut data = self.data.write().unwrap();
        ids.push(id);
        data.extend(vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut ids = self.ids.write().unwrap();
        let mut data = self.data.write().unwrap();
        let count = vectors.len();
        for (id, vec) in vectors {
            ids.push(id);
            data.extend(vec);
        }
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let ids = self.ids.read().unwrap();
        let data = self.data.read().unwrap();
        let n = ids.len();
        let k = top_k as usize;
        
        if n == 0 {
            return Vec::new();
        }
        
        // Parallel distance computation with select_nth_unstable for top-k
        let mut indexed_distances: Vec<IndexedDistance> = (0..n).into_par_iter().map(|i| {
            let offset = i * DIM;
            IndexedDistance {
                index: i,
                distance: l2_distance(vector, &data[offset..offset + DIM])
            }
        }).collect();
        
        indexed_distances.select_nth_unstable(k.saturating_sub(1));
        indexed_distances.truncate(k);
        indexed_distances.sort();
        
        indexed_distances.into_iter()
            .map(|id| SearchResult { id: ids[id.index], distance: id.distance })
            .collect()
    }
}
