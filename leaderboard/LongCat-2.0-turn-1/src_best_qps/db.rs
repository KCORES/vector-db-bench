use std::sync::RwLock;
use crate::api::SearchResult;
use crate::distance::l2_distance;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use rayon::prelude::*;

#[derive(Clone, Copy)]
struct Neighbor {
    distance: f64,
    id: u64,
}

// Max-heap: largest distance at the top (for eviction)
impl PartialEq for Neighbor {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
    }
}

impl Eq for Neighbor {}

impl PartialOrd for Neighbor {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.distance.partial_cmp(&other.distance)
    }
}

impl Ord for Neighbor {
    fn cmp(&self, other: &Self) -> Ordering {
        self.partial_cmp(other).unwrap_or(Ordering::Equal)
    }
}

struct DbData {
    dim: usize,
    vectors: Vec<f32>,
    ids: Vec<u64>,
}

pub struct VectorDB {
    db: RwLock<DbData>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            db: RwLock::new(DbData {
                dim: 128,
                vectors: Vec::with_capacity(128 * 1_000_000),
                ids: Vec::with_capacity(1_000_000),
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut db = self.db.write().unwrap();
        db.vectors.extend_from_slice(&vector);
        db.ids.push(id);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut db = self.db.write().unwrap();
        let count = vectors.len();
        for (id, vec) in vectors {
            db.vectors.extend_from_slice(&vec);
            db.ids.push(id);
        }
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let db = self.db.read().unwrap();
        let n = db.ids.len();
        let top_k = top_k as usize;
        let dim = db.dim;

        let data = &db.vectors;
        let ids = &db.ids;

        // Use heap-based top-k with rayon parallelism
        let heap = (0..n).into_par_iter()
            .fold(
                || BinaryHeap::with_capacity(top_k + 1),
                |mut heap, i| {
                    let start = i * dim;
                    let dist = l2_distance(vector, &data[start..start + dim]);

                    if heap.len() < top_k {
                        heap.push(Neighbor { distance: dist, id: ids[i] });
                    } else if dist < heap.peek().unwrap().distance {
                        heap.pop();
                        heap.push(Neighbor { distance: dist, id: ids[i] });
                    }
                    heap
                },
            )
            .reduce(
                || BinaryHeap::new(),
                |mut a, b| {
                    for neighbor in b {
                        if a.len() < top_k {
                            a.push(neighbor);
                        } else if neighbor.distance < a.peek().unwrap().distance {
                            a.pop();
                            a.push(neighbor);
                        }
                    }
                    a
                },
            );

        let mut results: Vec<SearchResult> = heap
            .into_sorted_vec()
            .into_iter()
            .map(|n| SearchResult { id: n.id, distance: n.distance })
            .collect();
        results.reverse(); // into_sorted_vec gives ascending for max-heap... actually gives descending
        // Actually, into_sorted_vec for BinaryHeap returns elements in descending order (largest first)
        // We need ascending (smallest first), so we reverse
        results
    }
}