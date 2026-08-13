use crate::api::SearchResult;
use crate::distance::l2_distance_squared;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::RwLock;

/// Candidate for top-k search, ordered by distance ascending.
#[derive(PartialEq, Clone, Copy)]
struct Candidate {
    distance: f64,
    id: u64,
}

impl Eq for Candidate {}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .partial_cmp(&other.distance)
            .unwrap_or(Ordering::Equal)
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// IVF (Inverted File) index for approximate nearest neighbor search.
struct IvfIndex {
    centroids: Vec<f32>,
    list_offsets: Vec<usize>,
    list_data: Vec<u32>,
    nlist: usize,
    nprobe: usize,
}

impl IvfIndex {
    fn build(vectors: &[f32], ids: &[u64], dim: usize, nlist: usize, nprobe: usize) -> Self {
        let n = ids.len();
        assert!(n > 0);

        let training_size = (n / 10).min(100_000).max(nlist * 10);
        let centroids = Self::train_centroids(vectors, n, dim, nlist, training_size);

        let assignments: Vec<u32> = (0..n)
            .into_par_iter()
            .map(|i| {
                let start = i * dim;
                Self::find_nearest_centroid(
                    &vectors[start..start + dim],
                    &centroids,
                    nlist,
                    dim,
                )
            })
            .collect();

        let mut list_sizes = vec![0usize; nlist];
        for &c in &assignments {
            list_sizes[c as usize] += 1;
        }

        let mut list_offsets = vec![0usize; nlist + 1];
        for i in 0..nlist {
            list_offsets[i + 1] = list_offsets[i] + list_sizes[i];
        }

        let mut list_data = vec![0u32; n];
        let mut cursors = list_offsets.clone();
        for (i, &c) in assignments.iter().enumerate() {
            let pos = &mut cursors[c as usize];
            list_data[*pos] = i as u32;
            *pos += 1;
        }

        IvfIndex {
            centroids,
            list_offsets,
            list_data,
            nlist,
            nprobe,
        }
    }

    fn train_centroids(
        vectors: &[f32],
        n: usize,
        dim: usize,
        nlist: usize,
        training_size: usize,
    ) -> Vec<f32> {
        let sample_size = training_size.min(n);
        let step = (n / sample_size).max(1);
        let mut centroids = vec![0.0f32; nlist * dim];

        for i in 0..nlist {
            let idx = (i * step) % n;
            let src_start = idx * dim;
            let dst_start = i * dim;
            centroids[dst_start..dst_start + dim]
                .copy_from_slice(&vectors[src_start..src_start + dim]);
        }

        let num_iters = 15;
        for _iter in 0..num_iters {
            let assignments: Vec<u32> = (0..n)
                .into_par_iter()
                .step_by(step)
                .take(sample_size)
                .map(|i| {
                    let start = i * dim;
                    Self::find_nearest_centroid(
                        &vectors[start..start + dim],
                        &centroids,
                        nlist,
                        dim,
                    )
                })
                .collect();

            let mut new_centroids = vec![0.0f32; nlist * dim];
            let mut counts = vec![0usize; nlist];

            for (sample_idx, &cluster) in assignments.iter().enumerate() {
                let vec_idx = sample_idx * step;
                let src_start = vec_idx * dim;
                let dst_start = cluster as usize * dim;
                for j in 0..dim {
                    new_centroids[dst_start + j] += vectors[src_start + j];
                }
                counts[cluster as usize] += 1;
            }

            for i in 0..nlist {
                if counts[i] > 0 {
                    let inv = 1.0 / counts[i] as f32;
                    let start = i * dim;
                    for j in 0..dim {
                        centroids[start + j] = new_centroids[start + j] * inv;
                    }
                }
            }
        }

        centroids
    }

    fn find_nearest_centroid(vec: &[f32], centroids: &[f32], nlist: usize, dim: usize) -> u32 {
        let mut best_idx = 0u32;
        let mut best_dist = f64::MAX;
        for c in 0..nlist {
            let c_start = c * dim;
            let dist = l2_distance_squared(vec, &centroids[c_start..c_start + dim]);
            if dist < best_dist {
                best_dist = dist;
                best_idx = c as u32;
            }
        }
        best_idx
    }

    fn search(
        &self,
        query: &[f32],
        vectors: &[f32],
        ids: &[u64],
        dim: usize,
        top_k: usize,
    ) -> Vec<Candidate> {
        let nlist = self.nlist;
        let nprobe = self.nprobe.min(nlist);

        // Compute distances to all centroids, find top nprobe
        let mut centroid_dists: Vec<(f64, usize)> = (0..nlist)
            .map(|c| {
                let c_start = c * dim;
                let dist = l2_distance_squared(query, &self.centroids[c_start..c_start + dim]);
                (dist, c)
            })
            .collect();

        centroid_dists.select_nth_unstable_by(nprobe - 1, |a, b| {
            a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal)
        });
        centroid_dists.truncate(nprobe);

        let mut heap = BinaryHeap::<Candidate>::with_capacity(top_k);

        for &(_, cluster) in &centroid_dists {
            let start = self.list_offsets[cluster];
            let end = self.list_offsets[cluster + 1];
            for idx in start..end {
                let vec_idx = self.list_data[idx] as usize;
                let v_start = vec_idx * dim;
                let dist_sq = l2_distance_squared(query, &vectors[v_start..v_start + dim]);
                let c = Candidate {
                    distance: dist_sq,
                    id: ids[vec_idx],
                };
                if heap.len() < top_k {
                    heap.push(c);
                } else if dist_sq < heap.peek().unwrap().distance {
                    heap.pop();
                    heap.push(c);
                }
            }
        }

        heap.into_vec()
    }
}

pub struct VectorDB {
    vectors: RwLock<Vec<f32>>,
    ids: RwLock<Vec<u64>>,
    dim: usize,
    index: RwLock<Option<IvfIndex>>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            vectors: RwLock::new(Vec::with_capacity(1_000_000 * 128)),
            ids: RwLock::new(Vec::with_capacity(1_000_000)),
            dim: 128,
            index: RwLock::new(None),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut vectors = self.vectors.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        vectors.extend_from_slice(&vector);
        ids.push(id);
        *self.index.write().unwrap() = None;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut store = self.vectors.write().unwrap();
        let mut id_store = self.ids.write().unwrap();
        let count = vectors.len();
        store.reserve(count * 128);
        id_store.reserve(count);
        for (id, vec) in vectors {
            store.extend_from_slice(&vec);
            id_store.push(id);
        }
        *self.index.write().unwrap() = None;
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        {
            let mut idx = self.index.write().unwrap();
            if idx.is_none() {
                let vectors = self.vectors.read().unwrap();
                let ids = self.ids.read().unwrap();
                let n = ids.len();
                if n > 10_000 {
                    let nlist = 4096;
                    let nprobe = 56;
                    *idx = Some(IvfIndex::build(&vectors, &ids, self.dim, nlist, nprobe));
                }
            }
        }

        let vectors = self.vectors.read().unwrap();
        let ids = self.ids.read().unwrap();
        let n = ids.len();

        if n == 0 {
            return Vec::new();
        }

        let k = (top_k as usize).min(n);

        let candidates = {
            let idx = self.index.read().unwrap();
            if let Some(ref index) = *idx {
                index.search(vector, &vectors, &ids, self.dim, k)
            } else {
                Self::brute_force_search(vector, &vectors, &ids, self.dim, k)
            }
        };

        let mut results: Vec<SearchResult> = candidates
            .into_iter()
            .map(|c| SearchResult {
                id: c.id,
                distance: c.distance.sqrt(),
            })
            .collect();

        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        results
    }

    fn brute_force_search(
        query: &[f32],
        vectors: &[f32],
        ids: &[u64],
        dim: usize,
        k: usize,
    ) -> Vec<Candidate> {
        let n = ids.len();
        let mut heap = BinaryHeap::<Candidate>::with_capacity(k);

        for i in 0..n {
            let start = i * dim;
            let dist_sq = l2_distance_squared(query, &vectors[start..start + dim]);
            if heap.len() < k {
                heap.push(Candidate {
                    distance: dist_sq,
                    id: ids[i],
                });
            } else if dist_sq < heap.peek().unwrap().distance {
                heap.pop();
                heap.push(Candidate {
                    distance: dist_sq,
                    id: ids[i],
                });
            }
        }

        heap.into_vec()
    }
}
