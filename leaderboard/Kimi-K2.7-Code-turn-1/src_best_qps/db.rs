use crate::api::*;
use crate::distance::l2_distance;
use rayon::prelude::*;
use std::collections::BinaryHeap;
use std::sync::RwLock;

const DIM: usize = 128;
const N_CLUSTERS: usize = 1024;
const NPROBE: usize = 24;

struct IVFIndex {
    centroids: Vec<[f32; DIM]>,
    cluster_ids: Vec<Vec<u64>>,
    cluster_vectors: Vec<Vec<[f32; DIM]>>,
}

struct DBData {
    ids: Vec<u64>,
    vectors: Vec<[f32; DIM]>,
    index: Option<IVFIndex>,
    overflow: Vec<(u64, [f32; DIM])>,
}

pub struct VectorDB {
    data: RwLock<DBData>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            data: RwLock::new(DBData {
                ids: Vec::with_capacity(1_100_000),
                vectors: Vec::with_capacity(1_100_000),
                index: None,
                overflow: Vec::new(),
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut arr = [0.0f32; DIM];
        let len = vector.len().min(DIM);
        arr[..len].copy_from_slice(&vector[..len]);

        let mut data = self.data.write().unwrap();
        if data.index.is_some() {
            data.overflow.push((id, arr));
        } else {
            data.ids.push(id);
            data.vectors.push(arr);
        }
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut data = self.data.write().unwrap();
        for (id, vector) in vectors {
            let mut arr = [0.0f32; DIM];
            let len = vector.len().min(DIM);
            arr[..len].copy_from_slice(&vector[..len]);
            if data.index.is_some() {
                data.overflow.push((id, arr));
            } else {
                data.ids.push(id);
                data.vectors.push(arr);
            }
        }
        data.ids.len() + data.overflow.len()
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let mut query = [0.0f32; DIM];
        let len = vector.len().min(DIM);
        query[..len].copy_from_slice(&vector[..len]);

        {
            let data = self.data.read().unwrap();
            if data.index.is_some() {
                return data.search_with_query(&query, top_k as usize);
            }
        }

        let mut data = self.data.write().unwrap();
        if data.index.is_none() {
            data.build_index();
        }
        data.search_with_query(&query, top_k as usize)
    }
}

impl DBData {
    fn build_index(&mut self) {
        let n = self.vectors.len();
        if n < N_CLUSTERS {
            return;
        }

        // Sample for k-means training
        let sample_size = n.min(100_000);
        let sample: Vec<[f32; DIM]> = self.vectors.iter().step_by(n / sample_size).copied().collect();

        let centroids = kmeans(&sample, N_CLUSTERS, 5);

        // Assign all vectors to centroids
        let assignments: Vec<usize> = self.vectors.par_iter().map(|v| {
            let mut min_dist = f64::INFINITY;
            let mut min_idx = 0;
            for (i, c) in centroids.iter().enumerate() {
                let d = l2_distance(v, c);
                if d < min_dist {
                    min_dist = d;
                    min_idx = i;
                }
            }
            min_idx
        }).collect();

        let mut cluster_ids = vec![Vec::new(); N_CLUSTERS];
        let mut cluster_vectors = vec![Vec::new(); N_CLUSTERS];

        for i in 0..n {
            let idx = assignments[i];
            cluster_ids[idx].push(self.ids[i]);
            cluster_vectors[idx].push(self.vectors[i]);
        }

        self.index = Some(IVFIndex {
            centroids,
            cluster_ids,
            cluster_vectors,
        });
    }

    fn search_with_query(&self, query: &[f32; DIM], top_k: usize) -> Vec<SearchResult> {
        if top_k == 0 {
            return Vec::new();
        }

        if let Some(ref index) = self.index {
            // Distance to centroids
            let mut centroid_dists: Vec<(usize, f64)> = index
                .centroids
                .iter()
                .enumerate()
                .map(|(i, c)| (i, l2_distance(query, c)))
                .collect();

            centroid_dists.select_nth_unstable_by(NPROBE, |a, b| {
                a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
            });

            let mut heap = BinaryHeap::with_capacity(top_k);

            for &(idx, _) in &centroid_dists[..NPROBE] {
                let ids = &index.cluster_ids[idx];
                let vectors = &index.cluster_vectors[idx];
                for j in 0..ids.len() {
                    let dist = l2_distance(query, &vectors[j]);
                    if heap.len() < top_k {
                        heap.push(HeapItem(dist, ids[j]));
                    } else if dist < heap.peek().unwrap().0 {
                        heap.pop();
                        heap.push(HeapItem(dist, ids[j]));
                    }
                }
            }

            // Search overflow
            for (id, vec) in &self.overflow {
                let dist = l2_distance(query, vec);
                if heap.len() < top_k {
                    heap.push(HeapItem(dist, *id));
                } else if dist < heap.peek().unwrap().0 {
                    heap.pop();
                    heap.push(HeapItem(dist, *id));
                }
            }

            let mut results: Vec<SearchResult> = heap
                .into_sorted_vec()
                .into_iter()
                .map(|item| SearchResult {
                    id: item.1,
                    distance: item.0,
                })
                .collect();
            results
        } else {
            // Brute force
            let mut heap = BinaryHeap::with_capacity(top_k);
            for i in 0..self.vectors.len() {
                let dist = l2_distance(query, &self.vectors[i]);
                if heap.len() < top_k {
                    heap.push(HeapItem(dist, self.ids[i]));
                } else if dist < heap.peek().unwrap().0 {
                    heap.pop();
                    heap.push(HeapItem(dist, self.ids[i]));
                }
            }
            let mut results: Vec<SearchResult> = heap
                .into_sorted_vec()
                .into_iter()
                .map(|item| SearchResult {
                    id: item.1,
                    distance: item.0,
                })
                .collect();
            results
        }
    }
}

fn kmeans(vectors: &[[f32; DIM]], n_clusters: usize, max_iter: usize) -> Vec<[f32; DIM]> {
    let n = vectors.len();
    if n < n_clusters {
        return vectors.to_vec();
    }

    let mut centroids: Vec<[f32; DIM]> = (0..n_clusters)
        .map(|i| vectors[i * n / n_clusters])
        .collect();

    for _ in 0..max_iter {
        let assignments: Vec<usize> = (0..n)
            .into_par_iter()
            .map(|i| {
                let v = &vectors[i];
                let mut min_dist = f64::INFINITY;
                let mut min_idx = 0;
                for (j, c) in centroids.iter().enumerate() {
                    let d = l2_distance(v, c);
                    if d < min_dist {
                        min_dist = d;
                        min_idx = j;
                    }
                }
                min_idx
            })
            .collect();

        let mut new_centroids = vec![[0.0f32; DIM]; n_clusters];
        let mut counts = vec![0usize; n_clusters];

        for (v, &idx) in vectors.iter().zip(assignments.iter()) {
            counts[idx] += 1;
            for d in 0..DIM {
                new_centroids[idx][d] += v[d];
            }
        }

        for i in 0..n_clusters {
            if counts[i] > 0 {
                let inv = 1.0 / counts[i] as f32;
                for d in 0..DIM {
                    new_centroids[i][d] *= inv;
                }
            } else {
                new_centroids[i] = vectors[i % n];
            }
        }

        centroids = new_centroids;
    }

    centroids
}

#[derive(Clone, Copy, Debug)]
struct HeapItem(f64, u64);

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0 && self.1 == other.1
    }
}

impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.partial_cmp(&other.0).unwrap_or(std::cmp::Ordering::Equal)
    }
}
