use crate::api::*;
use crate::distance::l2_distance_f32;
use rayon::prelude::*;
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

        // Use a custom thread pool that gets dropped after build
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();

        let centroids = pool.install(|| kmeans(&self.vectors, N_CLUSTERS, 3));

        let assignments: Vec<usize> = pool.install(|| {
            self.vectors.par_iter().map(|v| {
                let mut min_dist = f32::INFINITY;
                let mut min_idx = 0;
                for (i, c) in centroids.iter().enumerate() {
                    let d = l2_distance_f32(v, c);
                    if d < min_dist {
                        min_dist = d;
                        min_idx = i;
                    }
                }
                min_idx
            }).collect()
        });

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
            let mut selected = [0usize; NPROBE];
            let mut selected_dists = [f32::INFINITY; NPROBE];

            for (i, c) in index.centroids.iter().enumerate() {
                let dist = l2_distance_f32(query, c);
                let mut max_idx = 0;
                for j in 1..NPROBE {
                    if selected_dists[j] > selected_dists[max_idx] {
                        max_idx = j;
                    }
                }
                if dist < selected_dists[max_idx] {
                    selected_dists[max_idx] = dist;
                    selected[max_idx] = i;
                }
            }

            if top_k <= 10 {
                let mut topk = TopK10::new(top_k);
                for &idx in &selected {
                    let ids = &index.cluster_ids[idx];
                    let vectors = &index.cluster_vectors[idx];
                    for j in 0..ids.len() {
                        let dist = l2_distance_f32(query, &vectors[j]);
                        topk.push(dist, ids[j]);
                    }
                }
                for (id, vec) in &self.overflow {
                    let dist = l2_distance_f32(query, vec);
                    topk.push(dist, *id);
                }
                return topk.into_sorted_vec();
            }

            let mut heap = std::collections::BinaryHeap::with_capacity(top_k);
            for &idx in &selected {
                let ids = &index.cluster_ids[idx];
                let vectors = &index.cluster_vectors[idx];
                for j in 0..ids.len() {
                    let dist = l2_distance_f32(query, &vectors[j]);
                    if heap.len() < top_k {
                        heap.push(HeapItem(dist, ids[j]));
                    } else if dist < heap.peek().unwrap().0 {
                        heap.pop();
                        heap.push(HeapItem(dist, ids[j]));
                    }
                }
            }
            for (id, vec) in &self.overflow {
                let dist = l2_distance_f32(query, vec);
                if heap.len() < top_k {
                    heap.push(HeapItem(dist, *id));
                } else if dist < heap.peek().unwrap().0 {
                    heap.pop();
                    heap.push(HeapItem(dist, *id));
                }
            }
            let results: Vec<SearchResult> = heap
                .into_sorted_vec()
                .into_iter()
                .map(|item| SearchResult {
                    id: item.1,
                    distance: item.0 as f64,
                })
                .collect();
            results
        } else {
            let mut heap = std::collections::BinaryHeap::with_capacity(top_k);
            for i in 0..self.vectors.len() {
                let dist = l2_distance_f32(query, &self.vectors[i]);
                if heap.len() < top_k {
                    heap.push(HeapItem(dist, self.ids[i]));
                } else if dist < heap.peek().unwrap().0 {
                    heap.pop();
                    heap.push(HeapItem(dist, self.ids[i]));
                }
            }
            let results: Vec<SearchResult> = heap
                .into_sorted_vec()
                .into_iter()
                .map(|item| SearchResult {
                    id: item.1,
                    distance: item.0 as f64,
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
                let mut min_dist = f32::INFINITY;
                let mut min_idx = 0;
                for (j, c) in centroids.iter().enumerate() {
                    let d = l2_distance_f32(v, c);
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
struct HeapItem(f32, u64);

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

struct TopK10 {
    dists: [f32; 10],
    ids: [u64; 10],
    len: usize,
    k: usize,
}

impl TopK10 {
    fn new(k: usize) -> Self {
        assert!(k <= 10);
        Self {
            dists: [f32::INFINITY; 10],
            ids: [0; 10],
            len: 0,
            k,
        }
    }

    #[inline]
    fn push(&mut self, dist: f32, id: u64) {
        if self.len < self.k {
            self.dists[self.len] = dist;
            self.ids[self.len] = id;
            self.len += 1;
        } else {
            let mut max_idx = 0;
            for j in 1..self.k {
                if self.dists[j] > self.dists[max_idx] {
                    max_idx = j;
                }
            }
            if dist < self.dists[max_idx] {
                self.dists[max_idx] = dist;
                self.ids[max_idx] = id;
            }
        }
    }

    fn into_sorted_vec(self) -> Vec<SearchResult> {
        let mut results = Vec::with_capacity(self.len);
        for i in 0..self.len {
            results.push(SearchResult {
                id: self.ids[i],
                distance: self.dists[i] as f64,
            });
        }
        results.sort_by(|a, b| {
            a.distance
                .partial_cmp(&b.distance)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        results
    }
}
