use crate::api::*;
use crate::distance::l2_distance;
use rayon::prelude::*;
use std::sync::RwLock;

const NUM_CENTROIDS: usize = 256;
const NPROBE: usize = 64;

pub struct VectorDB {
    data: RwLock<DbData>,
    dim: usize,
}

struct DbData {
    vectors: Vec<f32>,
    ids: Vec<u64>,
    centroids: Vec<f32>,
    inverted_lists: Vec<Vec<usize>>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            data: RwLock::new(DbData {
                vectors: Vec::new(),
                ids: Vec::new(),
                centroids: Vec::new(),
                inverted_lists: vec![Vec::new(); NUM_CENTROIDS],
            }),
            dim: 128,
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        debug_assert_eq!(vector.len(), self.dim);
        self.bulk_insert(vec![(id, vector)]);
    }

    pub fn bulk_insert(&self, vectors_vec: Vec<(u64, Vec<f32>)>) -> usize {
        let mut data = self.data.write().unwrap();
        let count = vectors_vec.len();

        for (id, vec) in &vectors_vec {
            data.vectors.extend_from_slice(vec);
            data.ids.push(*id);
        }

        build_ivf_index(&mut data, self.dim);
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        debug_assert_eq!(query.len(), self.dim);
        let top_k = top_k as usize;

        let data = self.data.read().unwrap();

        if data.ids.is_empty() {
            return Vec::new();
        }

        let nearest_centroids = find_nearest_centroids(query, &data.centroids, self.dim, NPROBE);

        let candidates: Vec<usize> = nearest_centroids
            .iter()
            .flat_map(|&c| data.inverted_lists[c].iter().copied())
            .collect();

        if candidates.is_empty() {
            return Vec::new();
        }

        let dim = self.dim;
        let vectors = &data.vectors;
        let ids = &data.ids;

        let mut results: Vec<(u64, f64)> = Vec::with_capacity(top_k);

        for &idx in &candidates {
            let offset = idx * dim;
            let stored = &vectors[offset..offset + dim];
            let dist = l2_distance(query, stored);
            let id = ids[idx];

            if results.len() < top_k {
                let pos = results.partition_point(|x| x.1 <= dist);
                results.insert(pos, (id, dist));
                if results.len() > top_k {
                    results.truncate(top_k);
                }
            } else if dist < results[top_k - 1].1 {
                let pos = results[..top_k - 1]
                    .partition_point(|x| x.1 <= dist);
                results.insert(pos, (id, dist));
                results.truncate(top_k);
            }
        }

        results
            .into_iter()
            .map(|(id, distance)| SearchResult { id, distance })
            .collect()
    }
}

fn find_nearest_centroids(
    query: &[f32],
    centroids: &[f32],
    dim: usize,
    nprobe: usize,
) -> Vec<usize> {
    let num_centroids = centroids.len() / dim;
    if num_centroids == 0 {
        return Vec::new();
    }

    let mut centroid_dists: Vec<(usize, f64)> = Vec::with_capacity(num_centroids);

    for i in 0..num_centroids {
        let offset = i * dim;
        let centroid = &centroids[offset..offset + dim];
        centroid_dists.push((i, l2_distance(query, centroid)));
    }

    let n = nprobe.min(centroid_dists.len());
    centroid_dists.select_nth_unstable_by(n - 1, |a, b| {
        a.1.partial_cmp(&b.1).unwrap()
    });

    centroid_dists.truncate(n);
    centroid_dists.into_iter().map(|(i, _)| i).collect()
}

fn build_ivf_index(data: &mut DbData, dim: usize) {
    let num_vectors = data.ids.len();
    if num_vectors == 0 {
        return;
    }

    let num_centroids = NUM_CENTROIDS.min(num_vectors);

    data.centroids = vec![0.0f32; num_centroids * dim];
    data.inverted_lists = vec![Vec::new(); num_centroids];

    // Stratified sampling
    for i in 0..num_centroids {
        let idx = (i * num_vectors) / num_centroids;
        let offset = idx * dim;
        data.centroids[i * dim..(i + 1) * dim]
            .copy_from_slice(&data.vectors[offset..offset + dim]);
    }

    // Parallel assignment
    let assignments: Vec<usize> = (0..num_vectors)
        .into_par_iter()
        .map(|v| {
            let offset = v * dim;
            let vec_data = &data.vectors[offset..offset + dim];

            let mut best_c = 0;
            let mut best_dist = f64::MAX;

            for c in 0..num_centroids {
                let c_offset = c * dim;
                let centroid = &data.centroids[c_offset..c_offset + dim];
                let d = l2_distance(vec_data, centroid);
                if d < best_dist {
                    best_dist = d;
                    best_c = c;
                }
            }
            best_c
        })
        .collect();

    for (v, c) in assignments.into_iter().enumerate() {
        data.inverted_lists[c].push(v);
    }
}
