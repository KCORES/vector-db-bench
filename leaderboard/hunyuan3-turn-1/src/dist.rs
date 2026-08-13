//! ANN index: IVFFlat with AVX-512 distance computation.
//!
//! - Training: k-means (Lloyd's) with k-means++ init on a sample of vectors.
//! - Encoding: assign each vector to its nearest centroid.
//! - Query: search a limited number of clusters (nprobe) sorted by distance to
//!   query, then brute-force scan those clusters and keep top-k.

use crate::distance::l2_distance_sq;

const DIM: usize = 128;

#[derive(Clone)]
pub struct Cluster {
    pub centroid: Vec<f32>,
    pub members: Vec<u32>, // indices into the base vector array
}

pub struct ANNIndex {
    clusters: Vec<Cluster>,
    nprobe: usize,
}

impl ANNIndex {
    pub fn new() -> Self {
        ANNIndex {
            clusters: Vec::new(),
            nprobe: 8,
        }
    }

    /// Train k-means and encode all vectors.
    /// `vectors` is a flat slice of all base vectors (each DIM long).
    pub fn train(&mut self, vectors: &[f32], n: usize, nlist: usize, nprobe: usize) {
        assert_eq!(vectors.len(), n * DIM);
        let nlist = nlist.min(n);
        let nprobe = nprobe.min(nlist);
        self.nprobe = nprobe;

        // k-means++ init
        let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(nlist);
        centroids.push(random_vector(vectors, n));

        while centroids.len() < nlist {
            let d = self.farthest_point(vectors, n, &centroids);
            centroids.push(d);
        }

        // Lloyd's iterations
        let mut assignments = vec![0u32; n];
        for _iter in 0..15 {
            let mut changed = 0u32;
            for i in 0..n {
                let v = &vectors[i * DIM..(i + 1) * DIM];
                let mut best = 0usize;
                let mut best_d = f32::MAX;
                for (c, cen) in centroids.iter().enumerate() {
                    let dd = l2_distance_sq(v, cen);
                    if dd < best_d {
                        best_d = dd;
                        best = c;
                    }
                }
                if assignments[i] != best as u32 {
                    changed += 1;
                    assignments[i] = best as u32;
                }
            }
            let mut new_cen = vec![vec![0.0f32; DIM]; nlist];
            let mut counts = vec![0u32; nlist];
            for i in 0..n {
                let c = assignments[i] as usize;
                counts[c] += 1;
                let row = &mut new_cen[c];
                let v = &vectors[i * DIM..(i + 1) * DIM];
                for j in 0..DIM {
                    row[j] += v[j];
                }
            }
            for c in 0..nlist {
                if counts[c] > 0 {
                    let inv = 1.0 / counts[c] as f32;
                    for j in 0..DIM {
                        new_cen[c][j] *= inv;
                    }
                    centroids[c] = std::mem::take(&mut new_cen[c]);
                }
            }
            if changed == 0 {
                break;
            }
        }

        // Build clusters
        let mut clusters: Vec<Cluster> = centroids
            .into_iter()
            .map(|centroid| Cluster {
                centroid,
                members: Vec::new(),
            })
            .collect();
        for i in 0..n {
            clusters[assignments[i] as usize].members.push(i as u32);
        }
        for cl in &mut clusters {
            cl.members.shrink_to_fit();
        }
        self.clusters = clusters;
    }

    fn farthest_point(&self, vectors: &[f32], n: usize, centroids: &[Vec<f32>]) -> Vec<f32> {
        let mut best_i = 0usize;
        let mut best_d = -1.0f32;
        for i in 0..n {
            let v = &vectors[i * DIM..(i + 1) * DIM];
            let mut min_d = f32::MAX;
            for cen in centroids {
                let dd = l2_distance_sq(v, cen);
                if dd < min_d {
                    min_d = dd;
                }
            }
            if min_d > best_d {
                best_d = min_d;
                best_i = i;
            }
        }
        vectors[best_i * DIM..(best_i + 1) * DIM].to_vec()
    }

    /// Search: returns up to top_k (id_index, squared_distance) pairs.
    pub fn search(&self, query: &[f32], base: &[f32], top_k: usize) -> Vec<(u32, f32)> {
        let nclusters = self.clusters.len();
        if nclusters == 0 {
            return Vec::new();
        }
        let mut cdist: Vec<(f32, usize)> = Vec::with_capacity(nclusters);
        for (c, cl) in self.clusters.iter().enumerate() {
            let d = l2_distance_sq(query, &cl.centroid);
            cdist.push((d, c));
        }
        cdist.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let nprobe = self.nprobe.min(nclusters);

        let mut candidates: Vec<(u32, f32)> = Vec::new();
        for p in 0..nprobe {
            let c = cdist[p].1;
            for &idx in &self.clusters[c].members {
                let v = &base[idx as usize * DIM..idx as usize * DIM + DIM];
                let d = l2_distance_sq(query, v);
                candidates.push((idx, d));
            }
        }

        if candidates.is_empty() {
            return Vec::new();
        }
        let kk = top_k.min(candidates.len());
        candidates.select_nth_unstable_by(kk - 1, |a, b| {
            a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        candidates.truncate(kk);
        candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        candidates
    }
}

fn random_vector(vectors: &[f32], n: usize) -> Vec<f32> {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    std::thread::current().id().hash(&mut hasher);
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos()
        .hash(&mut hasher);
    let seed = hasher.finish();
    let idx = (seed as usize) % n;
    vectors[idx * DIM..(idx + 1) * DIM].to_vec()
}
