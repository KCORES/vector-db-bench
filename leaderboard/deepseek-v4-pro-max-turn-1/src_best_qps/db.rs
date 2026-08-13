use crate::api::*;
use crate::distance::l2_distance;
use std::sync::RwLock;
use rayon::prelude::*;

const DIM: usize = 128;
const N_CENTROIDS: usize = 256;
const N_PROBE: usize = 64;

pub struct VectorDB {
    ids: RwLock<Vec<u64>>,
    data: RwLock<Vec<f32>>,
    centroids: RwLock<Option<Vec<f32>>>,
    inverted_lists: RwLock<Option<Vec<Vec<u32>>>>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            ids: RwLock::new(Vec::with_capacity(1_000_000)),
            data: RwLock::new(Vec::with_capacity(1_000_000 * DIM)),
            centroids: RwLock::new(None),
            inverted_lists: RwLock::new(None),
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
        {
            let mut ids = self.ids.write().unwrap();
            let mut data = self.data.write().unwrap();
            for (id, vec) in vectors {
                ids.push(id);
                data.extend_from_slice(&vec);
            }
        }
        self.build_ivf_index();
        count
    }

    fn build_ivf_index(&self) {
        let data = self.data.read().unwrap();
        let n = data.len() / DIM;
        if n <= N_CENTROIDS {
            return;
        }

        // Centroids: evenly-spaced samples
        let step = n / N_CENTROIDS;
        let mut centroids = Vec::with_capacity(N_CENTROIDS * DIM);
        for ci in 0..N_CENTROIDS {
            centroids.extend_from_slice(&data[ci * step * DIM..(ci * step + 1) * DIM]);
        }

        // Parallel assignment
        let num_threads = rayon::current_num_threads().max(1);
        let chunk_size = (n + num_threads - 1) / num_threads;

        let thread_results: Vec<Vec<Vec<u32>>> = (0..num_threads)
            .into_par_iter()
            .map(|t| {
                let start = t * chunk_size;
                let end = (start + chunk_size).min(n);
                let mut local_lists: Vec<Vec<u32>> = vec![Vec::new(); N_CENTROIDS];

                for i in start..end {
                    let v = &data[i * DIM..(i + 1) * DIM];
                    let mut best_c = 0u32;
                    let mut best_d = f64::MAX;
                    for ci in 0..N_CENTROIDS {
                        let c = &centroids[ci * DIM..(ci + 1) * DIM];
                        let d = l2_distance(v, c);
                        if d < best_d {
                            best_d = d;
                            best_c = ci as u32;
                        }
                    }
                    local_lists[best_c as usize].push(i as u32);
                }
                local_lists
            })
            .collect();

        let mut inv_lists: Vec<Vec<u32>> = vec![Vec::new(); N_CENTROIDS];
        for local in &thread_results {
            for ci in 0..N_CENTROIDS {
                inv_lists[ci].extend_from_slice(&local[ci]);
            }
        }
        for list in &mut inv_lists {
            list.shrink_to_fit();
        }

        *self.centroids.write().unwrap() = Some(centroids);
        *self.inverted_lists.write().unwrap() = Some(inv_lists);
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let k = top_k as usize;
        if k == 0 {
            return Vec::new();
        }

        let c_guard = self.centroids.read().unwrap();
        let inv_guard = self.inverted_lists.read().unwrap();

        if let (Some(ref centroids), Some(ref inv_lists)) = (c_guard.as_ref(), inv_guard.as_ref()) {
            let data = self.data.read().unwrap();
            let ids = self.ids.read().unwrap();

            let mut centroid_dists: Vec<(f64, usize)> = (0..N_CENTROIDS)
                .into_par_iter()
                .map(|ci| {
                    let c = &centroids[ci * DIM..(ci + 1) * DIM];
                    (l2_distance(query, c), ci)
                })
                .collect();

            let nprobe = N_PROBE.min(N_CENTROIDS);
            if centroid_dists.len() > nprobe {
                centroid_dists.select_nth_unstable_by(nprobe - 1, |a, b| a.0.partial_cmp(&b.0).unwrap());
                centroid_dists.truncate(nprobe);
            }

            let mut candidates: Vec<u32> = Vec::new();
            for &(_, ci) in &centroid_dists {
                candidates.extend_from_slice(&inv_lists[ci]);
            }
            if candidates.is_empty() {
                return Vec::new();
            }

            let mut results: Vec<(f64, u64)> = candidates
                .par_iter()
                .map(|&idx| {
                    let v = &data[idx as usize * DIM..(idx as usize + 1) * DIM];
                    let d = l2_distance(query, v);
                    (d, ids[idx as usize])
                })
                .collect();

            if results.len() <= k {
                results.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            } else {
                results.select_nth_unstable_by(k - 1, |a, b| a.0.partial_cmp(&b.0).unwrap());
                results.truncate(k);
                results.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            }

            return results
                .into_iter()
                .map(|(d, id)| SearchResult { id, distance: d })
                .collect();
        }

        drop(c_guard);
        drop(inv_guard);
        let data = self.data.read().unwrap();
        let ids = self.ids.read().unwrap();
        let n = ids.len();
        if n == 0 {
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
