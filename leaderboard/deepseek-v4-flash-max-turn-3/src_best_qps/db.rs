use crate::api::*;
use crate::distance;
use rayon::prelude::*;
use std::sync::Mutex;

const DIM: usize = 128;

/// IVF index structure with reordered vectors for cache-friendly access
struct IVFIndex {
    /// Centroids: flat array [K * DIM]
    centroids: Vec<f32>,
    /// For each centroid, the start index (in reordered_vectors, in units of floats)
    cluster_starts: Vec<usize>,
    /// For each centroid, the number of vectors in its cluster
    cluster_sizes: Vec<usize>,
    /// Vectors reordered by cluster (contiguous per cluster)
    reordered_vectors: Vec<f32>,
    /// IDs reordered to match reordered_vectors
    reordered_ids: Vec<u64>,
    /// Number of nearest centroids to probe during search
    nprobe: usize,
    /// Number of centroids
    k: usize,
}

/// Vector database storing 128-dimensional float32 vectors with u64 IDs.
pub struct VectorDB {
    vectors: Mutex<Vec<f32>>,
    ids: Mutex<Vec<u64>>,
    count: Mutex<usize>,
    index: Mutex<Option<IVFIndex>>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            vectors: Mutex::new(Vec::with_capacity(1024 * 1024 * DIM)),
            ids: Mutex::new(Vec::with_capacity(1024 * 1024)),
            count: Mutex::new(0),
            index: Mutex::new(None),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut vectors = self.vectors.lock().unwrap();
        let mut ids = self.ids.lock().unwrap();
        let mut count = self.count.lock().unwrap();
        vectors.extend_from_slice(&vector);
        ids.push(id);
        *count += 1;
    }

    pub fn bulk_insert(&self, vectors_data: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors_data.len();
        if count == 0 {
            return 0;
        }

        let mut vectors = self.vectors.lock().unwrap();
        let mut ids = self.ids.lock().unwrap();
        let mut total = self.count.lock().unwrap();

        let new_cap = *total + count;
        if vectors.capacity() < new_cap * DIM {
            vectors.reserve((new_cap - *total) * DIM);
        }
        if ids.capacity() < new_cap {
            ids.reserve(new_cap - *total);
        }

        for (id, vec) in vectors_data {
            vectors.extend_from_slice(&vec);
            ids.push(id);
        }
        *total += count;
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        {
            let idx_guard = self.index.lock().unwrap();
            if idx_guard.is_none() {
                drop(idx_guard);
                self.build_index();
            }
        }

        let idx_guard = self.index.lock().unwrap();
        let total = *self.count.lock().unwrap();

        if total == 0 || top_k == 0 {
            return Vec::new();
        }

        let k = (top_k as usize).min(total);

        if let Some(ref idx) = *idx_guard {
            self.search_ivf(query, k, idx)
        } else {
            let vectors = self.vectors.lock().unwrap();
            let ids = self.ids.lock().unwrap();
            self.search_bruteforce(query, k, &vectors, &ids, total)
        }
    }

    fn build_index(&self) {
        let vectors = self.vectors.lock().unwrap();
        let ids = self.ids.lock().unwrap();
        let total = *self.count.lock().unwrap();

        if total < 100 {
            return;
        }

        let k = 512;
        let nprobe = 16; // Reduced from 20 to improve QPS
        let sample_size = 100000.min(total);
        let max_iterations = 12;
        let step = if total > sample_size { total / sample_size } else { 1 };

        let sampled_indices: Vec<usize> = (0..total).step_by(step).collect();
        let n_samples = sampled_indices.len();

        // k-means++ initialization
        let mut centroids: Vec<f32> = Vec::with_capacity(k * DIM);
        centroids.extend_from_slice(&vectors[0..DIM]);

        let mut min_dists: Vec<f64> = vec![f64::MAX; n_samples];

        for si in 0..n_samples {
            let vi = sampled_indices[si];
            min_dists[si] = distance::l2_distance(
                &vectors[vi * DIM..(vi + 1) * DIM],
                &centroids[0..DIM],
            );
        }

        for c in 1..k {
            let mut total_weight = 0.0f64;
            for si in 0..n_samples {
                total_weight += min_dists[si] * min_dists[si];
            }

            if total_weight <= 0.0 {
                let next_idx = (c * 7919) % total;
                centroids.extend_from_slice(&vectors[next_idx * DIM..(next_idx + 1) * DIM]);
                continue;
            }

            let mut h = c as u64;
            h = h.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            h = h.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = (h >> 33) as f64 / (1u64 << 31) as f64;
            let target = r * total_weight;

            let mut cumulative = 0.0f64;
            let mut chosen_si = n_samples - 1;
            for si in 0..n_samples {
                cumulative += min_dists[si] * min_dists[si];
                if cumulative >= target {
                    chosen_si = si;
                    break;
                }
            }

            let chosen_vi = sampled_indices[chosen_si];
            centroids.extend_from_slice(&vectors[chosen_vi * DIM..(chosen_vi + 1) * DIM]);

            for si in 0..n_samples {
                let vi = sampled_indices[si];
                let dist = distance::l2_distance(
                    &vectors[vi * DIM..(vi + 1) * DIM],
                    &centroids[c * DIM..(c + 1) * DIM],
                );
                if dist < min_dists[si] {
                    min_dists[si] = dist;
                }
            }
        }

        // Run k-means iterations
        for _iter in 0..max_iterations {
            let new_assignments: Vec<usize> = (0..n_samples)
                .into_par_iter()
                .map(|si| {
                    let vi = sampled_indices[si];
                    let v_slice = &vectors[vi * DIM..(vi + 1) * DIM];
                    let mut best_dist = f64::MAX;
                    let mut best_c = 0;
                    for c in 0..k {
                        let c_start = c * DIM;
                        let dist = distance::l2_distance(v_slice, &centroids[c_start..c_start + DIM]);
                        if dist < best_dist {
                            best_dist = dist;
                            best_c = c;
                        }
                    }
                    best_c
                })
                .collect();

            let mut new_centroids: Vec<f32> = vec![0.0; k * DIM];
            let mut counts: Vec<usize> = vec![0; k];

            for si in 0..n_samples {
                let c = new_assignments[si];
                let vi = sampled_indices[si];
                counts[c] += 1;
                for d in 0..DIM {
                    new_centroids[c * DIM + d] += vectors[vi * DIM + d];
                }
            }

            for c in 0..k {
                if counts[c] > 0 {
                    let inv = 1.0 / counts[c] as f32;
                    for d in 0..DIM {
                        new_centroids[c * DIM + d] *= inv;
                    }
                } else {
                    let ri = (c * 7919 + 31337) % total;
                    for d in 0..DIM {
                        new_centroids[c * DIM + d] = vectors[ri * DIM + d];
                    }
                }
            }
            centroids = new_centroids;
        }

        // Assign ALL vectors to nearest centroid
        let assignments: Vec<usize> = (0..total)
            .into_par_iter()
            .map(|i| {
                let v_slice = &vectors[i * DIM..(i + 1) * DIM];
                let mut best_dist = f64::MAX;
                let mut best_c = 0;
                for c in 0..k {
                    let c_start = c * DIM;
                    let dist = distance::l2_distance(v_slice, &centroids[c_start..c_start + DIM]);
                    if dist < best_dist {
                        best_dist = dist;
                        best_c = c;
                    }
                }
                best_c
            })
            .collect();

        let mut cluster_sizes: Vec<usize> = vec![0; k];
        for &c in &assignments {
            cluster_sizes[c] += 1;
        }

        let mut cluster_starts: Vec<usize> = vec![0; k];
        let mut offset = 0;
        for c in 0..k {
            cluster_starts[c] = offset;
            offset += cluster_sizes[c] * DIM;
        }

        let total_dim = total * DIM;
        let mut reordered_vectors: Vec<f32> = vec![0.0; total_dim];
        let mut reordered_ids: Vec<u64> = vec![0; total];

        let mut cluster_positions: Vec<usize> = cluster_starts.clone();

        for i in 0..total {
            let c = assignments[i];
            let pos = cluster_positions[c];
            let src_start = i * DIM;
            for d in 0..DIM {
                reordered_vectors[pos + d] = vectors[src_start + d];
            }
            reordered_ids[pos / DIM] = ids[i];
            cluster_positions[c] += DIM;
        }

        let mut index = self.index.lock().unwrap();
        *index = Some(IVFIndex {
            centroids,
            cluster_starts,
            cluster_sizes,
            reordered_vectors,
            reordered_ids,
            nprobe,
            k,
        });
    }

    fn search_ivf(
        &self,
        query: &[f32],
        top_k: usize,
        idx: &IVFIndex,
    ) -> Vec<SearchResult> {
        let nprobe = idx.nprobe.min(idx.k);

        // Step 1: Find nearest nprobe centroids (parallel)
        let mut centroid_dists: Vec<(f64, usize)> = (0..idx.k)
            .into_par_iter()
            .map(|c| {
                let c_start = c * DIM;
                let dist = distance::l2_distance(query, &idx.centroids[c_start..c_start + DIM]);
                (dist, c)
            })
            .collect();

        centroid_dists.select_nth_unstable_by(nprobe, |a, b| {
            a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
        });
        centroid_dists.truncate(nprobe);
        centroid_dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        // Step 2: Process each selected cluster in parallel
        let num_threads = rayon::current_num_threads();

        let local_results: Vec<Vec<(f64, u64)>> = centroid_dists
            .par_iter()
            .flat_map(|&(_, c)| {
                let float_start = idx.cluster_starts[c];
                let size = idx.cluster_sizes[c];

                let v_start_off = float_start / DIM;
                let vec_slice = &idx.reordered_vectors[float_start..float_start + size * DIM];
                let id_slice = &idx.reordered_ids[v_start_off..v_start_off + size];

                // Process this cluster in parallel chunks
                let chunk_size = (size + num_threads - 1) / num_threads;
                let cluster_results: Vec<Vec<(f64, u64)>> = (0..size)
                    .into_par_iter()
                    .chunks(chunk_size)
                    .map(|chunk| {
                        let mut results: Vec<(f64, u64)> = chunk.iter().map(|&vi| {
                            let v_start = vi * DIM;
                            let dist = distance::l2_distance(query, &vec_slice[v_start..v_start + DIM]);
                            (dist, id_slice[vi])
                        }).collect();

                        if results.len() > top_k {
                            results.select_nth_unstable_by(top_k, |a, b| {
                                a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
                            });
                            results.truncate(top_k);
                        }
                        results.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                        results
                    })
                    .collect();
                cluster_results
            })
            .collect();

        // Merge all results
        let mut all_results: Vec<(f64, u64)> = local_results.into_iter().flatten().collect();
        if all_results.len() > top_k {
            all_results.select_nth_unstable_by(top_k, |a, b| {
                a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
            });
            all_results.truncate(top_k);
        }
        all_results.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        all_results
            .into_iter()
            .map(|(dist, id)| SearchResult { id, distance: dist })
            .collect()
    }

    #[allow(dead_code)]
    fn search_bruteforce(
        &self,
        query: &[f32],
        top_k: usize,
        vectors: &[f32],
        ids: &[u64],
        total: usize,
    ) -> Vec<SearchResult> {
        let num_threads = rayon::current_num_threads();
        let chunk_size = (total + num_threads - 1) / num_threads;

        let local_results: Vec<Vec<(f64, u64)>> = (0..total)
            .into_par_iter()
            .chunks(chunk_size)
            .map(|chunk| {
                let mut results: Vec<(f64, u64)> = chunk.iter().map(|&i| {
                    let start = i * DIM;
                    let dist = distance::l2_distance(query, &vectors[start..start + DIM]);
                    (dist, ids[i])
                }).collect();
                if results.len() > top_k {
                    results.select_nth_unstable_by(top_k, |a, b| {
                        a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    results.truncate(top_k);
                }
                results.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                results
            })
            .collect();

        let mut all_results: Vec<(f64, u64)> = local_results.into_iter().flatten().collect();
        if all_results.len() > top_k {
            all_results.select_nth_unstable_by(top_k, |a, b| {
                a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
            });
            all_results.truncate(top_k);
        }
        all_results.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        all_results
            .into_iter()
            .map(|(dist, id)| SearchResult { id, distance: dist })
            .collect()
    }
}
