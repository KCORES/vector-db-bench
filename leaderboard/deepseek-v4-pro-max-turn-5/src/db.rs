use crate::api::SearchResult;
use crate::distance::l2_distance;
use rayon::prelude::*;
use std::sync::RwLock;
use std::sync::Arc;
use std::thread;

pub struct VectorDB {
    inner: Arc<RwLock<Inner>>,
}

struct Inner {
    ids: Vec<u64>,
    vectors: Vec<f32>,
    // 2-level IVF index
    level1_centroids: Vec<f32>,
    level2_centroids: Vec<f32>,
    level2_inverted: Vec<Vec<u32>>,
    index_built: bool,
}

const L1_K: usize = 128;
const L2_K: usize = 32;
const NPROBE_L1: usize = 24;
const NPROBE_L2: usize = 12;

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: Arc::new(RwLock::new(Inner {
                ids: Vec::with_capacity(1_000_000),
                vectors: Vec::with_capacity(1_000_000 * 128),
                level1_centroids: Vec::new(),
                level2_centroids: Vec::new(),
                level2_inverted: Vec::new(),
                index_built: false,
            })),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write().unwrap();
        inner.ids.push(id);
        inner.vectors.extend_from_slice(&vector);
        inner.index_built = false;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut inner = self.inner.write().unwrap();
        let count = vectors.len();
        for (id, vec) in vectors {
            inner.ids.push(id);
            inner.vectors.extend_from_slice(&vec);
        }
        drop(inner);

        // Build index in background thread
        let inner_clone = self.inner.clone();
        thread::spawn(move || {
            let mut inner = inner_clone.write().unwrap();
            inner.build_index();
        });

        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let inner = self.inner.read().unwrap();
        let n = inner.ids.len();
        let top_k = top_k as usize;

        if n == 0 {
            return Vec::new();
        }

        if inner.index_built && !inner.level2_inverted.is_empty() {
            return Self::search_ivf(&inner, vector, top_k);
        }

        Self::search_brute_force(&inner, vector, top_k)
    }

    fn search_brute_force(inner: &Inner, vector: &[f32], top_k: usize) -> Vec<SearchResult> {
        let n = inner.ids.len();
        let num_threads = rayon::current_num_threads();
        let chunk_size = ((n + num_threads - 1) / num_threads).max(1024);

        let chunk_results: Vec<Vec<(f64, u64)>> = inner
            .ids
            .par_chunks(chunk_size)
            .zip(inner.vectors.par_chunks(chunk_size * 128))
            .map(|(ids_chunk, vecs_chunk)| {
                let count = ids_chunk.len();
                let mut local: Vec<(f64, u64)> = Vec::with_capacity(count);
                for i in 0..count {
                    let v = &vecs_chunk[i * 128..(i + 1) * 128];
                    let dist = l2_distance(vector, v);
                    local.push((dist, ids_chunk[i]));
                }
                let keep = top_k.min(local.len());
                let nth = keep.saturating_sub(1);
                local.select_nth_unstable_by(nth, |a, b| a.0.partial_cmp(&b.0).unwrap());
                local.truncate(keep);
                local
            })
            .collect();

        let mut merged: Vec<(f64, u64)> = chunk_results.into_iter().flatten().collect();
        let keep = top_k.min(merged.len());
        let nth = keep.saturating_sub(1);
        merged.select_nth_unstable_by(nth, |a, b| a.0.partial_cmp(&b.0).unwrap());
        merged.truncate(keep);
        merged.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        merged
            .into_iter()
            .map(|(d, id)| SearchResult { id, distance: d })
            .collect()
    }

    fn search_ivf(inner: &Inner, vector: &[f32], top_k: usize) -> Vec<SearchResult> {
        let mut l1_dists: Vec<(f64, usize)> = (0..L1_K)
            .into_par_iter()
            .map(|c| {
                let offset = c * 128;
                let dist = l2_distance(vector, &inner.level1_centroids[offset..offset + 128]);
                (dist, c)
            })
            .collect();

        let nprobe_l1 = NPROBE_L1.min(L1_K);
        let nth = nprobe_l1.saturating_sub(1);
        l1_dists.select_nth_unstable_by(nth, |a, b| a.0.partial_cmp(&b.0).unwrap());
        l1_dists.truncate(nprobe_l1);

        let mut candidate_indices: Vec<u32> = Vec::new();

        for (_d1, l1_idx) in &l1_dists {
            let l2_base = l1_idx * L2_K;
            let mut l2_dists: Vec<(f64, usize)> = (0..L2_K)
                .map(|l2| {
                    let offset = (l2_base + l2) * 128;
                    let dist = l2_distance(vector, &inner.level2_centroids[offset..offset + 128]);
                    (dist, l2_base + l2)
                })
                .collect();

            let nprobe_l2 = NPROBE_L2.min(L2_K);
            let nth = nprobe_l2.saturating_sub(1);
            l2_dists.select_nth_unstable_by(nth, |a, b| a.0.partial_cmp(&b.0).unwrap());
            l2_dists.truncate(nprobe_l2);

            for (_d2, cluster_idx) in &l2_dists {
                candidate_indices.extend_from_slice(&inner.level2_inverted[*cluster_idx]);
            }
        }

        candidate_indices.sort_unstable();
        candidate_indices.dedup();

        if candidate_indices.is_empty() {
            return Vec::new();
        }

        let chunk_size = 4096;
        let num_chunks = (candidate_indices.len() + chunk_size - 1) / chunk_size;

        let chunk_results: Vec<Vec<(f64, u64)>> = (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let start = chunk_idx * chunk_size;
                let end = std::cmp::min(start + chunk_size, candidate_indices.len());
                let mut local: Vec<(f64, u64)> = Vec::with_capacity(end - start);

                for pos in start..end {
                    let i = candidate_indices[pos] as usize;
                    let offset = i * 128;
                    let dist = l2_distance(vector, &inner.vectors[offset..offset + 128]);
                    local.push((dist, inner.ids[i]));
                }

                let keep = top_k.min(local.len());
                let nth = keep.saturating_sub(1);
                local.select_nth_unstable_by(nth, |a, b| a.0.partial_cmp(&b.0).unwrap());
                local.truncate(keep);
                local
            })
            .collect();

        let mut merged: Vec<(f64, u64)> = chunk_results.into_iter().flatten().collect();
        let keep = top_k.min(merged.len());
        let nth = keep.saturating_sub(1);
        merged.select_nth_unstable_by(nth, |a, b| a.0.partial_cmp(&b.0).unwrap());
        merged.truncate(keep);
        merged.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        merged
            .into_iter()
            .map(|(d, id)| SearchResult { id, distance: d })
            .collect()
    }
}

impl Inner {
    fn build_index(&mut self) {
        let n = self.ids.len();
        if n < L1_K {
            self.index_built = false;
            return;
        }
        let dim = 128;

        // --- Build Level 1 centroids ---
        let mut l1_centroids = vec![0.0f32; L1_K * dim];
        let step = n / L1_K;
        for c in 0..L1_K {
            let idx = c * step;
            l1_centroids[c * dim..(c + 1) * dim]
                .copy_from_slice(&self.vectors[idx * dim..(idx + 1) * dim]);
        }

        // Assign + Update (1 iteration)
        let assignments: Vec<u32> = (0..n)
            .into_par_iter()
            .map(|i| {
                let v = &self.vectors[i * dim..(i + 1) * dim];
                let mut best_dist = f64::MAX;
                let mut best_c = 0u32;
                for c in 0..L1_K {
                    let centroid = &l1_centroids[c * dim..(c + 1) * dim];
                    let dist = l2_distance(v, centroid);
                    if dist < best_dist {
                        best_dist = dist;
                        best_c = c as u32;
                    }
                }
                best_c
            })
            .collect();

        // Update centroids in parallel
        let chunk_size = 4096;
        let num_chunks = (n + chunk_size - 1) / chunk_size;
        let partials: Vec<(Vec<Vec<f64>>, Vec<usize>)> = (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let start = chunk_idx * chunk_size;
                let end = std::cmp::min(start + chunk_size, n);
                let mut sums = vec![vec![0.0f64; dim]; L1_K];
                let mut counts = vec![0usize; L1_K];
                for i in start..end {
                    let c = assignments[i] as usize;
                    let v = &self.vectors[i * dim..(i + 1) * dim];
                    for d in 0..dim {
                        sums[c][d] += v[d] as f64;
                    }
                    counts[c] += 1;
                }
                (sums, counts)
            })
            .collect();

        let mut total_sums = vec![vec![0.0f64; dim]; L1_K];
        let mut total_counts = vec![0usize; L1_K];
        for (sums, counts) in partials {
            for c in 0..L1_K {
                for d in 0..dim {
                    total_sums[c][d] += sums[c][d];
                }
                total_counts[c] += counts[c];
            }
        }
        for c in 0..L1_K {
            if total_counts[c] > 0 {
                let inv = 1.0 / total_counts[c] as f64;
                for d in 0..dim {
                    l1_centroids[c * dim + d] = (total_sums[c][d] * inv) as f32;
                }
            }
        }

        // Final L1 assignment
        let l1_assignments: Vec<u32> = (0..n)
            .into_par_iter()
            .map(|i| {
                let v = &self.vectors[i * dim..(i + 1) * dim];
                let mut best_dist = f64::MAX;
                let mut best_c = 0u32;
                for c in 0..L1_K {
                    let centroid = &l1_centroids[c * dim..(c + 1) * dim];
                    let dist = l2_distance(v, centroid);
                    if dist < best_dist {
                        best_dist = dist;
                        best_c = c as u32;
                    }
                }
                best_c
            })
            .collect();

        // --- Build Level 2 ---
        let mut l1_clusters: Vec<Vec<usize>> = vec![Vec::new(); L1_K];
        for i in 0..n {
            l1_clusters[l1_assignments[i] as usize].push(i);
        }

        let total_l2 = L1_K * L2_K;
        let mut l2_centroids = vec![0.0f32; total_l2 * dim];
        let mut l2_inverted: Vec<Vec<u32>> = vec![Vec::new(); total_l2];

        let l2_results: Vec<(usize, Vec<f32>, Vec<Vec<u32>>)> = l1_clusters
            .par_iter()
            .enumerate()
            .map(|(l1, cluster)| {
                let mut local_centroids = vec![0.0f32; L2_K * dim];
                let mut local_inverted: Vec<Vec<u32>> = vec![Vec::new(); L2_K];
                let cn = cluster.len();
                if cn == 0 {
                    return (l1, local_centroids, local_inverted);
                }

                let step2 = if cn >= L2_K { cn / L2_K } else { 1 };
                for c2 in 0..L2_K {
                    let idx = cluster[(c2 * step2).min(cn - 1)];
                    local_centroids[c2 * dim..(c2 + 1) * dim]
                        .copy_from_slice(&self.vectors[idx * dim..(idx + 1) * dim]);
                }

                for &vec_idx in cluster {
                    let v = &self.vectors[vec_idx * dim..(vec_idx + 1) * dim];
                    let mut best_dist = f64::MAX;
                    let mut best_c2 = 0u32;
                    for c2 in 0..L2_K {
                        let centroid = &local_centroids[c2 * dim..(c2 + 1) * dim];
                        let dist = l2_distance(v, centroid);
                        if dist < best_dist {
                            best_dist = dist;
                            best_c2 = c2 as u32;
                        }
                    }
                    local_inverted[best_c2 as usize].push(vec_idx as u32);
                }

                (l1, local_centroids, local_inverted)
            })
            .collect();

        for (l1, local_centroids, local_inverted) in l2_results {
            let l2_base = l1 * L2_K;
            for c2 in 0..L2_K {
                l2_centroids[(l2_base + c2) * dim..(l2_base + c2 + 1) * dim]
                    .copy_from_slice(&local_centroids[c2 * dim..(c2 + 1) * dim]);
                l2_inverted[l2_base + c2] = local_inverted[c2].clone();
            }
        }

        self.level1_centroids = l1_centroids;
        self.level2_centroids = l2_centroids;
        self.level2_inverted = l2_inverted;
        self.index_built = true;
    }
}
