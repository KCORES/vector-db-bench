use crate::api::SearchResult;
use crate::distance::batch_l2_distance;
use parking_lot::RwLock;
use rayon::prelude::*;

const DIMS: usize = 128;
const N_CLUSTERS: usize = 4096;
const N_PROBE: usize = 56;

struct IVFIndex {
    vectors: Vec<f32>,
    ids: Vec<u64>,
    cluster_ranges: Vec<(usize, usize)>,
    centroids: Vec<f32>,
}

pub struct VectorDB {
    inner: RwLock<InnerDB>,
}

struct InnerDB {
    index: Option<IVFIndex>,
    pending_vectors: Vec<f32>,
    pending_ids: Vec<u64>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(InnerDB {
                index: None,
                pending_vectors: Vec::new(),
                pending_ids: Vec::new(),
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write();
        inner.pending_vectors.extend_from_slice(&vector);
        inner.pending_ids.push(id);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut inner = self.inner.write();
        let count = vectors.len();
        inner.pending_vectors.reserve(count * DIMS);
        inner.pending_ids.reserve(count);
        for (id, vec) in vectors {
            inner.pending_vectors.extend_from_slice(&vec);
            inner.pending_ids.push(id);
        }
        count
    }

    fn build_index(inner: &mut InnerDB) {
        if inner.pending_vectors.is_empty() && inner.index.is_some() {
            return;
        }

        let mut all_vectors: Vec<f32>;
        let mut all_ids: Vec<u64>;

        if let Some(old) = inner.index.take() {
            all_vectors = old.vectors;
            all_ids = old.ids;
            all_vectors.reserve(inner.pending_vectors.len());
            all_ids.reserve(inner.pending_ids.len());
            all_vectors.extend_from_slice(&inner.pending_vectors);
            all_ids.extend_from_slice(&inner.pending_ids);
        } else {
            all_vectors = std::mem::take(&mut inner.pending_vectors);
            all_ids = std::mem::take(&mut inner.pending_ids);
        }

        let n = all_ids.len();
        if n == 0 {
            inner.index = None;
            return;
        }

        // Sample centroids deterministically.
        let mut centroids = vec![0.0f32; N_CLUSTERS * DIMS];
        let step = n.max(N_CLUSTERS) / N_CLUSTERS;
        for c in 0..N_CLUSTERS {
            let src = (c * step).min(n - 1) * DIMS;
            let dst = c * DIMS;
            centroids[dst..dst + DIMS].copy_from_slice(&all_vectors[src..src + DIMS]);
        }

        // Assign each vector to nearest centroid.
        let mut assignments = vec![0usize; n];
        let mut cluster_counts = vec![0usize; N_CLUSTERS];

        let num_threads = rayon::current_num_threads().max(1);
        let chunk_size = ((n / num_threads).max(1)).min(8192);
        let chunks: Vec<(usize, Vec<usize>, Vec<usize>)> = assignments
            .par_chunks_mut(chunk_size)
            .enumerate()
            .map(|(chunk_idx, _chunk)| {
                let start = chunk_idx * chunk_size;
                let end = (start + chunk_size).min(n);
                let mut local_counts = vec![0usize; N_CLUSTERS];
                let mut local_assign = Vec::with_capacity(end - start);
                let mut dist_buf = vec![0.0f32; N_CLUSTERS];

                for i in start..end {
                    let vec = &all_vectors[i * DIMS..(i + 1) * DIMS];
                    batch_l2_distance(vec, &centroids, &mut dist_buf);
                    let mut best_c = 0;
                    let mut best_dist = dist_buf[0];
                    for c in 1..N_CLUSTERS {
                        if dist_buf[c] < best_dist {
                            best_dist = dist_buf[c];
                            best_c = c;
                        }
                    }
                    local_assign.push(best_c);
                    local_counts[best_c] += 1;
                }
                (start, local_assign, local_counts)
            })
            .collect();

        for (start, local_assign, local_counts) in chunks {
            assignments[start..start + local_assign.len()].copy_from_slice(&local_assign);
            for c in 0..N_CLUSTERS {
                cluster_counts[c] += local_counts[c];
            }
        }

        let mut cluster_ranges = Vec::with_capacity(N_CLUSTERS);
        let mut offsets = vec![0usize; N_CLUSTERS];
        let mut prefix = 0usize;
        for c in 0..N_CLUSTERS {
            cluster_ranges.push((prefix, prefix + cluster_counts[c]));
            offsets[c] = prefix;
            prefix += cluster_counts[c];
        }

        let mut new_vectors = vec![0.0f32; n * DIMS];
        let mut new_ids = vec![0u64; n];
        for i in 0..n {
            let c = assignments[i];
            let pos = offsets[c];
            let src = i * DIMS;
            let dst = pos * DIMS;
            new_vectors[dst..dst + DIMS].copy_from_slice(&all_vectors[src..src + DIMS]);
            new_ids[pos] = all_ids[i];
            offsets[c] += 1;
        }

        inner.index = Some(IVFIndex {
            vectors: new_vectors,
            ids: new_ids,
            cluster_ranges,
            centroids,
        });

        inner.pending_vectors.clear();
        inner.pending_ids.clear();
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let inner = self.inner.read();
        if let Some(ref index) = inner.index {
            return Self::search_index(index, vector, top_k);
        }
        if inner.pending_ids.len() < 50000 {
            return Self::search_brute_force(
                &inner.pending_vectors,
                &inner.pending_ids,
                vector,
                top_k,
            );
        }
        drop(inner);

        let mut inner = self.inner.write();
        if inner.index.is_none() {
            Self::build_index(&mut inner);
        }
        if let Some(ref index) = inner.index {
            Self::search_index(index, vector, top_k)
        } else {
            Self::search_brute_force(
                &inner.pending_vectors,
                &inner.pending_ids,
                vector,
                top_k,
            )
        }
    }

    fn search_index(index: &IVFIndex, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let top_k = top_k as usize;
        debug_assert!(top_k <= 64);

        // Distances to centroids on stack.
        let mut centroid_dists = [0.0f32; N_CLUSTERS];
        batch_l2_distance(query, &index.centroids, &mut centroid_dists);

        // Select top N_PROBE clusters.
        let mut clusters: [usize; N_CLUSTERS] = std::array::from_fn(|i| i);
        clusters.select_nth_unstable_by(N_PROBE - 1, |&a, &b| {
            centroid_dists[a].partial_cmp(&centroid_dists[b]).unwrap()
        });

        // Small fixed-size top-k on the stack to avoid heap allocations.
        let mut k_ids = [0u64; 64];
        let mut k_dists = [f32::INFINITY; 64];
        let mut k_len = 0usize;

        let mut dist_buf = Vec::with_capacity(4096);

        for &c in &clusters[..N_PROBE] {
            let (start, end) = index.cluster_ranges[c];
            let n = end - start;
            if n == 0 {
                continue;
            }
            dist_buf.resize(n, 0.0f32);
            let vecs = &index.vectors[start * DIMS..end * DIMS];
            batch_l2_distance(query, vecs, &mut dist_buf);

            for i in 0..n {
                let dist = dist_buf[i];
                if dist >= k_dists[top_k - 1] && k_len == top_k {
                    continue;
                }
                let id = index.ids[start + i];
                if k_len < top_k {
                    let mut pos = k_len;
                    while pos > 0 && dist < k_dists[pos - 1] {
                        k_dists[pos] = k_dists[pos - 1];
                        k_ids[pos] = k_ids[pos - 1];
                        pos -= 1;
                    }
                    k_dists[pos] = dist;
                    k_ids[pos] = id;
                    k_len += 1;
                } else {
                    let mut pos = top_k - 1;
                    while pos > 0 && dist < k_dists[pos - 1] {
                        k_dists[pos] = k_dists[pos - 1];
                        k_ids[pos] = k_ids[pos - 1];
                        pos -= 1;
                    }
                    k_dists[pos] = dist;
                    k_ids[pos] = id;
                }
            }
        }

        let mut results = Vec::with_capacity(k_len);
        for i in 0..k_len {
            results.push(SearchResult {
                id: k_ids[i],
                distance: k_dists[i] as f64,
            });
        }
        results
    }

    fn search_brute_force(
        vectors: &[f32],
        ids: &[u64],
        query: &[f32],
        top_k: u32,
    ) -> Vec<SearchResult> {
        let n = ids.len();
        let top_k = top_k as usize;
        let mut dist_buf = vec![0.0f32; n];
        batch_l2_distance(query, vectors, &mut dist_buf);

        let mut k_ids = [0u64; 64];
        let mut k_dists = [f32::INFINITY; 64];
        let mut k_len = 0usize;

        for i in 0..n {
            let dist = dist_buf[i];
            if dist >= k_dists[top_k - 1] && k_len == top_k {
                continue;
            }
            let id = ids[i];
            if k_len < top_k {
                let mut pos = k_len;
                while pos > 0 && dist < k_dists[pos - 1] {
                    k_dists[pos] = k_dists[pos - 1];
                    k_ids[pos] = k_ids[pos - 1];
                    pos -= 1;
                }
                k_dists[pos] = dist;
                k_ids[pos] = id;
                k_len += 1;
            } else {
                let mut pos = top_k - 1;
                while pos > 0 && dist < k_dists[pos - 1] {
                    k_dists[pos] = k_dists[pos - 1];
                    k_ids[pos] = k_ids[pos - 1];
                    pos -= 1;
                }
                k_dists[pos] = dist;
                k_ids[pos] = id;
            }
        }

        let mut results = Vec::with_capacity(k_len);
        for i in 0..k_len {
            results.push(SearchResult {
                id: k_ids[i],
                distance: k_dists[i] as f64,
            });
        }
        results
    }
}
