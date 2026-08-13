use crate::api::SearchResult;
use crate::distance::l2_distance;
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::RwLock;

/// IVF (Inverted File) index for fast approximate nearest neighbor search.
pub struct VectorDB {
    data: RwLock<Vec<f32>>,
    ids: RwLock<Vec<u64>>,
    dim: usize,
    centroids: RwLock<Vec<f32>>,
    invlist_offsets: RwLock<Vec<usize>>,
    invlist: RwLock<Vec<usize>>,
    n_clusters: AtomicUsize,
    n_probe: AtomicUsize,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            data: RwLock::new(Vec::new()),
            ids: RwLock::new(Vec::new()),
            dim: 128,
            centroids: RwLock::new(Vec::new()),
            invlist_offsets: RwLock::new(Vec::new()),
            invlist: RwLock::new(Vec::new()),
            n_clusters: AtomicUsize::new(0),
            n_probe: AtomicUsize::new(64),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        assert_eq!(vector.len(), self.dim);
        let mut data = self.data.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        data.extend_from_slice(&vector);
        ids.push(id);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut data = self.data.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        data.reserve(count * self.dim);
        ids.reserve(count);
        for (id, vector) in vectors {
            assert_eq!(vector.len(), self.dim);
            data.extend_from_slice(&vector);
            ids.push(id);
        }
        drop(data);
        drop(ids);

        self.build_ivf(count);
        count
    }

    fn build_ivf(&self, n: usize) {
        if n == 0 {
            return;
        }

        let dim = self.dim;
        let n_clusters = 2048;
        let n_projections = 11;

        // Step 1: Generate random projections
        let mut projections = vec![0.0f32; n_projections * dim];
        let mut rng = SimpleRng(12345);
        for p in 0..n_projections {
            let offset = p * dim;
            let mut norm = 0.0f32;
            for d in 0..dim {
                let r = ((rng.next() as i32) as f32) / (i32::MAX as f32);
                projections[offset + d] = r;
                norm += r * r;
            }
            let inv_norm = 1.0 / norm.sqrt();
            for d in 0..dim {
                projections[offset + d] *= inv_norm;
            }
        }

        // Step 2: Assign clusters in parallel
        let data = self.data.read().unwrap();
        let assignments: Vec<usize> = (0..n)
            .into_par_iter()
            .with_min_len(4096)
            .map(|i| {
                let offset = i * dim;
                let mut cluster_id = 0;
                for p in 0..n_projections {
                    let proj_offset = p * dim;
                    let dot = dot_product_simd(
                        &data[offset..offset + dim],
                        &projections[proj_offset..proj_offset + dim],
                    );
                    if dot > 0.0 {
                        cluster_id |= 1 << p;
                    }
                }
                cluster_id
            })
            .collect();

        // Step 3: Compute centroids using fold+reduce
        let sums: Vec<f64> = (0..n)
            .into_par_iter()
            .with_min_len(4096)
            .fold(
                || vec![0.0f64; n_clusters * dim],
                |mut sums, i| {
                    let c = assignments[i];
                    let offset = i * dim;
                    for d in 0..dim {
                        sums[c * dim + d] += data[offset + d] as f64;
                    }
                    sums
                },
            )
            .reduce(
                || vec![0.0f64; n_clusters * dim],
                |mut a, b| {
                    for j in 0..n_clusters * dim {
                        a[j] += b[j];
                    }
                    a
                },
            );

        let mut counts = vec![0usize; n_clusters];
        for i in 0..n {
            counts[assignments[i]] += 1;
        }

        let mut centroids = vec![0.0f32; n_clusters * dim];
        for c in 0..n_clusters {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f64;
                for d in 0..dim {
                    centroids[c * dim + d] = (sums[c * dim + d] * inv) as f32;
                }
            }
        }

        // Step 4: Build inverted file
        let mut cluster_counts = vec![0usize; n_clusters];
        for &c in &assignments {
            cluster_counts[c] += 1;
        }

        let mut invlist_offsets = vec![0usize; n_clusters + 1];
        let mut offset = 0;
        for c in 0..n_clusters {
            invlist_offsets[c] = offset;
            offset += cluster_counts[c];
        }
        invlist_offsets[n_clusters] = offset;

        let mut invlist = vec![0usize; n];
        let mut fill_pos = cluster_counts.clone();
        for i in 0..n {
            let c = assignments[i];
            let pos = invlist_offsets[c] + fill_pos[c];
            invlist[pos] = i;
            fill_pos[c] += 1;
        }

        self.n_clusters.store(n_clusters, Ordering::Relaxed);
        *self.centroids.write().unwrap() = centroids;
        *self.invlist_offsets.write().unwrap() = invlist_offsets;
        *self.invlist.write().unwrap() = invlist;
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        assert_eq!(query.len(), self.dim);
        let data = self.data.read().unwrap();
        let ids = self.ids.read().unwrap();
        let n = ids.len();

        if n == 0 {
            return Vec::new();
        }

        let top_k = top_k as usize;
        let dim = self.dim;
        let n_clusters = self.n_clusters.load(Ordering::Relaxed);

        // If no index, fall back to brute force
        if n_clusters == 0 {
            let results: Vec<SearchResult> = (0..n)
                .into_par_iter()
                .with_min_len(4096)
                .map(|i| {
                    let offset = i * dim;
                    let dist = l2_distance(query, &data[offset..offset + dim]);
                    SearchResult { id: ids[i], distance: dist }
                })
                .collect();

            let mut results = results;
            let keep = top_k.min(n);
            if keep < n {
                results.select_nth_unstable_by(keep - 1, |a, b| {
                    a.distance.partial_cmp(&b.distance).unwrap()
                });
                results.truncate(keep);
            }
            results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
            return results;
        }

        let n_probe = self.n_probe.load(Ordering::Relaxed).min(n_clusters);
        let centroids = self.centroids.read().unwrap();
        let invlist_offsets = self.invlist_offsets.read().unwrap();
        let invlist = self.invlist.read().unwrap();

        // Step 1: Find closest n_probe centroids
        let mut centroid_dists: Vec<(usize, f64)> = Vec::with_capacity(n_clusters);
        for c in 0..n_clusters {
            let ci = &centroids[c * dim..(c + 1) * dim];
            let dist = l2_distance(query, ci);
            centroid_dists.push((c, dist));
        }
        centroid_dists.select_nth_unstable_by(n_probe - 1, |a, b| {
            a.1.partial_cmp(&b.1).unwrap()
        });
        centroid_dists.truncate(n_probe);

        // Step 2: Search only in selected clusters
        let results: Vec<SearchResult> = centroid_dists
            .par_iter()
            .flat_map(|&(c, _)| {
                let start = invlist_offsets[c];
                let end = invlist_offsets[c + 1];
                (start..end)
                    .map(|j| {
                        let idx = invlist[j];
                        let offset = idx * dim;
                        let dist = l2_distance(query, &data[offset..offset + dim]);
                        SearchResult { id: ids[idx], distance: dist }
                    })
                    .collect::<Vec<_>>()
            })
            .collect();

        // Step 3: Select top-k
        let mut results = results;
        let keep = top_k.min(results.len());
        if keep < results.len() {
            results.select_nth_unstable_by(keep - 1, |a, b| {
                a.distance.partial_cmp(&b.distance).unwrap()
            });
            results.truncate(keep);
        }
        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());

        results
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn dot_product_simd(a: &[f32], b: &[f32]) -> f32 {
    unsafe {
        use std::arch::x86_64::*;
        if is_x86_feature_detected!("avx512f") {
            let a_ptr = a.as_ptr();
            let b_ptr = b.as_ptr();
            let mut sum = _mm512_setzero_ps();
            for i in (0..128).step_by(16) {
                let va = _mm512_loadu_ps(a_ptr.add(i));
                let vb = _mm512_loadu_ps(b_ptr.add(i));
                sum = _mm512_fmadd_ps(va, vb, sum);
            }
            _mm512_reduce_add_ps(sum)
        } else {
            let mut s = 0.0f32;
            for i in 0..a.len() {
                s += a[i] * b[i];
            }
            s
        }
    }
}

struct SimpleRng(u64);

impl SimpleRng {
    fn next(&mut self) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 33) as usize
    }
}
