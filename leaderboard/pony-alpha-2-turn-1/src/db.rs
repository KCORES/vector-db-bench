use crate::api::*;
use crate::distance::{l2_distance_squared, dot_product_f32};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::RwLock;

const DIM: usize = 128;
const N_CLUSTERS: usize = 256;
const N_PROBE: usize = 16;
const KMEANS_ITERS: usize = 10;

pub struct VectorDB {
    raw_vectors: RwLock<Vec<f32>>,
    raw_ids: RwLock<Vec<u64>>,
    n_vectors: RwLock<usize>,
    index: RwLock<Option<IVFIndex>>,
    dirty: AtomicBool,
}

struct IVFIndex {
    centroids: Vec<f32>,
    cluster_vectors: Vec<Vec<f32>>,
    cluster_ids: Vec<Vec<u64>>,
    norms: Vec<Vec<f32>>, // precomputed ||v||^2 per cluster
}

impl VectorDB {
    pub fn new() -> Self {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(4).build_global();
        VectorDB {
            raw_vectors: RwLock::new(Vec::new()),
            raw_ids: RwLock::new(Vec::new()),
            n_vectors: RwLock::new(0),
            index: RwLock::new(None),
            dirty: AtomicBool::new(false),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut vecs = self.raw_vectors.write().unwrap();
        let mut ids = self.raw_ids.write().unwrap();
        let mut n = self.n_vectors.write().unwrap();
        vecs.extend_from_slice(&vector);
        ids.push(id);
        *n += 1;
        drop((vecs, ids, n));
        self.dirty.store(true, Ordering::Release);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        if count == 0 { return 0; }
        let mut vecs = self.raw_vectors.write().unwrap();
        let mut ids = self.raw_ids.write().unwrap();
        let mut n = self.n_vectors.write().unwrap();
        vecs.reserve(count * DIM);
        ids.reserve(count);
        for (id, v) in &vectors {
            vecs.extend_from_slice(v);
            ids.push(*id);
        }
        *n += count;
        drop((vecs, ids, n));
        self.dirty.store(true, Ordering::Release);
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        if self.dirty.load(Ordering::Acquire) {
            self.maybe_build_index();
        }
        let guard = self.index.read().unwrap();
        let index = guard.as_ref().expect("Index should be built");
        index.search(vector, top_k as usize)
    }

    fn maybe_build_index(&self) {
        let mut guard = self.index.write().unwrap();
        if !self.dirty.load(Ordering::Acquire) { return; }
        let vecs = self.raw_vectors.read().unwrap();
        let ids = self.raw_ids.read().unwrap();
        let n = *self.n_vectors.read().unwrap();
        if n == 0 { return; }

        eprintln!("[IVF] Building: {} vectors", n);
        let t0 = std::time::Instant::now();

        let centroids = kmeans(&vecs, n, N_CLUSTERS, KMEANS_ITERS);
        eprintln!("[IVF] K-means: {:?}", t0.elapsed());

        let mut cluster_vectors: Vec<Vec<f32>> = (0..N_CLUSTERS).map(|_| Vec::new()).collect();
        let mut cluster_ids: Vec<Vec<u64>> = (0..N_CLUSTERS).map(|_| Vec::new()).collect();
        let mut cluster_norms: Vec<Vec<f32>> = (0..N_CLUSTERS).map(|_| Vec::new()).collect();

        for i in 0..n {
            let off = i * DIM;
            let c = nearest_centroid(&vecs[off..off + DIM], &centroids, N_CLUSTERS);
            cluster_vectors[c].extend_from_slice(&vecs[off..off + DIM]);
            cluster_ids[c].push(ids[i]);
            // Precompute squared norm
            let norm = dot_product_f32(&vecs[off..off + DIM], &vecs[off..off + DIM]);
            cluster_norms[c].push(norm);
        }
        for cv in &mut cluster_vectors { cv.shrink_to_fit(); }

        eprintln!("[IVF] Done: {:?}", t0.elapsed());
        self.dirty.store(false, Ordering::Release);
        *guard = Some(IVFIndex { centroids, cluster_vectors, cluster_ids, norms: cluster_norms });
    }
}

impl IVFIndex {
    fn search(&self, query: &[f32], top_k: usize) -> Vec<SearchResult> {
        if top_k == 0 { return Vec::new(); }
        let n_clusters = self.cluster_vectors.len();

        let mut cdists: Vec<(f32, usize)> = (0..n_clusters)
            .map(|c| (l2_distance_squared(query, &self.centroids[c * DIM..(c + 1) * DIM]), c))
            .collect();
        cdists.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let n_probe = N_PROBE.min(n_clusters);
        let k = top_k;

        // Precompute query norm: ||q||^2
        let q_norm = dot_product_f32(query, query);

        let chunk_size = (n_probe + 3) / 4;

        let results: Vec<(f32, u64)> = (0..4usize)
            .into_par_iter()
            .flat_map(|tid| {
                let start = tid * chunk_size;
                let end = (start + chunk_size).min(n_probe);
                let mut heap: Vec<(f32, u64)> = Vec::with_capacity(k + 4);
                for &(_, c) in &cdists[start..end] {
                    let cv = &self.cluster_vectors[c];
                    let ci = &self.cluster_ids[c];
                    let cn = &self.norms[c];
                    let count = ci.len();
                    for i in 0..count {
                        // ||q - v||^2 = ||q||^2 + ||v||^2 - 2*q·v
                        let dot = dot_product_f32(query, &cv[i * DIM..(i + 1) * DIM]);
                        let d = q_norm + cn[i] - 2.0 * dot;
                        if heap.len() < k {
                            heap.push((d, ci[i]));
                            if heap.len() == k {
                                heap.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                            }
                        } else if d < heap[k - 1].0 {
                            heap[k - 1] = (d, ci[i]);
                            let mut j = k - 1;
                            while j > 0 && heap[j].0 < heap[j - 1].0 {
                                heap.swap(j, j - 1);
                                j -= 1;
                            }
                        }
                    }
                }
                heap
            })
            .collect();

        let mut sorted = results;
        sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        sorted.truncate(k);

        sorted.into_iter().map(|(d, id)| SearchResult {
            id,
            distance: (d as f64).sqrt(),
        }).collect()
    }
}

#[inline]
fn nearest_centroid(vector: &[f32], centroids: &[f32], n_clusters: usize) -> usize {
    let mut best = 0;
    let mut best_dist = f32::MAX;
    for c in 0..n_clusters {
        let d = l2_distance_squared(vector, &centroids[c * DIM..(c + 1) * DIM]);
        if d < best_dist { best_dist = d; best = c; }
    }
    best
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

fn kmeans(vectors: &[f32], n: usize, n_clusters: usize, n_iters: usize) -> Vec<f32> {
    let mut rng = 42u64;
    let mut chosen = std::collections::HashSet::new();
    let mut centroids = Vec::with_capacity(n_clusters * DIM);
    while chosen.len() < n_clusters {
        let idx = splitmix64(&mut rng) as usize % n;
        if chosen.insert(idx) {
            centroids.extend_from_slice(&vectors[idx * DIM..(idx + 1) * DIM]);
        }
    }
    let mut assignments = vec![0usize; n];

    for _ in 0..n_iters {
        let cref = &centroids;
        assignments.par_iter_mut().enumerate().for_each(|(i, a)| {
            let off = i * DIM;
            let v = unsafe { vectors.get_unchecked(off..off + DIM) };
            let mut best = 0usize; let mut bd = f32::MAX;
            for c in 0..n_clusters {
                let d = l2_distance_squared(v, &cref[c * DIM..(c + 1) * DIM]);
                if d < bd { bd = d; best = c; }
            }
            *a = best;
        });

        let (nc, ct): (Vec<f32>, Vec<usize>) = (0..n)
            .into_par_iter()
            .fold(
                || (vec![0.0f32; n_clusters * DIM], vec![0usize; n_clusters]),
                |(mut cs, mut ns), i| {
                    let c = assignments[i]; let vo = i * DIM; let co = c * DIM;
                    ns[c] += 1;
                    for j in 0..DIM { unsafe { cs[co + j] += *vectors.get_unchecked(vo + j); } }
                    (cs, ns)
                },
            )
            .reduce(
                || (vec![0.0f32; n_clusters * DIM], vec![0usize; n_clusters]),
                |(mut c1, mut n1), (c2, n2)| {
                    for i in 0..(n_clusters * DIM) { c1[i] += c2[i]; }
                    for i in 0..n_clusters { n1[i] += n2[i]; }
                    (c1, n1)
                },
            );

        for c in 0..n_clusters {
            if ct[c] > 0 {
                let co = c * DIM; let inv = 1.0 / ct[c] as f32;
                for j in 0..DIM { centroids[co + j] = nc[co + j] * inv; }
            } else {
                let idx = splitmix64(&mut rng) as usize % n;
                centroids[c * DIM..(c + 1) * DIM].copy_from_slice(&vectors[idx * DIM..(idx + 1) * DIM]);
            }
        }
    }
    centroids
}
