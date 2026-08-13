use crate::api::*;
use crate::distance::{l2_distance, l2_distance_sq_f32, l2_sq_impl};
use rayon::prelude::*;
use std::arch::x86_64::*;
use std::sync::RwLock;

const DIM: usize = 128;
const N_CLUSTERS: usize = 1024;
const N_PROBE: usize = 24;
const KMEANS_ITERS: usize = 10;
const TRAIN_SAMPLE: usize = 60_000;

struct IVFIndex {
    centroids: Vec<f32>,
    cluster_starts: Vec<usize>,
}

struct DBInner {
    data: Vec<f32>,
    ids: Vec<u64>,
    index: Option<IVFIndex>,
    pending_data: Vec<f32>,
    pending_ids: Vec<u64>,
}

impl DBInner {
    fn build_index(&mut self) {
        let n = self.ids.len();
        if n == 0 { return; }

        if n < N_CLUSTERS * 2 {
            let centroids = self.data.clone();
            let mut cs = vec![0usize; n + 1];
            for i in 0..n { cs[i + 1] = i + 1; }
            self.index = Some(IVFIndex { centroids, cluster_starts: cs });
            return;
        }

        let sample_size = TRAIN_SAMPLE.min(n);
        let step = n / sample_size;
        let mut training: Vec<f32> = Vec::with_capacity(sample_size * DIM);
        for i in (0..n).step_by(step.max(1)).take(sample_size) {
            training.extend_from_slice(&self.data[i * DIM..(i + 1) * DIM]);
        }
        let actual_sample = training.len() / DIM;

        let init_c = centroids_init(&training, actual_sample, N_CLUSTERS);
        let (centroids, assignments) = kmeans(&self.data, n, &init_c, KMEANS_ITERS);

        let mut cluster_sizes = vec![0usize; N_CLUSTERS];
        for &a in &assignments { cluster_sizes[a] += 1; }

        let mut cluster_starts = vec![0usize; N_CLUSTERS + 1];
        for i in 0..N_CLUSTERS { cluster_starts[i + 1] = cluster_starts[i] + cluster_sizes[i]; }

        let mut new_data = vec![0.0f32; n * DIM];
        let mut new_ids = vec![0u64; n];
        let mut offsets = cluster_starts[..N_CLUSTERS].to_vec();

        for i in 0..n {
            let c = assignments[i];
            let dst = offsets[c];
            new_data[dst * DIM..(dst + 1) * DIM]
                .copy_from_slice(&self.data[i * DIM..(i + 1) * DIM]);
            new_ids[dst] = self.ids[i];
            offsets[c] += 1;
        }

        self.data = new_data;
        self.ids = new_ids;
        self.index = Some(IVFIndex { centroids, cluster_starts });
    }
}

fn centroids_init(training: &[f32], n_train: usize, k: usize) -> Vec<f32> {
    let mut centroids = vec![0.0f32; k * DIM];
    let step = if n_train > k { n_train / k } else { 1 };
    for i in 0..k {
        let src = (i * step).min(n_train - 1);
        centroids[i * DIM..(i + 1) * DIM]
            .copy_from_slice(&training[src * DIM..(src + 1) * DIM]);
    }
    centroids
}

fn kmeans(data: &[f32], n: usize, init_centroids: &[f32], iterations: usize) -> (Vec<f32>, Vec<usize>) {
    let k = init_centroids.len() / DIM;
    let mut centroids = init_centroids.to_vec();
    let mut assignments = vec![0usize; n];

    for _ in 0..iterations {
        assignments.par_iter_mut().enumerate().for_each(|(i, a)| {
            let v = &data[i * DIM..(i + 1) * DIM];
            let mut best_d = f32::MAX;
            let mut best_c = 0usize;
            for j in 0..k {
                let c = &centroids[j * DIM..(j + 1) * DIM];
                let d = l2_distance_sq_f32(v, c);
                if d < best_d { best_d = d; best_c = j; }
            }
            *a = best_c;
        });

        let nt = rayon::current_num_threads();
        let chunk = (n + nt - 1) / nt;
        let results: Vec<(Vec<f32>, Vec<usize>)> = (0..nt)
            .into_par_iter()
            .map(|t| {
                let s = t * chunk;
                let e = (s + chunk).min(n);
                let mut sums = vec![0.0f32; k * DIM];
                let mut counts = vec![0usize; k];
                for i in s..e {
                    let c = assignments[i];
                    counts[c] += 1;
                    for d in 0..DIM { sums[c * DIM + d] += data[i * DIM + d]; }
                }
                (sums, counts)
            }).collect();

        let mut new_c = vec![0.0f32; k * DIM];
        let mut counts = vec![0usize; k];
        for (sums, cnts) in &results {
            for j in 0..k {
                counts[j] += cnts[j];
                for d in 0..DIM { new_c[j * DIM + d] += sums[j * DIM + d]; }
            }
        }
        for j in 0..k {
            if counts[j] > 0 {
                let inv = 1.0 / counts[j] as f32;
                for d in 0..DIM { new_c[j * DIM + d] *= inv; }
            } else {
                new_c[j * DIM..(j + 1) * DIM].copy_from_slice(&centroids[j * DIM..(j + 1) * DIM]);
            }
        }
        centroids = new_c;
    }
    (centroids, assignments)
}

pub struct VectorDB {
    inner: RwLock<DBInner>,
}

struct TopKCollector {
    dists: [u32; 10],
    ids: [u64; 10],
    count: usize,
    k: usize,
    max_idx: usize,
    threshold: u32,
}

impl TopKCollector {
    #[inline(always)]
    fn new(k: usize) -> Self {
        Self { dists: [u32::MAX; 10], ids: [0; 10], count: 0, k: k.min(10), max_idx: 0, threshold: u32::MAX }
    }

    #[inline(always)]
    fn consider(&mut self, dist_bits: u32, id: u64) {
        if dist_bits >= self.threshold { return; }
        if self.count < self.k {
            self.dists[self.count] = dist_bits;
            self.ids[self.count] = id;
            self.count += 1;
            if self.count == self.k { self.rebuild_max(); }
        } else {
            self.dists[self.max_idx] = dist_bits;
            self.ids[self.max_idx] = id;
            self.rebuild_max();
        }
    }

    #[inline]
    fn rebuild_max(&mut self) {
        let mut mv = 0u32;
        let mut mi = 0;
        for i in 0..self.k {
            if self.dists[i] > mv { mv = self.dists[i]; mi = i; }
        }
        self.max_idx = mi;
        self.threshold = mv;
    }

    fn into_results(self) -> Vec<SearchResult> {
        let mut pairs: Vec<(u32, u64)> = self.dists[..self.count]
            .iter().zip(self.ids[..self.count].iter())
            .map(|(&d, &id)| (d, id)).collect();
        pairs.sort_unstable_by_key(|&(b, _)| b);
        pairs.into_iter().map(|(bits, id)| SearchResult {
            id,
            distance: (f32::from_bits(bits) as f64).sqrt(),
        }).collect()
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn search_inner(
    query: *const f32,
    data: *const f32,
    ids: *const u64,
    centroids: *const f32,
    cluster_starts: &[usize],
    n_clusters: usize,
    n_probe: usize,
    k: usize,
) -> TopKCollector {
    let mut cdists: Vec<(u32, usize)> = Vec::with_capacity(n_clusters);
    for i in 0..n_clusters {
        let d = l2_sq_impl(query, centroids.add(i * DIM), DIM);
        cdists.push((d.to_bits(), i));
    }

    let actual_probe = n_probe.min(n_clusters);
    if actual_probe < cdists.len() {
        cdists.select_nth_unstable(actual_probe - 1);
    }

    let mut collector = TopKCollector::new(k);

    for idx in 0..actual_probe {
        let cid = cdists[idx].1;
        let start = cluster_starts[cid];
        let end = cluster_starts[cid + 1];
        let len = end - start;
        
        let mut i = start;
        while i < end {
            // Prefetch 8 vectors ahead
            if i + 8 < end {
                _mm_prefetch(data.add((i + 8) * DIM) as *const i8, _MM_HINT_T0);
            }
            let d = l2_sq_impl(query, data.add(i * DIM), DIM);
            let id = *ids.add(i);
            collector.consider(d.to_bits(), id);
            i += 1;
        }
    }

    collector
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: RwLock::new(DBInner {
                data: Vec::new(), ids: Vec::new(), index: None,
                pending_data: Vec::new(), pending_ids: Vec::new(),
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write().unwrap();
        if inner.index.is_some() {
            inner.pending_data.extend_from_slice(&vector);
            inner.pending_ids.push(id);
        } else {
            inner.data.extend_from_slice(&vector);
            inner.ids.push(id);
        }
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut inner = self.inner.write().unwrap();
        inner.data.reserve(count * DIM);
        inner.ids.reserve(count);
        for (id, vec) in vectors {
            inner.data.extend_from_slice(&vec);
            inner.ids.push(id);
        }
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        {
            let needs_build = {
                let inner = self.inner.read().unwrap();
                inner.index.is_none() && !inner.ids.is_empty()
            };
            if needs_build {
                let mut inner = self.inner.write().unwrap();
                if inner.index.is_none() && !inner.ids.is_empty() {
                    inner.build_index();
                }
            }
        }

        let inner = self.inner.read().unwrap();
        let k = top_k as usize;

        if inner.index.is_none() {
            return brute_force_search(&inner.data, &inner.ids, vector, k);
        }

        let index = inner.index.as_ref().unwrap();
        let n_clusters = index.cluster_starts.len() - 1;

        let mut collector = unsafe {
            search_inner(
                vector.as_ptr(),
                inner.data.as_ptr(),
                inner.ids.as_ptr(),
                index.centroids.as_ptr(),
                &index.cluster_starts,
                n_clusters,
                N_PROBE,
                k,
            )
        };

        for i in 0..inner.pending_ids.len() {
            let v = &inner.pending_data[i * DIM..(i + 1) * DIM];
            let d = l2_distance_sq_f32(vector, v);
            collector.consider(d.to_bits(), inner.pending_ids[i]);
        }

        collector.into_results()
    }
}

fn brute_force_search(data: &[f32], ids: &[u64], query: &[f32], k: usize) -> Vec<SearchResult> {
    let mut collector = TopKCollector::new(k);
    for i in 0..ids.len() {
        let v = &data[i * DIM..(i + 1) * DIM];
        let d = l2_distance_sq_f32(query, v);
        collector.consider(d.to_bits(), ids[i]);
    }
    collector.into_results()
}
