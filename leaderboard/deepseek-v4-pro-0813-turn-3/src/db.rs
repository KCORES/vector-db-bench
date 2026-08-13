use crate::api::*;
use crate::distance::dot_avx2_128;
use rayon::prelude::*;
use std::sync::{Arc, RwLock};

const DIM: usize = 128;

// IVF index parameters. K=1024 with nprobe=24 probes 2.34375% of the dataset.
const K: usize = 1024;
const NPROBE: usize = 24;
const SAMPLE_SIZE: usize = 60_000;
const KMEANS_ITERS: usize = 10;
const BUILD_THRESHOLD: usize = 1_000_000;

struct Storage {
    ids: Vec<u64>,
    data: Vec<f32>, // ids.len() * DIM
    norms: Vec<f32>, // squared L2 norm of each vector
}

impl Storage {
    fn new() -> Self {
        Storage {
            ids: Vec::new(),
            data: Vec::new(),
            norms: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.ids.len()
    }

    fn push(&mut self, id: u64, vector: &[f32]) {
        debug_assert_eq!(vector.len(), DIM);
        self.ids.push(id);
        self.data.extend_from_slice(vector);
        self.norms.push(norm_sq_128(vector));
    }

    fn extend_bulk(&mut self, vectors: Vec<(u64, Vec<f32>)>) {
        self.ids.reserve(vectors.len());
        self.data.reserve(vectors.len() * DIM);
        self.norms.reserve(vectors.len());
        for (id, v) in vectors {
            debug_assert_eq!(v.len(), DIM);
            self.ids.push(id);
            self.norms.push(norm_sq_128(&v));
            self.data.extend_from_slice(&v);
        }
    }
}

struct Index {
    k: usize,
    centroids: Vec<f32>, // k * DIM
    centroid_norms: Vec<f32>, // squared L2 norm of each centroid
    offsets: Vec<u32>, // k + 1 offsets into cluster-ordered storage
}

struct DBInner {
    storage: Storage,
    index: Option<Arc<Index>>,
}

pub struct VectorDB {
    inner: RwLock<DBInner>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: RwLock::new(DBInner {
                storage: Storage::new(),
                index: None,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write().unwrap();
        inner.storage.push(id, &vector);
        // The old index no longer matches the storage layout.
        inner.index = None;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        if count == 0 {
            return 0;
        }

        {
            let mut inner = self.inner.write().unwrap();
            inner.storage.extend_bulk(vectors);
            inner.index = None;
        }

        // Build an index once the dataset reaches the intended benchmark size.
        // Building only at the threshold avoids repeated expensive rebuilds if
        // the loader splits the payload into several bulk_insert calls.
        let should_build = {
            let inner = self.inner.read().unwrap();
            inner.storage.len() >= BUILD_THRESHOLD && inner.index.is_none()
        };

        if should_build {
            let (index, reordered_storage) = {
                let inner = self.inner.read().unwrap();
                build_index(&inner.storage)
            };

            let mut inner = self.inner.write().unwrap();
            inner.storage = reordered_storage;
            inner.index = Some(Arc::new(index));
        }

        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        debug_assert_eq!(vector.len(), DIM);
        let inner = self.inner.read().unwrap();
        match inner.index.as_ref() {
            Some(index) => search_index(&inner.storage, index, vector, top_k),
            None => brute_force_search(&inner.storage, vector, top_k),
        }
    }
}

#[inline]
fn norm_sq_128(v: &[f32]) -> f32 {
    debug_assert_eq!(v.len(), DIM);
    unsafe { dot_avx2_128(v.as_ptr(), v.as_ptr()) }
}

#[inline]
unsafe fn l2_sq_from_dot(
    query: *const f32,
    vec: *const f32,
    query_norm: f32,
    vec_norm: f32,
) -> f32 {
    let dot = dot_avx2_128(query, vec);
    (query_norm + vec_norm - 2.0 * dot).max(0.0)
}

#[inline(always)]
unsafe fn nearest_centroid_dot(
    vec: *const f32,
    vec_norm: f32,
    centroids: *const f32,
    centroid_norms: *const f32,
    k: usize,
) -> u32 {
    let mut best_idx = 0u32;
    let mut best_d = f32::MAX;
    for c in 0..k {
        let dot = dot_avx2_128(vec, centroids.add(c * DIM));
        let d = (vec_norm + *centroid_norms.add(c) - 2.0 * dot).max(0.0);
        if d < best_d {
            best_d = d;
            best_idx = c as u32;
        }
    }
    best_idx
}

#[inline]
fn push_topk(best: &mut Vec<(f32, u64)>, item: (f32, u64), k: usize) {
    if best.len() < k {
        let pos = best.partition_point(|&(d, _)| d <= item.0);
        best.insert(pos, item);
    } else if item.0 < best[k - 1].0 {
        best.pop();
        let pos = best.partition_point(|&(d, _)| d <= item.0);
        best.insert(pos, item);
    }
}

fn brute_force_search(storage: &Storage, query: &[f32], top_k: u32) -> Vec<SearchResult> {
    let k = top_k.max(1) as usize;
    let mut best: Vec<(f32, u64)> = Vec::with_capacity(k);
    let query_norm = norm_sq_128(query);
    let q = query.as_ptr();

    for i in 0..storage.len() {
        let d = unsafe {
            l2_sq_from_dot(
                q,
                storage.data.as_ptr().add(i * DIM),
                query_norm,
                *storage.norms.get_unchecked(i),
            )
        };
        push_topk(&mut best, (d, storage.ids[i]), k);
    }

    best.into_iter()
        .map(|(d, id)| SearchResult {
            id,
            distance: (d as f64).sqrt(),
        })
        .collect()
}

fn search_index(
    storage: &Storage,
    index: &Index,
    query: &[f32],
    top_k: u32,
) -> Vec<SearchResult> {
    let k = top_k.max(1) as usize;
    let query_norm = norm_sq_128(query);
    let q = query.as_ptr();
    let nprobe = NPROBE.min(index.k);

    // Distances to all coarse centroids.
    let mut centroid_dists: Vec<(f32, u32)> = Vec::with_capacity(index.k);
    for c in 0..index.k {
        let d = unsafe {
            l2_sq_from_dot(
                q,
                index.centroids.as_ptr().add(c * DIM),
                query_norm,
                *index.centroid_norms.get_unchecked(c),
            )
        };
        centroid_dists.push((d, c as u32));
    }

    centroid_dists.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    let mut best: Vec<(f32, u64)> = Vec::with_capacity(k);
    for &(_, c) in centroid_dists.iter().take(nprobe) {
        let start = index.offsets[c as usize] as usize;
        let end = index.offsets[c as usize + 1] as usize;
        for i in start..end {
            let d = unsafe {
                l2_sq_from_dot(
                    q,
                    storage.data.as_ptr().add(i * DIM),
                    query_norm,
                    *storage.norms.get_unchecked(i),
                )
            };
            push_topk(&mut best, (d, storage.ids[i]), k);
        }
    }

    best.into_iter()
        .map(|(d, id)| SearchResult {
            id,
            distance: (d as f64).sqrt(),
        })
        .collect()
}

fn sample_vectors(storage: &Storage, max_samples: usize) -> Vec<f32> {
    let n = storage.len();
    let take = n.min(max_samples);
    let mut sample = Vec::with_capacity(take * DIM);
    if take == n {
        sample.extend_from_slice(&storage.data);
    } else {
        let step = n / take;
        for i in 0..take {
            let idx = i * step;
            sample.extend_from_slice(&storage.data[idx * DIM..(idx + 1) * DIM]);
        }
    }
    sample
}

fn init_centroids(sample: &[f32], k: usize) -> Vec<f32> {
    let sample_len = sample.len() / DIM;
    let mut centroids = vec![0.0f32; k * DIM];
    for c in 0..k {
        let idx = if sample_len >= k {
            c * sample_len / k
        } else {
            c % sample_len
        };
        centroids[c * DIM..(c + 1) * DIM].copy_from_slice(&sample[idx * DIM..(idx + 1) * DIM]);
    }
    centroids
}

fn recompute_centroid_norms(centroids: &[f32], centroid_norms: &mut [f32], k: usize) {
    for c in 0..k {
        centroid_norms[c] = norm_sq_128(&centroids[c * DIM..(c + 1) * DIM]);
    }
}

fn build_index(storage: &Storage) -> (Index, Storage) {
    let n = storage.len();
    let k = K.min(n);
    debug_assert!(k > 0);

    let sample = sample_vectors(storage, SAMPLE_SIZE);
    let mut centroids = init_centroids(&sample, k);
    let mut centroid_norms = vec![0.0f32; k];
    recompute_centroid_norms(&centroids, &mut centroid_norms, k);

    // Lloyd iterations on the sample.
    for _ in 0..KMEANS_ITERS {
        let assignments: Vec<u32> = sample
            .par_chunks(DIM)
            .map(|v| unsafe {
                nearest_centroid_dot(
                    v.as_ptr(),
                    dot_avx2_128(v.as_ptr(), v.as_ptr()),
                    centroids.as_ptr(),
                    centroid_norms.as_ptr(),
                    k,
                )
            })
            .collect();

        let mut sums = vec![0.0f32; k * DIM];
        let mut counts = vec![0u32; k];
        for (i, &c) in assignments.iter().enumerate() {
            let ci = c as usize;
            counts[ci] += 1;
            let v = &sample[i * DIM..(i + 1) * DIM];
            let s = &mut sums[ci * DIM..(ci + 1) * DIM];
            for d in 0..DIM {
                s[d] += v[d];
            }
        }

        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                for d in 0..DIM {
                    centroids[c * DIM + d] = sums[c * DIM + d] * inv;
                }
            } else {
                // Reinitialize an empty cluster from a deterministic sample vector.
                let sample_len = sample.len() / DIM;
                let idx = (c * 7919) % sample_len;
                centroids[c * DIM..(c + 1) * DIM]
                    .copy_from_slice(&sample[idx * DIM..(idx + 1) * DIM]);
            }
        }

        recompute_centroid_norms(&centroids, &mut centroid_norms, k);
    }

    // Assign every base vector to its nearest centroid.
    let assignment: Vec<u32> = (0..n)
        .into_par_iter()
        .map(|i| unsafe {
            nearest_centroid_dot(
                storage.data.as_ptr().add(i * DIM),
                *storage.norms.get_unchecked(i),
                centroids.as_ptr(),
                centroid_norms.as_ptr(),
                k,
            )
        })
        .collect();

    let mut sizes = vec![0usize; k];
    for &c in &assignment {
        sizes[c as usize] += 1;
    }
    let mut offsets = vec![0u32; k + 1];
    for c in 0..k {
        offsets[c + 1] = offsets[c] + sizes[c] as u32;
    }

    // Reorder vectors cluster-major so probing reads contiguous memory.
    let mut new_ids = vec![0u64; n];
    let mut new_data = vec![0.0f32; n * DIM];
    let mut new_norms = vec![0.0f32; n];
    let mut cursor = vec![0usize; k];
    for c in 0..k {
        cursor[c] = offsets[c] as usize;
    }

    for i in 0..n {
        let ci = assignment[i] as usize;
        let dst = cursor[ci];
        cursor[ci] += 1;
        new_ids[dst] = storage.ids[i];
        new_norms[dst] = storage.norms[i];
        new_data[dst * DIM..(dst + 1) * DIM]
            .copy_from_slice(&storage.data[i * DIM..(i + 1) * DIM]);
    }

    let index = Index {
        k,
        centroids,
        centroid_norms,
        offsets,
    };
    let new_storage = Storage {
        ids: new_ids,
        data: new_data,
        norms: new_norms,
    };
    (index, new_storage)
}
