use parking_lot::RwLock;
use rayon::prelude::*;
use rayon::ThreadPoolBuilder;
use std::collections::BinaryHeap;
use std::sync::Once;
use crate::api::SearchResult;
use crate::distance::l2_distance_raw;

const DIM: usize = 128;
const NUM_CLUSTERS: usize = 1024;
const NUM_PROBES: usize = 32;

static INIT: Once = Once::new();

fn init_rayon_pool() {
    INIT.call_once(|| {
        ThreadPoolBuilder::new()
            .num_threads(4)
            .build_global()
            .unwrap();
    });
}

struct IVFIndex {
    centroids: Vec<f32>,
    bucket_starts: Vec<usize>,
    bucket_sizes: Vec<usize>,
}

pub struct VectorDB {
    ids: RwLock<Vec<u64>>,
    data: RwLock<Vec<f32>>,
    index: RwLock<Option<IVFIndex>>,
}

impl VectorDB {
    pub fn new() -> Self {
        init_rayon_pool();
        Self {
            ids: RwLock::new(Vec::with_capacity(1_100_000)),
            data: RwLock::new(Vec::with_capacity(1_100_000 * DIM)),
            index: RwLock::new(None),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        assert_eq!(vector.len(), DIM);
        let mut ids = self.ids.write();
        let mut data = self.data.write();
        ids.push(id);
        data.extend_from_slice(&vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut ids = self.ids.write();
        let mut data = self.data.write();
        let n = vectors.len();
        ids.reserve(n);
        data.reserve(n * DIM);
        for (id, vec) in vectors {
            assert_eq!(vec.len(), DIM);
            ids.push(id);
            data.extend_from_slice(&vec);
        }
        n
    }

    fn build_index(&self) {
        let mut index_guard = self.index.write();
        if index_guard.is_some() {
            return;
        }

        let mut ids = self.ids.write();
        let mut data = self.data.write();
        let n = ids.len();
        if n == 0 {
            return;
        }

        let actual_clusters = NUM_CLUSTERS.min(n);

        // Pick centroids by sampling evenly from the dataset
        let mut centroids = vec![0.0f32; actual_clusters * DIM];
        for c in 0..actual_clusters {
            let sample_idx = (c * n) / actual_clusters;
            centroids[c * DIM..(c + 1) * DIM]
                .copy_from_slice(&data[sample_idx * DIM..(sample_idx + 1) * DIM]);
        }

        // Assign each vector to nearest centroid (parallel)
        let centroids_addr = centroids.as_ptr() as usize;
        let data_addr = data.as_ptr() as usize;

        let assignments: Vec<u16> = (0..n)
            .into_par_iter()
            .map(|i| {
                let vec_offset = i * DIM;
                let mut best_dist = f64::INFINITY;
                let mut best_cluster = 0u16;
                for c in 0..actual_clusters {
                    let dist = unsafe {
                        l2_distance_centric(
                            (data_addr + vec_offset * 4) as *const f32,
                            (centroids_addr + c * DIM * 4) as *const f32,
                        )
                    };
                    if dist < best_dist {
                        best_dist = dist;
                        best_cluster = c as u16;
                    }
                }
                best_cluster
            })
            .collect();

        // Sort vectors by cluster assignment
        let mut indexed: Vec<(u16, usize)> = (0..n).map(|i| (assignments[i], i)).collect();
        indexed.sort_unstable_by_key(|&(c, _)| c);

        // Reorder ids and data
        let ids_orig: Vec<u64> = ids.to_vec();
        let data_orig: Vec<f32> = data.to_vec();
        for (new_pos, &(_, old_pos)) in indexed.iter().enumerate() {
            ids[new_pos] = ids_orig[old_pos];
            let new_off = new_pos * DIM;
            let old_off = old_pos * DIM;
            data[new_off..new_off + DIM].copy_from_slice(&data_orig[old_off..old_off + DIM]);
        }

        // Compute bucket starts and sizes
        let mut bucket_sizes = vec![0usize; actual_clusters];
        for &(cluster, _) in &indexed {
            bucket_sizes[cluster as usize] += 1;
        }
        let mut bucket_starts = vec![0usize; actual_clusters];
        let mut offset = 0usize;
        for c in 0..actual_clusters {
            bucket_starts[c] = offset;
            offset += bucket_sizes[c];
        }

        *index_guard = Some(IVFIndex {
            centroids,
            bucket_starts,
            bucket_sizes,
        });
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        assert_eq!(query.len(), DIM);

        {
            let index_guard = self.index.read();
            if let Some(index) = index_guard.as_ref() {
                return self.search_with_index(query, top_k, index);
            }
        }

        self.build_index();

        let index_guard = self.index.read();
        let index = index_guard.as_ref().expect("Index should have been built");
        self.search_with_index(query, top_k, index)
    }

    fn search_with_index(&self, query: &[f32], top_k: u32, index: &IVFIndex) -> Vec<SearchResult> {
        let ids_guard = self.ids.read();
        let data_guard = self.data.read();
        let n = ids_guard.len();
        let k = top_k as usize;

        if n == 0 {
            return Vec::new();
        }

        let num_clusters = index.bucket_starts.len();

        // Step 1: Find nearest centroids
        let query_addr = query.as_ptr() as usize;
        let centroids_addr = index.centroids.as_ptr() as usize;

        let mut centroid_dists: Vec<(usize, f64)> = (0..num_clusters)
            .map(|c| unsafe {
                let dist = l2_distance_centric(
                    query_addr as *const f32,
                    (centroids_addr + c * DIM * 4) as *const f32,
                );
                (c, dist)
            })
            .collect();
        centroid_dists.sort_unstable_by(|a, b| {
            a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        let actual_probes = NUM_PROBES.min(num_clusters);
        let probe_clusters: Vec<usize> = centroid_dists[..actual_probes]
            .iter()
            .map(|&(c, _)| c)
            .collect();

        let ids_static: &'static [u64] = unsafe { std::mem::transmute(&ids_guard[..]) };
        let data_static: &'static [f32] = unsafe { std::mem::transmute(&data_guard[..]) };

        // Step 2: Search within probed clusters (parallel over clusters)
        let heap: BinaryHeap<(u64, u64)> = probe_clusters
            .par_iter()
            .fold(
                || BinaryHeap::with_capacity(k + 1),
                |mut heap, &cluster| {
                    let start = index.bucket_starts[cluster];
                    let size = index.bucket_sizes[cluster];
                    if size == 0 {
                        return heap;
                    }
                    unsafe {
                        let qptr = query_addr as *const f32;
                        let dptr = data_static.as_ptr();
                        let iptr = ids_static.as_ptr();
                        for j in 0..size {
                            let vi = start + j;
                            let dist = l2_distance_raw(qptr, dptr.add(vi * DIM));
                            let id = *iptr.add(vi);

                            if heap.len() < k {
                                heap.push((dist.to_bits(), id));
                            } else {
                                let top_dist = f64::from_bits(heap.peek().unwrap().0);
                                if dist < top_dist {
                                    heap.pop();
                                    heap.push((dist.to_bits(), id));
                                }
                            }
                        }
                    }
                    heap
                },
            )
            .reduce(
                || BinaryHeap::with_capacity(k + 1),
                |mut a, b| {
                    for (dist_bits, id) in b {
                        let dist = f64::from_bits(dist_bits);
                        if a.len() < k {
                            a.push((dist_bits, id));
                        } else {
                            let top_dist = f64::from_bits(a.peek().unwrap().0);
                            if dist < top_dist {
                                a.pop();
                                a.push((dist_bits, id));
                            }
                        }
                    }
                    a
                },
            );

        let mut results: Vec<SearchResult> = heap
            .into_iter()
            .map(|(dist_bits, id)| SearchResult {
                id,
                distance: f64::from_bits(dist_bits),
            })
            .collect();

        results.sort_by(|a, b| {
            a.distance
                .partial_cmp(&b.distance)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        results
    }
}

/// AVX-512 L2 distance for 128-dim vectors using raw pointers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_centric(a: *const f32, b: *const f32) -> f64 {
    use std::arch::x86_64::*;

    let d0 = _mm512_sub_ps(_mm512_loadu_ps(a), _mm512_loadu_ps(b));
    let d1 = _mm512_sub_ps(_mm512_loadu_ps(a.add(16)), _mm512_loadu_ps(b.add(16)));
    let d2 = _mm512_sub_ps(_mm512_loadu_ps(a.add(32)), _mm512_loadu_ps(b.add(32)));
    let d3 = _mm512_sub_ps(_mm512_loadu_ps(a.add(48)), _mm512_loadu_ps(b.add(48)));
    let d4 = _mm512_sub_ps(_mm512_loadu_ps(a.add(64)), _mm512_loadu_ps(b.add(64)));
    let d5 = _mm512_sub_ps(_mm512_loadu_ps(a.add(80)), _mm512_loadu_ps(b.add(80)));
    let d6 = _mm512_sub_ps(_mm512_loadu_ps(a.add(96)), _mm512_loadu_ps(b.add(96)));
    let d7 = _mm512_sub_ps(_mm512_loadu_ps(a.add(112)), _mm512_loadu_ps(b.add(112)));

    let s0 = _mm512_fmadd_ps(d0, d0, _mm512_mul_ps(d1, d1));
    let s1 = _mm512_fmadd_ps(d2, d2, _mm512_mul_ps(d3, d3));
    let s2 = _mm512_fmadd_ps(d4, d4, _mm512_mul_ps(d5, d5));
    let s3 = _mm512_fmadd_ps(d6, d6, _mm512_mul_ps(d7, d7));
    let sum = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));

    let mut arr = [0f32; 16];
    _mm512_storeu_ps(arr.as_mut_ptr(), sum);
    arr.iter().map(|v| *v as f64).sum()
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn l2_distance_centric(_a: *const f32, _b: *const f32) -> f64 {
    unimplemented!()
}