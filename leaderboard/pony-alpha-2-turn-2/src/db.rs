use crate::api::*;
use rayon::prelude::*;
use std::collections::BinaryHeap;
use std::sync::RwLock;

/// Wrapper for f32 that implements Ord for use in BinaryHeap (max-heap).
#[derive(Clone, Copy, PartialEq)]
struct OrdF32(f32);

impl Eq for OrdF32 {}

impl PartialOrd for OrdF32 {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdF32 {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .partial_cmp(&other.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    }
}

struct DBData {
    ids: Vec<u64>,
    vectors: Vec<f32>,
}

pub struct VectorDB {
    data: RwLock<DBData>,
    pool: rayon::ThreadPool,
}

type Heap = BinaryHeap<(OrdF32, usize)>;

impl VectorDB {
    pub fn new() -> Self {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        VectorDB {
            data: RwLock::new(DBData {
                ids: Vec::new(),
                vectors: Vec::new(),
            }),
            pool,
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut data = self.data.write().unwrap();
        data.ids.push(id);
        data.vectors.extend_from_slice(&vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut data = self.data.write().unwrap();
        let count = vectors.len();
        data.ids.reserve(count);
        data.vectors.reserve(count * 128);
        for (id, vector) in vectors {
            data.ids.push(id);
            data.vectors.extend_from_slice(&vector);
        }
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let data = self.data.read().unwrap();
        let k = top_k as usize;
        let n = data.ids.len();
        if n == 0 || k == 0 {
            return Vec::new();
        }

        // Pass slices (which are Send+Sync) to the parallel search
        let vectors = &*data.vectors;
        let ids = &*data.ids;

        self.pool.install(|| {
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx512f") {
                    return unsafe { search_avx512(vectors, ids, vector, k, n) };
                }
            }
            search_scalar(vectors, ids, vector, k, n)
        })
    }
}

/// AVX-512 brute-force search, parallelized across 4 threads via rayon.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn search_avx512(
    vectors: &[f32],
    ids: &[u64],
    query: &[f32],
    k: usize,
    n: usize,
) -> Vec<SearchResult> {
    use std::arch::x86_64::*;

    let num_chunks = 16;
    let chunk_size = (n + num_chunks - 1) / num_chunks;

    let heap: Heap = (0..num_chunks)
        .into_par_iter()
        .fold(
            || Heap::with_capacity(k + 1),
            |mut heap, ci| {
                let start_vec = ci * chunk_size;
                let end_vec = (start_vec + chunk_size).min(n);
                let base = vectors.as_ptr().add(start_vec * 128);
                let count = end_vec - start_vec;

                let q0 = _mm512_loadu_ps(query.as_ptr());
                let q1 = _mm512_loadu_ps(query.as_ptr().add(16));
                let q2 = _mm512_loadu_ps(query.as_ptr().add(32));
                let q3 = _mm512_loadu_ps(query.as_ptr().add(48));
                let q4 = _mm512_loadu_ps(query.as_ptr().add(64));
                let q5 = _mm512_loadu_ps(query.as_ptr().add(80));
                let q6 = _mm512_loadu_ps(query.as_ptr().add(96));
                let q7 = _mm512_loadu_ps(query.as_ptr().add(112));

                let mut worst_sq = if heap.len() >= k {
                    heap.peek().unwrap().0 .0
                } else {
                    f32::MAX
                };

                for i in 0..count {
                    let vp = base.add(i * 128);

                    let mut s0 = _mm512_setzero_ps();
                    let mut s1 = _mm512_setzero_ps();
                    let mut s2 = _mm512_setzero_ps();
                    let mut s3 = _mm512_setzero_ps();

                    let t = _mm512_sub_ps(_mm512_loadu_ps(vp), q0);
                    s0 = _mm512_fmadd_ps(t, t, s0);
                    let t = _mm512_sub_ps(_mm512_loadu_ps(vp.add(16)), q1);
                    s1 = _mm512_fmadd_ps(t, t, s1);
                    let t = _mm512_sub_ps(_mm512_loadu_ps(vp.add(32)), q2);
                    s2 = _mm512_fmadd_ps(t, t, s2);
                    let t = _mm512_sub_ps(_mm512_loadu_ps(vp.add(48)), q3);
                    s3 = _mm512_fmadd_ps(t, t, s3);
                    let t = _mm512_sub_ps(_mm512_loadu_ps(vp.add(64)), q4);
                    s0 = _mm512_fmadd_ps(t, t, s0);
                    let t = _mm512_sub_ps(_mm512_loadu_ps(vp.add(80)), q5);
                    s1 = _mm512_fmadd_ps(t, t, s1);
                    let t = _mm512_sub_ps(_mm512_loadu_ps(vp.add(96)), q6);
                    s2 = _mm512_fmadd_ps(t, t, s2);
                    let t = _mm512_sub_ps(_mm512_loadu_ps(vp.add(112)), q7);
                    s3 = _mm512_fmadd_ps(t, t, s3);

                    s0 = _mm512_add_ps(s0, s1);
                    s2 = _mm512_add_ps(s2, s3);
                    let sq = _mm512_reduce_add_ps(_mm512_add_ps(s0, s2));

                    if heap.len() < k {
                        heap.push((OrdF32(sq), start_vec + i));
                        if heap.len() == k {
                            worst_sq = heap.peek().unwrap().0 .0;
                        }
                    } else if sq < worst_sq {
                        heap.pop();
                        heap.push((OrdF32(sq), start_vec + i));
                        worst_sq = heap.peek().unwrap().0 .0;
                    }
                }

                heap
            },
        )
        .reduce(
            || Heap::with_capacity(k + 1),
            |mut a, b| {
                for (OrdF32(sq), idx) in b {
                    if a.len() < k {
                        a.push((OrdF32(sq), idx));
                    } else if sq < a.peek().unwrap().0 .0 {
                        a.pop();
                        a.push((OrdF32(sq), idx));
                    }
                }
                a
            },
        );

    let mut results: Vec<SearchResult> = heap
        .into_iter()
        .map(|(OrdF32(sq), i)| SearchResult {
            id: ids[i],
            distance: (sq as f64).sqrt(),
        })
        .collect();
    results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
    results
}

fn search_scalar(vectors: &[f32], ids: &[u64], query: &[f32], k: usize) -> Vec<SearchResult> {
    let n = ids.len();
    let mut heap: Heap = BinaryHeap::with_capacity(k + 1);

    for i in 0..n {
        let offset = i * 128;
        let mut sq = 0.0f32;
        for j in 0..128 {
            let d = vectors[offset + j] - query[j];
            sq += d * d;
        }
        if heap.len() < k {
            heap.push((OrdF32(sq), i));
        } else if sq < heap.peek().unwrap().0 .0 {
            heap.pop();
            heap.push((OrdF32(sq), i));
        }
    }

    let mut results: Vec<SearchResult> = heap
        .into_iter()
        .map(|(OrdF32(sq), i)| SearchResult {
            id: ids[i],
            distance: (sq as f64).sqrt(),
        })
        .collect();
    results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
    results
}
