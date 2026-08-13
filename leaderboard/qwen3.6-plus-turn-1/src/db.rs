use crate::api::*;
use rayon::prelude::*;
use std::arch::x86_64::*;
use std::sync::RwLock;

pub struct VectorDB {
    data: RwLock<DbData>,
}

struct DbData {
    vectors: Vec<f32>,
    ids: Vec<u64>,
}

const DIM: usize = 128;

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            data: RwLock::new(DbData {
                vectors: Vec::new(),
                ids: Vec::new(),
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        debug_assert_eq!(vector.len(), DIM);
        self.bulk_insert(vec![(id, vector)]);
    }

    pub fn bulk_insert(&self, vectors_vec: Vec<(u64, Vec<f32>)>) -> usize {
        let mut data = self.data.write().unwrap();
        let count = vectors_vec.len();

        data.ids.reserve(count);
        data.vectors.reserve(count * DIM);

        for (id, vec) in vectors_vec {
            debug_assert_eq!(vec.len(), DIM);
            data.ids.push(id);
            data.vectors.extend_from_slice(&vec);
        }

        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        debug_assert_eq!(query.len(), DIM);
        let top_k = top_k as usize;

        let data = self.data.read().unwrap();
        let num_vectors = data.ids.len();
        if num_vectors == 0 {
            return Vec::new();
        }

        let v_ptr = data.vectors.as_ptr() as usize;
        let i_ptr = data.ids.as_ptr() as usize;
        let q_ptr = query.as_ptr() as usize;

        let num_threads = rayon::current_num_threads();
        let chunk_size = num_vectors.div_ceil(num_threads);

        let local_results: Vec<Vec<(u64, f64)>> = (0..num_threads)
            .into_par_iter()
            .map(move |tid| {
                let v_ptr = v_ptr as *const f32;
                let i_ptr = i_ptr as *const u64;
                let q_ptr = q_ptr as *const f32;

                let start = tid * chunk_size;
                let end = (start + chunk_size).min(num_vectors);
                let mut top_ids: [u64; 10] = [0; 10];
                let mut top_dists: [f64; 10] = [f64::MAX; 10];
                let mut count = 0;

                for idx in start..end {
                    let offset = idx * DIM;
                    let s_ptr = unsafe { v_ptr.add(offset) };
                    let dist = unsafe { compute_l2_avx512(q_ptr, s_ptr) };
                    let id = unsafe { *i_ptr.add(idx) };

                    if count < top_k {
                        let mut pos = count;
                        for j in 0..count {
                            if dist < top_dists[j] {
                                pos = j;
                                break;
                            }
                        }
                        for j in (pos + 1..=count).rev() {
                            top_ids[j] = top_ids[j - 1];
                            top_dists[j] = top_dists[j - 1];
                        }
                        top_ids[pos] = id;
                        top_dists[pos] = dist;
                        count += 1;
                    } else if dist < top_dists[top_k - 1] {
                        let mut pos = top_k - 1;
                        for j in 0..top_k - 1 {
                            if dist < top_dists[j] {
                                pos = j;
                                break;
                            }
                        }
                        for j in (pos + 1..top_k).rev() {
                            top_ids[j] = top_ids[j - 1];
                            top_dists[j] = top_dists[j - 1];
                        }
                        top_ids[pos] = id;
                        top_dists[pos] = dist;
                    }
                }

                let mut result = Vec::with_capacity(count);
                for i in 0..count {
                    result.push((top_ids[i], top_dists[i]));
                }
                result
            })
            .collect();

        let mut final_ids: [u64; 10] = [0; 10];
        let mut final_dists: [f64; 10] = [f64::MAX; 10];
        let mut count = 0;

        for local in local_results {
            for (id, dist) in local {
                if count < top_k {
                    let mut pos = count;
                    for j in 0..count {
                        if dist < final_dists[j] {
                            pos = j;
                            break;
                        }
                    }
                    for j in (pos + 1..=count).rev() {
                        final_ids[j] = final_ids[j - 1];
                        final_dists[j] = final_dists[j - 1];
                    }
                    final_ids[pos] = id;
                    final_dists[pos] = dist;
                    count += 1;
                } else if dist < final_dists[top_k - 1] {
                    let mut pos = top_k - 1;
                    for j in 0..top_k - 1 {
                        if dist < final_dists[j] {
                            pos = j;
                            break;
                        }
                    }
                    for j in (pos + 1..top_k).rev() {
                        final_ids[j] = final_ids[j - 1];
                        final_dists[j] = final_dists[j - 1];
                    }
                    final_ids[pos] = id;
                    final_dists[pos] = dist;
                }
            }
        }

        let mut results = Vec::with_capacity(count);
        for i in 0..count {
            results.push(SearchResult {
                id: final_ids[i],
                distance: final_dists[i],
            });
        }
        results
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn compute_l2_avx512(a_ptr: *const f32, b_ptr: *const f32) -> f64 {
    let v0a = _mm512_loadu_ps(a_ptr);
    let v0b = _mm512_loadu_ps(b_ptr);
    let d0 = _mm512_sub_ps(v0a, v0b);
    let mut acc = _mm512_mul_ps(d0, d0);

    let v1a = _mm512_loadu_ps(a_ptr.add(16));
    let v1b = _mm512_loadu_ps(b_ptr.add(16));
    let d1 = _mm512_sub_ps(v1a, v1b);
    acc = _mm512_fmadd_ps(d1, d1, acc);

    let v2a = _mm512_loadu_ps(a_ptr.add(32));
    let v2b = _mm512_loadu_ps(b_ptr.add(32));
    let d2 = _mm512_sub_ps(v2a, v2b);
    acc = _mm512_fmadd_ps(d2, d2, acc);

    let v3a = _mm512_loadu_ps(a_ptr.add(48));
    let v3b = _mm512_loadu_ps(b_ptr.add(48));
    let d3 = _mm512_sub_ps(v3a, v3b);
    acc = _mm512_fmadd_ps(d3, d3, acc);

    let v4a = _mm512_loadu_ps(a_ptr.add(64));
    let v4b = _mm512_loadu_ps(b_ptr.add(64));
    let d4 = _mm512_sub_ps(v4a, v4b);
    acc = _mm512_fmadd_ps(d4, d4, acc);

    let v5a = _mm512_loadu_ps(a_ptr.add(80));
    let v5b = _mm512_loadu_ps(b_ptr.add(80));
    let d5 = _mm512_sub_ps(v5a, v5b);
    acc = _mm512_fmadd_ps(d5, d5, acc);

    let v6a = _mm512_loadu_ps(a_ptr.add(96));
    let v6b = _mm512_loadu_ps(b_ptr.add(96));
    let d6 = _mm512_sub_ps(v6a, v6b);
    acc = _mm512_fmadd_ps(d6, d6, acc);

    let v7a = _mm512_loadu_ps(a_ptr.add(112));
    let v7b = _mm512_loadu_ps(b_ptr.add(112));
    let d7 = _mm512_sub_ps(v7a, v7b);
    acc = _mm512_fmadd_ps(d7, d7, acc);

    _mm512_reduce_add_ps(acc) as f64
}
