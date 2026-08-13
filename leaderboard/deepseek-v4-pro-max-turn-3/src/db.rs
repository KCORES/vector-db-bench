use crate::api::SearchResult;
use std::collections::BinaryHeap;
use std::sync::RwLock;

pub struct VectorDB {
    inner: RwLock<VectorDBInner>,
}

struct VectorDBInner {
    ids: Vec<u64>,
    vectors: Vec<f32>, // row-major: vectors[i * 128 + dim]
}

/// Entry in the max-heap for top-k selection.
#[derive(PartialEq)]
struct HeapEntry {
    distance: f64,
    id: u64,
}

impl Eq for HeapEntry {}

impl std::cmp::Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.distance.total_cmp(&other.distance)
    }
}

impl std::cmp::PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: RwLock::new(VectorDBInner {
                ids: Vec::with_capacity(1_000_000),
                vectors: Vec::with_capacity(1_000_000 * 128),
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write().unwrap();
        inner.ids.push(id);
        inner.vectors.extend_from_slice(&vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut inner = self.inner.write().unwrap();
        let count = vectors.len();
        for (id, vec) in vectors {
            inner.ids.push(id);
            inner.vectors.extend_from_slice(&vec);
        }
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let inner = self.inner.read().unwrap();
        let top_k = top_k as usize;
        let n = inner.ids.len();

        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(top_k + 1);

        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::*;

            // Pre-load entire query vector into 8 zmm registers
            let qptr = query.as_ptr();
            let q0 = _mm512_loadu_ps(qptr);
            let q1 = _mm512_loadu_ps(qptr.add(16));
            let q2 = _mm512_loadu_ps(qptr.add(32));
            let q3 = _mm512_loadu_ps(qptr.add(48));
            let q4 = _mm512_loadu_ps(qptr.add(64));
            let q5 = _mm512_loadu_ps(qptr.add(80));
            let q6 = _mm512_loadu_ps(qptr.add(96));
            let q7 = _mm512_loadu_ps(qptr.add(112));

            let vptr = inner.vectors.as_ptr();

            for i in 0..n {
                let p = vptr.add(i * 128);

                // Prefetch future vectors (non-temporal, bypass cache)
                if i + 8 < n {
                    _mm_prefetch::<{ _MM_HINT_NTA }>((vptr.add((i + 8) * 128)) as *const i8);
                }

                // Load vector i
                let v0 = _mm512_loadu_ps(p);
                let v1 = _mm512_loadu_ps(p.add(16));
                let v2 = _mm512_loadu_ps(p.add(32));
                let v3 = _mm512_loadu_ps(p.add(48));
                let v4 = _mm512_loadu_ps(p.add(64));
                let v5 = _mm512_loadu_ps(p.add(80));
                let v6 = _mm512_loadu_ps(p.add(96));
                let v7 = _mm512_loadu_ps(p.add(112));

                // Compute differences
                let d0 = _mm512_sub_ps(v0, q0);
                let d1 = _mm512_sub_ps(v1, q1);
                let d2 = _mm512_sub_ps(v2, q2);
                let d3 = _mm512_sub_ps(v3, q3);
                let d4 = _mm512_sub_ps(v4, q4);
                let d5 = _mm512_sub_ps(v5, q5);
                let d6 = _mm512_sub_ps(v6, q6);
                let d7 = _mm512_sub_ps(v7, q7);

                // Accumulate: sum of squared differences
                let s01 = _mm512_fmadd_ps(d0, d0, _mm512_mul_ps(d1, d1));
                let s23 = _mm512_fmadd_ps(d2, d2, _mm512_mul_ps(d3, d3));
                let s45 = _mm512_fmadd_ps(d4, d4, _mm512_mul_ps(d5, d5));
                let s67 = _mm512_fmadd_ps(d6, d6, _mm512_mul_ps(d7, d7));
                let s0123 = _mm512_add_ps(s01, s23);
                let s4567 = _mm512_add_ps(s45, s67);
                let sum = _mm512_add_ps(s0123, s4567);

                let dist = _mm512_reduce_add_ps(sum) as f64;

                let entry = HeapEntry {
                    distance: dist,
                    id: inner.ids[i],
                };

                if heap.len() < top_k {
                    heap.push(entry);
                } else if dist < heap.peek().unwrap().distance {
                    heap.pop();
                    heap.push(entry);
                }
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        {
            for i in 0..n {
                let v_start = i * 128;
                let v_slice = &inner.vectors[v_start..v_start + 128];
                let mut sum: f32 = 0.0;
                for d in 0..128 {
                    let diff = query[d] - v_slice[d];
                    sum += diff * diff;
                }
                let dist = sum as f64;
                let entry = HeapEntry {
                    distance: dist,
                    id: inner.ids[i],
                };
                if heap.len() < top_k {
                    heap.push(entry);
                } else if dist < heap.peek().unwrap().distance {
                    heap.pop();
                    heap.push(entry);
                }
            }
        }

        // Convert heap to sorted vec (ascending distance)
        let mut results: Vec<SearchResult> = heap
            .into_iter()
            .map(|e| SearchResult {
                id: e.id,
                distance: e.distance,
            })
            .collect();
        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        results
    }
}
