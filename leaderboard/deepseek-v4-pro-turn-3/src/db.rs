use crate::api::*;
use std::sync::RwLock;

const DIM: usize = 128;

pub struct VectorDB {
    data: RwLock<Vec<f32>>,
    ids: RwLock<Vec<u64>>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            data: RwLock::new(Vec::with_capacity(1_000_000 * DIM)),
            ids: RwLock::new(Vec::with_capacity(1_000_000)),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        assert_eq!(vector.len(), DIM);
        let mut data = self.data.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        data.extend_from_slice(&vector);
        ids.push(id);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut data = self.data.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        for (id, vec) in vectors {
            assert_eq!(vec.len(), DIM);
            data.extend_from_slice(&vec);
            ids.push(id);
        }
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let data = self.data.read().unwrap();
        let ids = self.ids.read().unwrap();

        let n = ids.len();
        if n == 0 {
            return Vec::new();
        }

        let k = (top_k as usize).min(n);

        // Use a fixed-size array to track top-k results
        // Store (distance_f32, id) pairs, maintain as max-heap manually
        let mut top_dists = vec![f32::MAX; k];
        let mut top_ids = vec![0u64; k];
        let mut top_count = 0;

        for i in 0..n {
            let start = i * DIM;
            let vec_slice = &data[start..start + DIM];
            let dist = l2_distance_f32(query, vec_slice);

            if top_count < k {
                // Insert into heap (bubble up)
                top_dists[top_count] = dist;
                top_ids[top_count] = ids[i];
                let mut pos = top_count;
                while pos > 0 {
                    let parent = (pos - 1) / 2;
                    if top_dists[pos] > top_dists[parent] {
                        top_dists.swap(pos, parent);
                        top_ids.swap(pos, parent);
                        pos = parent;
                    } else {
                        break;
                    }
                }
                top_count += 1;
            } else if dist < top_dists[0] {
                // Replace root and bubble down
                top_dists[0] = dist;
                top_ids[0] = ids[i];
                let mut pos = 0;
                loop {
                    let left = 2 * pos + 1;
                    let right = 2 * pos + 2;
                    let mut largest = pos;
                    if left < k && top_dists[left] > top_dists[largest] {
                        largest = left;
                    }
                    if right < k && top_dists[right] > top_dists[largest] {
                        largest = right;
                    }
                    if largest != pos {
                        top_dists.swap(pos, largest);
                        top_ids.swap(pos, largest);
                        pos = largest;
                    } else {
                        break;
                    }
                }
            }
        }

        // Sort results by distance ascending
        let mut results: Vec<(f32, u64)> = top_dists
            .into_iter()
            .zip(top_ids.into_iter())
            .collect();
        results.sort_by(|a, b| a.0.total_cmp(&b.0));

        results
            .into_iter()
            .map(|(d, id)| SearchResult {
                distance: d as f64,
                id,
            })
            .collect()
    }
}

/// Compute L2 distance using AVX-512, returning f32
#[inline]
fn l2_distance_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);

    #[cfg(target_arch = "x86_64")]
    unsafe {
        return l2_distance_avx512_f32(a, b);
    }

    // Fallback
    let mut sum = 0.0f32;
    for i in 0..128 {
        let diff = a[i] - b[i];
        sum += diff * diff;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_avx512_f32(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut sum = _mm512_setzero_ps();
    for i in (0..128).step_by(16) {
        let va = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i));
        let diff = _mm512_sub_ps(va, vb);
        sum = _mm512_fmadd_ps(diff, diff, sum);
    }
    _mm512_reduce_add_ps(sum)
}
