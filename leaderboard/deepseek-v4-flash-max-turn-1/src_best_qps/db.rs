use std::sync::RwLock;

use crate::api::SearchResult;
use crate::distance::l2_distance;

/// Each vector is 128-dimensional float32.
const DIM: usize = 128;

/// Internal store: flat array of vectors + parallel array of IDs
struct Store {
    data: Vec<f32>,
    ids: Vec<u64>,
}

impl Store {
    fn len(&self) -> usize {
        self.ids.len()
    }
}

pub struct VectorDB {
    store: RwLock<Store>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            store: RwLock::new(Store {
                data: Vec::new(),
                ids: Vec::new(),
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut store = self.store.write().unwrap();
        store.data.extend_from_slice(&vector);
        store.ids.push(id);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut store = self.store.write().unwrap();
        store.data.reserve(count * DIM);
        store.ids.reserve(count);
        for (id, vector) in vectors {
            store.data.extend_from_slice(&vector);
            store.ids.push(id);
        }
        count
    }

    /// Search for top-k nearest neighbors using brute force with AVX-512.
    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        unsafe { self.search_avx512(query, top_k) }
    }

    /// AVX-512 accelerated search using a small sorted array for top-k tracking.
    #[target_feature(enable = "avx512f")]
    unsafe fn search_avx512(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let store = self.store.read().unwrap();
        let n = store.len();
        let k = (top_k as usize).min(n);

        if n == 0 || k == 0 {
            return Vec::new();
        }

        let data_ptr = store.data.as_ptr();
        let ids_ptr = store.ids.as_ptr();

        // For small k (typically 10), use a fixed-size sorted array.
        // We maintain the array sorted by distance (smallest first).
        // We use separate arrays for distances and ids to avoid struct overhead.
        let mut top_dists: [f64; 32] = [f64::MAX; 32];
        let mut top_ids: [u64; 32] = [0; 32];
        let mut heap_size: usize = 0;

        for i in 0..n {
            let vec = data_ptr.add(i * DIM);
            let dist = l2_distance(query, &*vec.cast::<[f32; 128]>());

            if heap_size < k {
                // Insert at the end, then bubble up (insertion sort)
                top_dists[heap_size] = dist;
                top_ids[heap_size] = *ids_ptr.add(i);
                heap_size += 1;

                // Bubble the new element to its correct position
                if heap_size > 1 {
                    let mut j = heap_size - 1;
                    while j > 0 {
                        if top_dists[j] < top_dists[j - 1] {
                            top_dists.swap(j, j - 1);
                            top_ids.swap(j, j - 1);
                        } else {
                            break;
                        }
                        j -= 1;
                    }
                }
            } else if dist < top_dists[k - 1] {
                // Insert and maintain sorted order
                // Binary search for the insertion point
                let mut lo = 0usize;
                let mut hi = k - 1;
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if top_dists[mid] < dist {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                let pos = lo;

                // Shift elements right to make room
                if pos < k - 1 {
                    // Shift [pos..k-1] to [pos+1..k]
                    let count = k - 1 - pos;
                    // Use ptr::copy for efficient shifting
                    std::ptr::copy(
                        top_dists.as_ptr().add(pos),
                        top_dists.as_mut_ptr().add(pos + 1),
                        count,
                    );
                    std::ptr::copy(
                        top_ids.as_ptr().add(pos),
                        top_ids.as_mut_ptr().add(pos + 1),
                        count,
                    );
                }

                top_dists[pos] = dist;
                top_ids[pos] = *ids_ptr.add(i);
            }
        }

        // Build results
        let actual_k = heap_size.min(k);
        let mut results = Vec::with_capacity(actual_k);
        for i in 0..actual_k {
            results.push(SearchResult {
                id: top_ids[i],
                distance: top_dists[i],
            });
        }
        results
    }
}
