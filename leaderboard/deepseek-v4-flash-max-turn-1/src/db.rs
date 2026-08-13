use std::sync::RwLock;

use crate::api::SearchResult;
use crate::distance::l2_distance;

/// Each vector is 128-dimensional float32.
const DIM: usize = 128;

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

/// A small sorted array for tracking top-k results.
/// Faster than BinaryHeap for small k (<= 32).
struct TopK {
    dists: [f64; 32],
    ids: [u64; 32],
    size: usize,
    capacity: usize,
}

impl TopK {
    #[inline(always)]
    fn new(capacity: usize) -> Self {
        TopK {
            dists: [f64::MAX; 32],
            ids: [0; 32],
            size: 0,
            capacity,
        }
    }

    #[inline(always)]
    fn threshold(&self) -> f64 {
        self.dists[self.size - 1]
    }

    #[inline(always)]
    fn is_full(&self) -> bool {
        self.size >= self.capacity
    }

    #[inline(always)]
    fn insert(&mut self, dist: f64, id: u64) {
        if self.size < self.capacity {
            // Not yet full - insert and bubble
            self.dists[self.size] = dist;
            self.ids[self.size] = id;
            self.size += 1;

            // Bubble up: insertion sort
            let mut j = self.size - 1;
            while j > 0 && self.dists[j] < self.dists[j - 1] {
                self.dists.swap(j, j - 1);
                self.ids.swap(j, j - 1);
                j -= 1;
            }
        } else if dist < self.dists[self.capacity - 1] {
            // Full and new distance is better than worst
            // Binary search for insertion point
            let mut lo = 0usize;
            let mut hi = self.capacity - 1;
            while lo < hi {
                let mid = (lo + hi) / 2;
                if self.dists[mid] < dist {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            let pos = lo;

            // Shift right
            if pos < self.capacity - 1 {
                let count = self.capacity - 1 - pos;
                unsafe {
                    std::ptr::copy(
                        self.dists.as_ptr().add(pos),
                        self.dists.as_mut_ptr().add(pos + 1),
                        count,
                    );
                    std::ptr::copy(
                        self.ids.as_ptr().add(pos),
                        self.ids.as_mut_ptr().add(pos + 1),
                        count,
                    );
                }
            }

            self.dists[pos] = dist;
            self.ids[pos] = id;
        }
    }

    fn into_results(self) -> Vec<SearchResult> {
        let actual = self.size.min(self.capacity);
        let mut results = Vec::with_capacity(actual);
        for i in 0..actual {
            results.push(SearchResult {
                id: self.ids[i],
                distance: self.dists[i],
            });
        }
        results
    }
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

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        unsafe { self.search_avx512(query, top_k) }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn search_avx512(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let store = self.store.read().unwrap();
        let n = store.len();
        let k = (top_k as usize).min(n);

        if n == 0 || k == 0 {
            return Vec::new();
        }

        let data = &store.data;
        let ids = &store.ids;
        let mut topk = TopK::new(k);

        // Main loop - process all vectors
        for i in 0..n {
            let vec_start = i * DIM;
            let dist = l2_distance(query, &data[vec_start..vec_start + DIM]);

            if !topk.is_full() || dist < topk.threshold() {
                topk.insert(dist, ids[i]);
            }
        }

        topk.into_results()
    }
}
