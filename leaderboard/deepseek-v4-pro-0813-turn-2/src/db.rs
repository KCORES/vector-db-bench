use crate::api::*;
use crate::distance;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::{Arc, Mutex, RwLock};

#[path = "index.rs"]
mod index;
use index::IVFIndex;

const DIM: usize = 128;
const BRUTE_FORCE_LIMIT: usize = 2000;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Candidate {
    pub(crate) dist: f32,
    pub(crate) id: u64,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.id == other.id
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.id.cmp(&other.id))
    }
}

#[inline]
pub(crate) fn push_candidate(heap: &mut BinaryHeap<Candidate>, cand: Candidate, k: usize) {
    if heap.len() < k {
        heap.push(cand);
    } else if cand < *heap.peek().unwrap() {
        heap.pop();
        heap.push(cand);
    }
}

pub(crate) fn finalize(heap: BinaryHeap<Candidate>) -> Vec<SearchResult> {
    heap.into_sorted_vec()
        .into_iter()
        .map(|c| SearchResult {
            id: c.id,
            distance: (c.dist as f64).sqrt(),
        })
        .collect()
}

#[cfg(target_arch = "x86_64")]
unsafe fn search_avx512(
    query: *const f32,
    data: *const f32,
    ids: *const u64,
    n: usize,
    k: usize,
) -> Vec<SearchResult> {
    let mut heap = BinaryHeap::with_capacity(k + 1);
    for i in 0..n {
        let d = distance::squared_l2_avx512(data.add(i * DIM), query);
        push_candidate(
            &mut heap,
            Candidate {
                dist: d,
                id: *ids.add(i),
            },
            k,
        );
    }
    finalize(heap)
}

#[cfg(target_arch = "x86_64")]
unsafe fn search_avx2(
    query: *const f32,
    data: *const f32,
    ids: *const u64,
    n: usize,
    k: usize,
) -> Vec<SearchResult> {
    let mut heap = BinaryHeap::with_capacity(k + 1);
    for i in 0..n {
        let d = distance::squared_l2_avx2(data.add(i * DIM), query);
        push_candidate(
            &mut heap,
            Candidate {
                dist: d,
                id: *ids.add(i),
            },
            k,
        );
    }
    finalize(heap)
}

unsafe fn search_scalar(
    query: *const f32,
    data: *const f32,
    ids: *const u64,
    n: usize,
    k: usize,
) -> Vec<SearchResult> {
    let mut heap = BinaryHeap::with_capacity(k + 1);
    for i in 0..n {
        let d = distance::squared_l2_scalar(data.add(i * DIM), query);
        push_candidate(
            &mut heap,
            Candidate {
                dist: d,
                id: *ids.add(i),
            },
            k,
        );
    }
    finalize(heap)
}

struct Storage {
    ids: Vec<u64>,
    data: Vec<f32>,
}

impl Storage {
    fn new() -> Self {
        Storage {
            ids: Vec::new(),
            data: Vec::new(),
        }
    }
}

pub struct VectorDB {
    inner: RwLock<Storage>,
    index: Mutex<Option<Arc<IVFIndex>>>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: RwLock::new(Storage::new()),
            index: Mutex::new(None),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        assert_eq!(vector.len(), DIM, "vector must be 128-dimensional");
        let mut storage = self.inner.write().unwrap();
        storage.ids.push(id);
        storage.data.extend_from_slice(&vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut storage = self.inner.write().unwrap();
        let mut count = 0usize;
        for (id, vector) in vectors {
            if vector.len() != DIM {
                continue;
            }
            storage.ids.push(id);
            storage.data.extend_from_slice(&vector);
            count += 1;
        }
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        assert_eq!(vector.len(), DIM, "query vector must be 128-dimensional");
        let storage = self.inner.read().unwrap();
        let n = storage.ids.len();
        if n == 0 {
            return Vec::new();
        }
        let k = (top_k as usize).min(n);
        if k == 0 {
            return Vec::new();
        }

        if n < BRUTE_FORCE_LIMIT {
            return self.brute_force_search(&storage, vector, k);
        }

        let mut index_guard = self.index.lock().unwrap();
        if index_guard.is_none() {
            let built = Arc::new(IVFIndex::build(&storage.data, &storage.ids, n));
            *index_guard = Some(built);
        }
        let idx = index_guard.as_ref().unwrap().clone();
        drop(index_guard);

        idx.search(vector, k)
    }

    fn brute_force_search(
        &self,
        storage: &Storage,
        vector: &[f32],
        k: usize,
    ) -> Vec<SearchResult> {
        let n = storage.ids.len();
        let query = vector.as_ptr();
        let data = storage.data.as_ptr();
        let ids = storage.ids.as_ptr();

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return unsafe { search_avx512(query, data, ids, n, k) };
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return unsafe { search_avx2(query, data, ids, n, k) };
            }
        }

        unsafe { search_scalar(query, data, ids, n, k) }
    }
}
