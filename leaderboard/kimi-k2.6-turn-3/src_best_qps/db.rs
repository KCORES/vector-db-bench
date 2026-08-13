use crate::api::*;
use crate::distance::l2_distance_f32;
use std::arch::x86_64::_mm_prefetch;
use std::arch::x86_64::_MM_HINT_T0;
use std::collections::BinaryHeap;
use std::sync::RwLock;

const DIM: usize = 128;
const NUM_LISTS: usize = 2048;
const NPROBE: usize = 44;
const REBUILD_THRESHOLD: usize = 1000;

#[derive(Clone, Copy)]
struct HeapItem(f32, u64);

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0 && self.1 == other.1
    }
}

impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .partial_cmp(&other.0)
            .unwrap()
            .then(self.1.cmp(&other.1))
    }
}

pub struct VectorDB {
    inner: RwLock<VectorDBInner>,
}

struct VectorDBInner {
    ids: Vec<u64>,
    vectors: Vec<[f32; DIM]>,
    centroids: Vec<[f32; DIM]>,
    list_ids: Vec<Vec<u64>>,
    list_vectors: Vec<Vec<[f32; DIM]>>,
    has_index: bool,
    indexed_count: usize,
}

impl VectorDBInner {
    fn build_ivf(&mut self) {
        let n = self.vectors.len();
        if n < NUM_LISTS {
            self.has_index = false;
            self.centroids.clear();
            self.list_ids.clear();
            self.list_vectors.clear();
            self.indexed_count = 0;
            return;
        }

        let step = n / NUM_LISTS;
        self.centroids.clear();
        for i in 0..NUM_LISTS {
            let idx = (i * step).min(n - 1);
            self.centroids.push(self.vectors[idx]);
        }

        self.list_ids.clear();
        self.list_ids.resize_with(NUM_LISTS, Vec::new);
        self.list_vectors.clear();
        self.list_vectors.resize_with(NUM_LISTS, Vec::new);

        for (idx, vec) in self.vectors.iter().enumerate() {
            let best = Self::find_nearest_centroid(vec, &self.centroids);
            self.list_ids[best].push(self.ids[idx]);
            self.list_vectors[best].push(*vec);
        }

        self.has_index = true;
        self.indexed_count = n;
    }

    #[inline]
    fn find_nearest_centroid(vec: &[f32; DIM], centroids: &[[f32; DIM]]) -> usize {
        let mut best = 0;
        let mut best_dist = l2_distance_f32(vec.as_slice(), centroids[0].as_slice());
        for (i, c) in centroids.iter().enumerate().skip(1) {
            let d = l2_distance_f32(vec.as_slice(), c.as_slice());
            if d < best_dist {
                best = i;
                best_dist = d;
            }
        }
        best
    }

    fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let top_k = top_k as usize;
        if self.vectors.is_empty() {
            return Vec::new();
        }

        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::new();

        if self.has_index && !self.centroids.is_empty() {
            let nprobe = NPROBE.min(NUM_LISTS);

            let mut centroid_dists: Vec<(f32, usize)> = self
                .centroids
                .iter()
                .enumerate()
                .map(|(i, c)| (l2_distance_f32(query, c.as_slice()), i))
                .collect();
            centroid_dists.select_nth_unstable_by(nprobe - 1, |a, b| a.0.partial_cmp(&b.0).unwrap());
            centroid_dists.truncate(nprobe);

            for (_, list_id) in centroid_dists {
                let list = &self.list_vectors[list_id];
                let ids = &self.list_ids[list_id];
                let len = list.len();
                
                for i in 0..len {
                    if i + 2 < len {
                        unsafe {
                            _mm_prefetch(
                                list[i + 2].as_ptr() as *const i8,
                                _MM_HINT_T0,
                            );
                        }
                    }
                    
                    let dist = l2_distance_f32(query, list[i].as_slice());
                    let id = ids[i];
                    if heap.len() < top_k {
                        heap.push(HeapItem(dist, id));
                    } else if let Some(&HeapItem(max_dist, _)) = heap.peek() {
                        if dist < max_dist {
                            heap.pop();
                            heap.push(HeapItem(dist, id));
                        }
                    }
                }
            }
        }

        for i in self.indexed_count..self.vectors.len() {
            let dist = l2_distance_f32(query, self.vectors[i].as_slice());
            let id = self.ids[i];
            if heap.len() < top_k {
                heap.push(HeapItem(dist, id));
            } else if let Some(&HeapItem(max_dist, _)) = heap.peek() {
                if dist < max_dist {
                    heap.pop();
                    heap.push(HeapItem(dist, id));
                }
            }
        }

        let mut results: Vec<SearchResult> = heap
            .into_sorted_vec()
            .into_iter()
            .map(|HeapItem(dist, id)| SearchResult { id, distance: dist as f64 })
            .collect();
        results.reverse();
        results
    }

    fn needs_rebuild(&self) -> bool {
        self.vectors.len() - self.indexed_count > REBUILD_THRESHOLD
            || (!self.has_index && self.vectors.len() >= NUM_LISTS)
    }
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: RwLock::new(VectorDBInner {
                ids: Vec::new(),
                vectors: Vec::new(),
                centroids: Vec::new(),
                list_ids: Vec::new(),
                list_vectors: Vec::new(),
                has_index: false,
                indexed_count: 0,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut arr = [0.0f32; DIM];
        arr.copy_from_slice(&vector[..DIM]);
        let mut inner = self.inner.write().unwrap();
        inner.ids.push(id);
        inner.vectors.push(arr);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        if count == 0 {
            return 0;
        }
        let mut inner = self.inner.write().unwrap();
        inner.ids.reserve(count);
        inner.vectors.reserve(count);
        for (id, vector) in vectors {
            let mut arr = [0.0f32; DIM];
            arr.copy_from_slice(&vector[..DIM]);
            inner.ids.push(id);
            inner.vectors.push(arr);
        }
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        {
            let inner = self.inner.read().unwrap();
            if !inner.needs_rebuild() {
                return inner.search(vector, top_k);
            }
        }
        let mut inner = self.inner.write().unwrap();
        if inner.needs_rebuild() {
            inner.build_ivf();
        }
        inner.search(vector, top_k)
    }
}
