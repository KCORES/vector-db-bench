use crate::api::SearchResult;
use crate::distance::l2_distance;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::RwLock;

#[derive(PartialEq, Clone, Copy)]
struct HeapEntry(f64, u64);

impl Eq for HeapEntry {}
impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

struct IvfIndex {
    centroids: Vec<f32>,       // n_centroids * 128
    inverted_lists: Vec<Vec<u32>>,
    n_centroids: usize,
}

pub struct VectorDB {
    vectors: RwLock<Vec<f32>>,  // N * 128 flat
    ids: RwLock<Vec<u64>>,
    index: RwLock<Option<IvfIndex>>,
    indexed_count: RwLock<usize>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            vectors: RwLock::new(Vec::with_capacity(1_000_000 * 128)),
            ids: RwLock::new(Vec::with_capacity(1_000_000)),
            index: RwLock::new(None),
            indexed_count: RwLock::new(0),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut ids = self.ids.write().unwrap();
        let mut vecs = self.vectors.write().unwrap();
        ids.push(id);
        vecs.extend_from_slice(&vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut ids = self.ids.write().unwrap();
        let mut vecs = self.vectors.write().unwrap();
        ids.reserve(count);
        vecs.reserve(count * 128);
        for (id, vec) in vectors {
            ids.push(id);
            vecs.extend_from_slice(&vec);
        }
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let k = top_k as usize;

        // Check if index needs building (don't hold any locks during build)
        let n = self.ids.read().unwrap().len();
        if n == 0 {
            return Vec::new();
        }

        let need_build = {
            let ic = *self.indexed_count.read().unwrap();
            n != ic && n >= 1024
        };

        if need_build {
            // Release all locks, build, then retry
            drop(n);
            self.build_index();
            return self.search(query, top_k);
        }

        // Try IVF
        let idx = self.index.read().unwrap();
        if let Some(ref index) = *idx {
            if index.n_centroids > 0 {
                let result = self.search_ivf(query, k, index);
                return result;
            }
        }
        drop(idx);

        // Brute force
        let ids = self.ids.read().unwrap();
        let vecs = self.vectors.read().unwrap();
        self.search_brute_force(query, k, &ids, &vecs, n)
    }

    fn search_brute_force(&self, query: &[f32], k: usize, ids: &[u64], vecs: &[f32], n: usize) -> Vec<SearchResult> {
        if k >= n {
            let mut all: Vec<SearchResult> = (0..n)
                .map(|i| SearchResult { id: ids[i], distance: l2_distance(query, &vecs[i*128..(i+1)*128]) })
                .collect();
            all.sort_by(|a, b| a.distance.total_cmp(&b.distance));
            return all;
        }
        let mut heap = BinaryHeap::with_capacity(k + 1);
        for i in 0..n {
            let dist = l2_distance(query, &vecs[i*128..(i+1)*128]);
            heap.push(HeapEntry(dist, ids[i]));
            if heap.len() > k {
                heap.pop();
            }
        }
        let mut results: Vec<SearchResult> = heap.into_vec().into_iter()
            .map(|HeapEntry(d, id)| SearchResult { id, distance: d }).collect();
        results.sort_by(|a, b| a.distance.total_cmp(&b.distance));
        results
    }

    fn search_ivf(&self, query: &[f32], k: usize, index: &IvfIndex) -> Vec<SearchResult> {
        let nc = index.n_centroids;
        let nprobe = ((nc as f64).sqrt() as usize).max(4).min(nc).min(32);

        // Find nearest centroids
        let mut cdists: Vec<(f64, usize)> = (0..nc)
            .map(|c| (l2_distance(query, &index.centroids[c*128..(c+1)*128]), c))
            .collect();
        if nprobe < nc {
            cdists.select_nth_unstable_by(nprobe - 1, |a, b| a.0.total_cmp(&b.0));
            cdists.truncate(nprobe);
        }
        cdists.sort_by(|a, b| a.0.total_cmp(&b.0));

        let ids = self.ids.read().unwrap();
        let vecs = self.vectors.read().unwrap();

        let mut heap = BinaryHeap::with_capacity(k + 1);
        for &(_d, c) in &cdists {
            for &vi in &index.inverted_lists[c] {
                let i = vi as usize;
                let dist = l2_distance(query, &vecs[i*128..(i+1)*128]);
                heap.push(HeapEntry(dist, ids[i]));
                if heap.len() > k {
                    heap.pop();
                }
            }
        }
        if heap.is_empty() {
            return Vec::new();
        }
        let mut results: Vec<SearchResult> = heap.into_vec().into_iter()
            .map(|HeapEntry(d, id)| SearchResult { id, distance: d }).collect();
        results.sort_by(|a, b| a.distance.total_cmp(&b.distance));
        results
    }

    fn build_index(&self) {
        let ids_guard = self.ids.read().unwrap();
        let n = ids_guard.len();
        drop(ids_guard);

        let n_centroids = if n <= 10000 {
            ((n as f64).sqrt() as usize).max(16).next_power_of_two()
        } else if n <= 100000 {
            128
        } else if n <= 500000 {
            256
        } else {
            512
        };
        let n_centroids = n_centroids.min(n);

        let vecs = self.vectors.read().unwrap();

        // Pick random centroids (evenly spaced)
        let mut centroids = vec![0.0f32; n_centroids * 128];
        let step = n / n_centroids;
        for c in 0..n_centroids {
            centroids[c*128..(c+1)*128].copy_from_slice(&vecs[c*step*128..(c*step+1)*128]);
        }

        // Assign all vectors to nearest centroid
        let mut inverted_lists: Vec<Vec<u32>> = vec![Vec::new(); n_centroids];
        for i in 0..n {
            let v = &vecs[i*128..(i+1)*128];
            let mut best_c = 0;
            let mut best_d = f64::MAX;
            for c in 0..n_centroids {
                let d = l2_distance(v, &centroids[c*128..(c+1)*128]);
                if d < best_d {
                    best_d = d;
                    best_c = c;
                }
            }
            inverted_lists[best_c].push(i as u32);
        }
        drop(vecs);

        let mut ix = self.index.write().unwrap();
        *ix = Some(IvfIndex { centroids, inverted_lists, n_centroids });
        drop(ix);
        *self.indexed_count.write().unwrap() = n;
    }
}
