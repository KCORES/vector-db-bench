use crate::api::SearchResult;
use crate::distance::l2_distance;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::RwLock;

/// Entry in the top-k max-heap (largest distance at top for eviction).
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

/// IVF (Inverted File) index for approximate nearest neighbor search.
struct IvfIndex {
    /// Flat array of centroids: n_centroids * 128 floats
    centroids: Vec<f32>,
    /// Inverted lists: for each centroid, the indices of vectors assigned to it
    inverted_lists: Vec<Vec<u32>>,
    /// Number of centroids
    n_centroids: usize,
}

pub struct VectorDB {
    /// Flat storage: all vectors concatenated, length = num_vectors * 128
    vectors: RwLock<Vec<f32>>,
    /// IDs corresponding to each vector
    ids: RwLock<Vec<u64>>,
    /// IVF index, built lazily
    index: RwLock<Option<IvfIndex>>,
    /// Number of vectors that have been indexed (to detect new inserts)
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
        // Index is stale now; will be rebuilt on next search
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
        // Index is stale now
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let ids = self.ids.read().unwrap();
        let vecs = self.vectors.read().unwrap();
        let n = ids.len();
        let k = top_k as usize;

        if n == 0 {
            return Vec::new();
        }

        // Check if we need to rebuild the index
        let need_rebuild = {
            let idx_count = *self.indexed_count.read().unwrap();
            n != idx_count
        };

        if need_rebuild && n >= 1024 {
            drop(ids);
            drop(vecs);
            self.build_index(n);
            // Re-acquire locks
            return self.search_with_index(query, top_k);
        }

        if need_rebuild || n < 1024 {
            // No index or index not effective; do brute force
            return self.search_brute_force(query, k, &ids, &vecs, n);
        }

        // Try to use index
        let idx = self.index.read().unwrap();
        if let Some(ref index) = *idx {
            self.search_ivf(query, k, &ids, &vecs, n, index)
        } else {
            self.search_brute_force(query, k, &ids, &vecs, n)
        }
    }

    fn search_brute_force(
        &self,
        query: &[f32],
        k: usize,
        ids: &[u64],
        vecs: &[f32],
        n: usize,
    ) -> Vec<SearchResult> {
        if k >= n {
            let mut all: Vec<SearchResult> = (0..n)
                .map(|i| {
                    let v = &vecs[i * 128..(i + 1) * 128];
                    SearchResult {
                        id: ids[i],
                        distance: l2_distance(query, v),
                    }
                })
                .collect();
            all.sort_by(|a, b| a.distance.total_cmp(&b.distance));
            return all;
        }

        let mut heap = BinaryHeap::with_capacity(k + 1);
        for i in 0..n {
            let v = &vecs[i * 128..(i + 1) * 128];
            let dist = l2_distance(query, v);
            heap.push(HeapEntry(dist, ids[i]));
            if heap.len() > k {
                heap.pop();
            }
        }

        let mut results: Vec<SearchResult> = heap
            .into_vec()
            .into_iter()
            .map(|HeapEntry(d, id)| SearchResult { id, distance: d })
            .collect();
        results.sort_by(|a, b| a.distance.total_cmp(&b.distance));
        results
    }

    fn search_with_index(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let ids = self.ids.read().unwrap();
        let vecs = self.vectors.read().unwrap();
        let n = ids.len();
        let k = top_k as usize;

        let idx = self.index.read().unwrap();
        if let Some(ref index) = *idx {
            self.search_ivf(query, k, &ids, &vecs, n, index)
        } else {
            self.search_brute_force(query, k, &ids, &vecs, n)
        }
    }

    fn search_ivf(
        &self,
        query: &[f32],
        k: usize,
        ids: &[u64],
        vecs: &[f32],
        _n: usize,
        index: &IvfIndex,
    ) -> Vec<SearchResult> {
        // Step 1: Find nearest centroids to the query
        let nprobe = (index.n_centroids as f64).sqrt() as usize + 16;
        let nprobe = nprobe.min(index.n_centroids).max(1);

        let mut centroid_heap = BinaryHeap::with_capacity(nprobe + 1);
        for c in 0..index.n_centroids {
            let cv = &index.centroids[c * 128..(c + 1) * 128];
            let dist = l2_distance(query, cv);
            centroid_heap.push(HeapEntry(dist, c as u64));
            if centroid_heap.len() > nprobe {
                centroid_heap.pop();
            }
        }

        let probe_centroids: Vec<usize> = centroid_heap
            .into_vec()
            .into_iter()
            .map(|HeapEntry(_, c)| c as usize)
            .collect();

        // Step 2: Search through the inverted lists of probed centroids
        let mut heap = BinaryHeap::with_capacity(k + 1);

        for &c in &probe_centroids {
            for &vi in &index.inverted_lists[c] {
                let i = vi as usize;
                let v = &vecs[i * 128..(i + 1) * 128];
                let dist = l2_distance(query, v);
                heap.push(HeapEntry(dist, ids[i]));
                if heap.len() > k {
                    heap.pop();
                }
            }
        }

        if heap.is_empty() {
            // Fallback: shouldn't happen, but just in case
            return Vec::new();
        }

        let mut results: Vec<SearchResult> = heap
            .into_vec()
            .into_iter()
            .map(|HeapEntry(d, id)| SearchResult { id, distance: d })
            .collect();
        results.sort_by(|a, b| a.distance.total_cmp(&b.distance));
        results
    }

    fn build_index(&self, n: usize) {
        // Determine number of centroids
        let n_centroids = ((n as f64).sqrt() as usize).max(16).min(4096).next_power_of_two();
        let n_centroids = n_centroids.min(n);

        let vecs = self.vectors.read().unwrap();
        let ids = self.ids.read().unwrap();

        // K-means clustering
        let centroids = Self::kmeans(&vecs, n, n_centroids, 128);

        // Assign vectors to centroids
        let mut inverted_lists: Vec<Vec<u32>> = vec![Vec::new(); n_centroids];
        for i in 0..n {
            let v = &vecs[i * 128..(i + 1) * 128];
            let mut best_c = 0;
            let mut best_dist = f64::MAX;
            for c in 0..n_centroids {
                let cv = &centroids[c * 128..(c + 1) * 128];
                let dist = l2_distance(v, cv);
                if dist < best_dist {
                    best_dist = dist;
                    best_c = c;
                }
            }
            inverted_lists[best_c].push(i as u32);
        }

        drop(vecs);
        drop(ids);

        let mut index = self.index.write().unwrap();
        let mut idx_count = self.indexed_count.write().unwrap();
        *index = Some(IvfIndex {
            centroids,
            inverted_lists,
            n_centroids,
        });
        *idx_count = n;
    }

    /// Simple K-means clustering with random initialization.
    fn kmeans(data: &[f32], n: usize, k: usize, dim: usize) -> Vec<f32> {
        let mut centroids = vec![0.0f32; k * dim];

        // Random initialization: pick k random vectors from the data
        let mut rng_state: u64 = 42;
        for c in 0..k {
            let idx = (rng_state as usize) % n;
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let src = &data[idx * dim..(idx + 1) * dim];
            centroids[c * dim..(c + 1) * dim].copy_from_slice(src);
        }

        let max_iters = 15;
        let mut assignments = vec![0u32; n];
        let mut counts = vec![0u32; k];

        for _iter in 0..max_iters {
            // Assignment step
            let mut changed = false;
            for i in 0..n {
                let v = &data[i * dim..(i + 1) * dim];
                let mut best_c = assignments[i] as usize;
                let mut best_dist = {
                    let cv = &centroids[best_c * dim..(best_c + 1) * dim];
                    l2_distance(v, cv)
                };

                for c in 0..k {
                    let cv = &centroids[c * dim..(c + 1) * dim];
                    let dist = l2_distance(v, cv);
                    if dist < best_dist {
                        best_dist = dist;
                        best_c = c;
                    }
                }

                if best_c != assignments[i] as usize {
                    assignments[i] = best_c as u32;
                    changed = true;
                }
            }

            if !changed && _iter > 2 {
                break;
            }

            // Update step
            // Reset centroids
            for val in &mut centroids {
                *val = 0.0;
            }
            counts.fill(0);

            for i in 0..n {
                let c = assignments[i] as usize;
                counts[c] += 1;
                let src = &data[i * dim..(i + 1) * dim];
                let dst = &mut centroids[c * dim..(c + 1) * dim];
                for d in 0..dim {
                    dst[d] += src[d];
                }
            }

            for c in 0..k {
                if counts[c] > 0 {
                    let inv = 1.0 / counts[c] as f32;
                    let dst = &mut centroids[c * dim..(c + 1) * dim];
                    for d in 0..dim {
                        dst[d] *= inv;
                    }
                }
            }
        }

        centroids
    }
}
