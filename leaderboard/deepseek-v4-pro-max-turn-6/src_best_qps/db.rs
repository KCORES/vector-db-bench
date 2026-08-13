use crate::api::*;
use crate::distance::l2_distance;
use rayon::prelude::*;
use rand::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::RwLock;

// ---- IVF parameters ----
const NLIST: usize = 2048;
const NPROBE: usize = 32;
const KMEANS_ITERS: usize = 25;

// ---- HeapEntry ----

#[derive(PartialEq, Clone, Copy)]
struct HeapEntry {
    distance: f64,
    id: u64,
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .partial_cmp(&other.distance)
            .unwrap_or(Ordering::Equal)
    }
}

// ---- IVF Index with contiguous cluster storage ----

struct IvfIndex {
    /// Centroids: nlist * 128 floats
    centroids: Vec<f32>,
    /// For each cluster: (start_index, count) into the vectors/ids arrays
    cluster_ranges: Vec<(u32, u32)>,
    nlist: usize,
    nprobe: usize,
}

// ---- VectorDB ----

pub struct VectorDB {
    /// Flat vectors storage, reordered by cluster for cache-friendly scans
    vectors: RwLock<Vec<f32>>,
    /// IDs corresponding to vectors
    ids: RwLock<Vec<u64>>,
    /// IVF index
    index: RwLock<Option<IvfIndex>>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            vectors: RwLock::new(Vec::with_capacity(1_000_000 * 128)),
            ids: RwLock::new(Vec::with_capacity(1_000_000)),
            index: RwLock::new(None),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut vectors = self.vectors.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        vectors.extend_from_slice(&vector);
        ids.push(id);
        drop(vectors);
        drop(ids);
        *self.index.write().unwrap() = None;
    }

    pub fn bulk_insert(&self, entries: Vec<(u64, Vec<f32>)>) -> usize {
        let count = entries.len();
        let mut vectors = self.vectors.write().unwrap();
        let mut ids = self.ids.write().unwrap();

        vectors.reserve(count * 128);
        ids.reserve(count);

        for (id, vector) in entries {
            vectors.extend_from_slice(&vector);
            ids.push(id);
        }

        drop(vectors);
        drop(ids);
        *self.index.write().unwrap() = None;

        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        self.ensure_index();

        let index_guard = self.index.read().unwrap();
        let index = index_guard.as_ref().expect("index should be built");

        let vectors = self.vectors.read().unwrap();
        let ids = self.ids.read().unwrap();

        let k = top_k as usize;
        let n = ids.len();

        if n == 0 {
            return Vec::new();
        }

        let actual_k = k.min(n);

        // Find nearest centroids
        let nearest_clusters = self.find_nearest_centroids(index, query);

        // Search within selected clusters (vectors are contiguous per cluster)
        self.search_contiguous(index, query, &nearest_clusters, &vectors, &ids, actual_k)
    }

    fn ensure_index(&self) {
        if self.index.read().unwrap().is_none() {
            drop(self.index.read().unwrap());
            let mut index_guard = self.index.write().unwrap();
            if index_guard.is_none() {
                let mut vectors = self.vectors.write().unwrap();
                let mut ids = self.ids.write().unwrap();
                if ids.len() >= 1000 {
                    let index = build_ivf_index(&mut vectors, &mut ids);
                    *index_guard = Some(index);
                }
            }
        }
    }

    fn find_nearest_centroids(&self, index: &IvfIndex, query: &[f32]) -> Vec<usize> {
        let nlist = index.nlist;
        let nprobe = index.nprobe.min(nlist);
        let centroids = &index.centroids;

        let mut heap: BinaryHeap<CentroidDist> = BinaryHeap::with_capacity(nprobe + 1);

        for c in 0..nlist {
            let dist = l2_distance(query, &centroids[c * 128..(c + 1) * 128]);
            heap.push(CentroidDist {
                distance: dist,
                index: c,
            });
            if heap.len() > nprobe {
                heap.pop();
            }
        }

        heap.into_sorted_vec()
            .into_iter()
            .map(|cd| cd.index)
            .collect()
    }

    fn search_contiguous(
        &self,
        index: &IvfIndex,
        query: &[f32],
        cluster_ids: &[usize],
        vectors: &[f32],
        ids: &[u64],
        k: usize,
    ) -> Vec<SearchResult> {
        let ranges = &index.cluster_ranges;

        // Compute total candidates
        let total: usize = cluster_ids.iter().map(|&c| ranges[c].1 as usize).sum();
        if total == 0 {
            return Vec::new();
        }

        // Build a list of contiguous ranges to scan
        let scan_ranges: Vec<(usize, usize)> = cluster_ids
            .iter()
            .map(|&c| {
                let (start, count) = ranges[c];
                (start as usize, count as usize)
            })
            .collect();

        // Parallel scan over ranges
        let partial_results: Vec<Vec<HeapEntry>> = scan_ranges
            .par_iter()
            .map(|&(start, count)| {
                let end = start + count;
                let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(k + 1);
                for i in start..end {
                    let base = i * 128;
                    let dist = l2_distance(query, &vectors[base..base + 128]);
                    heap.push(HeapEntry {
                        distance: dist,
                        id: ids[i],
                    });
                    if heap.len() > k {
                        heap.pop();
                    }
                }
                heap.into_vec()
            })
            .collect();

        // Merge
        let mut merged: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(k + 1);
        for heap_vec in &partial_results {
            for entry in heap_vec {
                merged.push(*entry);
                if merged.len() > k {
                    merged.pop();
                }
            }
        }

        merged
            .into_sorted_vec()
            .into_iter()
            .map(|e| SearchResult {
                id: e.id,
                distance: e.distance,
            })
            .collect()
    }
}

// ---- CentroidDist ----

#[derive(PartialEq)]
struct CentroidDist {
    distance: f64,
    index: usize,
}

impl Eq for CentroidDist {}

impl PartialOrd for CentroidDist {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CentroidDist {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .partial_cmp(&other.distance)
            .unwrap_or(Ordering::Equal)
    }
}

// ---- IVF Index Builder (with contiguous reordering) ----

fn build_ivf_index(vectors: &mut Vec<f32>, ids: &mut Vec<u64>) -> IvfIndex {
    let n = ids.len();
    let dim: usize = 128;
    assert_eq!(vectors.len(), n * dim);

    let nlist = NLIST.min(n);

    let mut rng = StdRng::seed_from_u64(42);

    // ---- K-means on a subset ----
    let mut centroids: Vec<f32> = Vec::with_capacity(nlist * dim);

    // k-means++ initialization (approximate)
    // Pick first centroid randomly
    let first = rng.gen_range(0..n);
    centroids.extend_from_slice(&vectors[first * dim..(first + 1) * dim]);

    let mut min_dists: Vec<f64> = vec![f64::MAX; n];
    // Update min distances to the first centroid
    for i in 0..n {
        min_dists[i] = l2_distance(
            &vectors[first * dim..(first + 1) * dim],
            &vectors[i * dim..(i + 1) * dim],
        );
    }

    // Sample remaining centroids with probability proportional to squared distance
    for _ in 1..nlist {
        // Simple: pick a subset and choose the one with max min-distance
        let sample_size = (n / nlist).max(100);
        let mut best_dist = 0.0f64;
        let mut best_idx = 0usize;
        for _ in 0..sample_size {
            let idx = rng.gen_range(0..n);
            if min_dists[idx] > best_dist {
                best_dist = min_dists[idx];
                best_idx = idx;
            }
        }
        centroids.extend_from_slice(&vectors[best_idx * dim..(best_idx + 1) * dim]);

        // Update min distances
        for i in 0..n {
            let dist = l2_distance(
                &vectors[best_idx * dim..(best_idx + 1) * dim],
                &vectors[i * dim..(i + 1) * dim],
            );
            if dist < min_dists[i] {
                min_dists[i] = dist;
            }
        }
    }

    // Refine centroids with k-means (use a subset for speed)
    let train_size = n.min(100_000);
    let step = (n / train_size).max(1);
    let train_indices: Vec<usize> = (0..train_size).map(|i| i * step).collect();
    let mut assignments = vec![0u32; train_size];

    for _iter in 0..KMEANS_ITERS {
        assignments
            .par_iter_mut()
            .zip(train_indices.par_iter())
            .for_each(|(assign, &vi)| {
                let v = &vectors[vi * dim..(vi + 1) * dim];
                let mut best_dist = f64::MAX;
                let mut best_c = 0usize;
                for c in 0..nlist {
                    let dist = l2_distance(v, &centroids[c * dim..(c + 1) * dim]);
                    if dist < best_dist {
                        best_dist = dist;
                        best_c = c;
                    }
                }
                *assign = best_c as u32;
            });

        let mut new_centroids = vec![0.0f32; nlist * dim];
        let mut counts = vec![0usize; nlist];

        for (vi, &c) in train_indices.iter().zip(assignments.iter()) {
            let c = c as usize;
            let v = &vectors[vi * dim..(vi + 1) * dim];
            let offset = c * dim;
            for d in 0..dim {
                new_centroids[offset + d] += v[d];
            }
            counts[c] += 1;
        }

        for c in 0..nlist {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                let offset = c * dim;
                for d in 0..dim {
                    centroids[offset + d] = new_centroids[offset + d] * inv;
                }
            }
        }
    }

    // ---- Assign all vectors to clusters and reorder ----
    // First assign each vector to nearest centroid
    let all_assignments: Vec<usize> = (0..n)
        .into_par_iter()
        .map(|i| {
            let v = &vectors[i * dim..(i + 1) * dim];
            let mut best_dist = f64::MAX;
            let mut best_c = 0usize;
            for c in 0..nlist {
                let dist = l2_distance(v, &centroids[c * dim..(c + 1) * dim]);
                if dist < best_dist {
                    best_dist = dist;
                    best_c = c;
                }
            }
            best_c
        })
        .collect();

    // Count cluster sizes
    let mut cluster_counts = vec![0usize; nlist];
    for &c in &all_assignments {
        cluster_counts[c] += 1;
    }

    // Compute prefix sums for placement
    let mut cluster_starts = vec![0usize; nlist];
    let mut offset = 0usize;
    for c in 0..nlist {
        cluster_starts[c] = offset;
        offset += cluster_counts[c];
    }

    // Reorder vectors and ids by cluster
    let mut new_vectors = vec![0.0f32; n * dim];
    let mut new_ids = vec![0u64; n];
    let mut cluster_pos = vec![0usize; nlist];

    for i in 0..n {
        let c = all_assignments[i];
        let dest = cluster_starts[c] + cluster_pos[c];
        cluster_pos[c] += 1;

        // Copy vector
        let src_base = i * dim;
        let dst_base = dest * dim;
        new_vectors[dst_base..dst_base + dim].copy_from_slice(&vectors[src_base..src_base + dim]);
        new_ids[dest] = ids[i];
    }

    *vectors = new_vectors;
    *ids = new_ids;

    // Build cluster ranges
    let cluster_ranges: Vec<(u32, u32)> = cluster_starts
        .iter()
        .zip(cluster_counts.iter())
        .map(|(&s, &c)| (s as u32, c as u32))
        .collect();

    let nprobe = NPROBE.min(nlist);

    IvfIndex {
        centroids,
        cluster_ranges,
        nlist,
        nprobe,
    }
}
