use crate::api::SearchResult;
use crate::distance::l2_squared;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::RwLock;

const DIM: usize = 128;
const IVF_K: usize = 4096;
const IVF_NPROBE: usize = 56;
const MIN_INDEX_SIZE: usize = 50_000;
const KMEANS_SAMPLE: usize = 100_000;
const KMEANS_ITERS: usize = 10;

#[derive(Clone, Copy)]
struct Candidate {
    distance: f32,
    id: u64,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance && self.id == other.id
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
        self.distance
            .partial_cmp(&other.distance)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.id.cmp(&other.id))
    }
}

struct Index {
    k: usize,
    centroids: Vec<f32>,
    offsets: Vec<u32>,
}

struct Storage {
    ids: Vec<u64>,
    vectors: Vec<f32>,
    index: Option<Index>,
}

pub struct VectorDB {
    inner: RwLock<Storage>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(Storage {
                ids: Vec::new(),
                vectors: Vec::new(),
                index: None,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        if vector.len() != DIM {
            return;
        }
        let mut storage = self.inner.write().unwrap();
        storage.index = None;
        storage.ids.push(id);
        storage.vectors.extend_from_slice(&vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut storage = self.inner.write().unwrap();
        let mut inserted = 0;
        for (id, vector) in vectors {
            if vector.len() != DIM {
                continue;
            }
            storage.ids.push(id);
            storage.vectors.extend_from_slice(&vector);
            inserted += 1;
        }
        storage.index = None;
        inserted
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        if vector.len() != DIM {
            return Vec::new();
        }
        let k = top_k as usize;
        if k == 0 {
            return Vec::new();
        }

        {
            let storage = self.inner.read().unwrap();
            if storage.ids.is_empty() {
                return Vec::new();
            }
            if let Some(index) = &storage.index {
                return search_index(&storage, index, vector, k);
            }
            if storage.ids.len() < MIN_INDEX_SIZE {
                return brute_force_search(&storage, vector, k);
            }
        }

        // Build the IVF index lazily on the first search after bulk loading.
        {
            let mut storage = self.inner.write().unwrap();
            if storage.index.is_none() && storage.ids.len() >= MIN_INDEX_SIZE {
                let index = build_index(&mut storage);
                storage.index = Some(index);
            }
        }

        let storage = self.inner.read().unwrap();
        if let Some(index) = &storage.index {
            search_index(&storage, index, vector, k)
        } else {
            brute_force_search(&storage, vector, k)
        }
    }
}

fn brute_force_search(storage: &Storage, vector: &[f32], k: usize) -> Vec<SearchResult> {
    let n = storage.ids.len();
    if n == 0 {
        return Vec::new();
    }

    let mut heap: BinaryHeap<Candidate> = BinaryHeap::with_capacity(k.min(n));
    let mut worst = f32::INFINITY;

    for i in 0..n {
        let start = i * DIM;
        let v = &storage.vectors[start..start + DIM];
        let dist_sq = l2_squared(vector, v);

        if heap.len() < k {
            heap.push(Candidate {
                distance: dist_sq,
                id: storage.ids[i],
            });
            if heap.len() == k {
                worst = heap.peek().unwrap().distance;
            }
        } else if dist_sq < worst {
            heap.pop();
            heap.push(Candidate {
                distance: dist_sq,
                id: storage.ids[i],
            });
            worst = heap.peek().unwrap().distance;
        }
    }

    heap_to_results(heap)
}

fn search_index(storage: &Storage, index: &Index, vector: &[f32], k: usize) -> Vec<SearchResult> {
    let mut centroid_dists: Vec<(f32, u32)> = (0..index.k)
        .map(|i| {
            let start = i * DIM;
            let d = l2_squared(vector, &index.centroids[start..start + DIM]);
            (d, i as u32)
        })
        .collect();

    centroid_dists.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));

    let nprobe = IVF_NPROBE.min(index.k);
    let mut heap: BinaryHeap<Candidate> = BinaryHeap::with_capacity(k);
    let mut worst = f32::INFINITY;

    for &(_, centroid) in centroid_dists.iter().take(nprobe) {
        let c = centroid as usize;
        let start = index.offsets[c] as usize;
        let end = index.offsets[c + 1] as usize;

        for pos in start..end {
            let vstart = pos * DIM;
            let dist_sq = l2_squared(vector, &storage.vectors[vstart..vstart + DIM]);

            if heap.len() < k {
                heap.push(Candidate {
                    distance: dist_sq,
                    id: storage.ids[pos],
                });
                if heap.len() == k {
                    worst = heap.peek().unwrap().distance;
                }
            } else if dist_sq < worst {
                heap.pop();
                heap.push(Candidate {
                    distance: dist_sq,
                    id: storage.ids[pos],
                });
                worst = heap.peek().unwrap().distance;
            }
        }
    }

    heap_to_results(heap)
}

fn heap_to_results(heap: BinaryHeap<Candidate>) -> Vec<SearchResult> {
    heap.into_sorted_vec()
        .into_iter()
        .map(|c| SearchResult {
            id: c.id,
            distance: (c.distance as f64).sqrt(),
        })
        .collect()
}

fn build_index(storage: &mut Storage) -> Index {
    let n = storage.ids.len();
    let k = IVF_K.min(n);
    let sample_count = KMEANS_SAMPLE.min(n);
    let mut sample_indices = Vec::with_capacity(sample_count);
    for i in 0..sample_count {
        sample_indices.push((i * (n - 1) / (sample_count - 1).max(1)) as u32);
    }

    let mut sample = Vec::with_capacity(sample_count * DIM);
    for &idx in &sample_indices {
        let start = idx as usize * DIM;
        sample.extend_from_slice(&storage.vectors[start..start + DIM]);
    }

    let centroids = kmeans(&sample, sample_count, k, DIM);

    // Assign every base vector to its nearest centroid.
    let per_thread_lists: Vec<Vec<u32>> = (0..n)
        .into_par_iter()
        .fold(
            || vec![Vec::new(); k],
            |mut lists, i| {
                let start = i * DIM;
                let c = nearest_centroid(&storage.vectors[start..start + DIM], &centroids, k) as usize;
                lists[c].push(i as u32);
                lists
            },
        )
        .reduce(
            || vec![Vec::new(); k],
            |mut a, b| {
                for i in 0..k {
                    a[i].extend_from_slice(&b[i]);
                }
                a
            },
        );

    // Reorder vectors and ids by cluster so selected posting lists are contiguous.
    let mut new_ids = Vec::with_capacity(n);
    let mut new_vectors = Vec::with_capacity(n * DIM);
    let mut offsets = Vec::with_capacity(k + 1);
    offsets.push(0u32);

    for c in 0..k {
        for &original_pos in &per_thread_lists[c] {
            let orig = original_pos as usize;
            new_ids.push(storage.ids[orig]);
            let start = orig * DIM;
            new_vectors.extend_from_slice(&storage.vectors[start..start + DIM]);
        }
        offsets.push(new_ids.len() as u32);
    }

    storage.ids = new_ids;
    storage.vectors = new_vectors;

    Index {
        k,
        centroids,
        offsets,
    }
}

fn kmeans(sample: &[f32], sample_count: usize, k: usize, dim: usize) -> Vec<f32> {
    let mut centroids = vec![0.0f32; k * dim];

    // Deterministic initialization: evenly spaced sample vectors.
    for c in 0..k {
        let idx = c * (sample_count - 1) / (k - 1).max(1);
        let src = idx * dim;
        let dst = c * dim;
        centroids[dst..dst + dim].copy_from_slice(&sample[src..src + dim]);
    }

    let mut assignments = vec![0u32; sample_count];

    for _ in 0..KMEANS_ITERS {
        assignments
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, a)| {
                *a = nearest_centroid(&sample[i * dim..(i + 1) * dim], &centroids, k);
            });

        let (sums, counts): (Vec<f32>, Vec<u32>) = (0..sample_count)
            .into_par_iter()
            .fold(
                || (vec![0.0f32; k * dim], vec![0u32; k]),
                |(mut sums, mut counts), i| {
                    let c = assignments[i] as usize;
                    let cstart = c * dim;
                    let sstart = i * dim;
                    for d in 0..dim {
                        sums[cstart + d] += sample[sstart + d];
                    }
                    counts[c] += 1;
                    (sums, counts)
                },
            )
            .reduce(
                || (vec![0.0f32; k * dim], vec![0u32; k]),
                |(mut sums_a, mut counts_a), (sums_b, counts_b)| {
                    for i in 0..k * dim {
                        sums_a[i] += sums_b[i];
                    }
                    for i in 0..k {
                        counts_a[i] += counts_b[i];
                    }
                    (sums_a, counts_a)
                },
            );

        for c in 0..k {
            if counts[c] > 0 {
                let cstart = c * dim;
                let count = counts[c] as f32;
                for d in 0..dim {
                    centroids[cstart + d] = sums[cstart + d] / count;
                }
            }
            // Empty clusters keep their previous centroid.
        }
    }

    centroids
}

#[inline]
fn nearest_centroid(vector: &[f32], centroids: &[f32], k: usize) -> u32 {
    let mut best = 0u32;
    let mut best_dist = f32::INFINITY;

    for c in 0..k {
        let start = c * DIM;
        let d = l2_squared(vector, &centroids[start..start + DIM]);
        if d < best_dist {
            best_dist = d;
            best = c as u32;
        }
    }

    best
}
