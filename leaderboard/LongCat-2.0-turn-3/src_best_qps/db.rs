use crate::api::*;
use crate::distance::l2_distance;
use rayon::prelude::*;
use std::sync::RwLock;

const DIM: usize = 128;
const NUM_CELLS: usize = 2048;
const NUM_PROBE: usize = 48;
const TRAIN_SIZE: usize = 100_000;
const KMEANS_ITERATIONS: usize = 20;

struct IndexState {
    // Vectors stored in cell-major order: [cell0_vec0, cell0_vec1, ..., cell1_vec0, ...]
    data: Vec<f32>,
    ids: Vec<u64>,
    centroids: Vec<f32>,
    cell_offsets: Vec<usize>, // NUM_CELLS + 1 offsets (in vectors, not floats)
    trained: bool,
}

pub struct VectorDB {
    dim: usize,
    state: RwLock<IndexState>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            dim: DIM,
            state: RwLock::new(IndexState {
                data: Vec::new(),
                ids: Vec::new(),
                centroids: Vec::new(),
                cell_offsets: Vec::new(),
                trained: false,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        assert_eq!(vector.len(), self.dim);
        let mut state = self.state.write().unwrap();
        state.ids.push(id);
        state.data.extend_from_slice(&vector);
        state.trained = false;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut state = self.state.write().unwrap();
        let count = vectors.len();
        state.ids.reserve(count);
        state.data.reserve(count * self.dim);
        for (id, vector) in vectors {
            assert_eq!(vector.len(), self.dim);
            state.ids.push(id);
            state.data.extend_from_slice(&vector);
        }
        state.trained = false;
        count
    }

    fn train(&self) {
        // Read data for training
        let (data, ids, n) = {
            let state = self.state.read().unwrap();
            (state.data.clone(), state.ids.clone(), state.ids.len())
        };

        if n == 0 {
            return;
        }

        let dim = self.dim;

        // Sample TRAIN_SIZE vectors for k-means
        let sample_size = n.min(TRAIN_SIZE);
        let step = n / sample_size;

        // Initialize centroids with evenly spaced selection
        let mut centroids = vec![0.0f32; NUM_CELLS * dim];
        for i in 0..NUM_CELLS {
            let src_idx = (i * n / NUM_CELLS).min(n - 1);
            let src_start = src_idx * dim;
            centroids[i * dim..(i + 1) * dim].copy_from_slice(&data[src_start..src_start + dim]);
        }

        // K-means iterations
        let mut assignments = vec![0usize; sample_size];

        for _ in 0..KMEANS_ITERATIONS {
            // Assign samples to nearest centroid
            for (i, assignment) in assignments.iter_mut().enumerate() {
                let src_idx = i * step;
                let sample = &data[src_idx * dim..(src_idx + 1) * dim];

                let mut best_dist = f64::INFINITY;
                let mut best_cell = 0;
                for c in 0..NUM_CELLS {
                    let cent = &centroids[c * dim..(c + 1) * dim];
                    let dist = l2_distance(sample, cent);
                    if dist < best_dist {
                        best_dist = dist;
                        best_cell = c;
                    }
                }
                *assignment = best_cell;
            }

            // Recompute centroids
            let mut new_centroids = vec![0.0f32; NUM_CELLS * dim];
            let mut counts = vec![0usize; NUM_CELLS];

            for (i, &cell) in assignments.iter().enumerate() {
                let src_idx = i * step;
                let sample = &data[src_idx * dim..(src_idx + 1) * dim];
                let cent_start = cell * dim;
                for j in 0..dim {
                    new_centroids[cent_start + j] += sample[j];
                }
                counts[cell] += 1;
            }

            for c in 0..NUM_CELLS {
                if counts[c] > 0 {
                    let inv_count = 1.0 / counts[c] as f32;
                    let cent_start = c * dim;
                    for j in 0..dim {
                        centroids[cent_start + j] = new_centroids[cent_start + j] * inv_count;
                    }
                }
            }
        }

        // Assign all vectors to cells
        let mut all_assignments = vec![0usize; n];
        for i in 0..n {
            let vec_data = &data[i * dim..(i + 1) * dim];
            let mut best_dist = f64::INFINITY;
            let mut best_cell = 0;
            for c in 0..NUM_CELLS {
                let cent = &centroids[c * dim..(c + 1) * dim];
                let dist = l2_distance(vec_data, cent);
                if dist < best_dist {
                    best_dist = dist;
                    best_cell = c;
                }
            }
            all_assignments[i] = best_cell;
        }

        // Reorder vectors by cell for cache-friendly access
        let mut cell_counts = vec![0usize; NUM_CELLS];
        for &cell in &all_assignments {
            cell_counts[cell] += 1;
        }

        let mut cell_offsets = vec![0usize; NUM_CELLS + 1];
        for i in 0..NUM_CELLS {
            cell_offsets[i + 1] = cell_offsets[i] + cell_counts[i];
        }

        let mut new_data = vec![0.0f32; n * dim];
        let mut new_ids = vec![0u64; n];
        let mut fill_offsets = cell_offsets.clone();

        for i in 0..n {
            let cell = all_assignments[i];
            let dest_idx = fill_offsets[cell];
            new_data[dest_idx * dim..(dest_idx + 1) * dim]
                .copy_from_slice(&data[i * dim..(i + 1) * dim]);
            new_ids[dest_idx] = ids[i];
            fill_offsets[cell] += 1;
        }

        // Update state
        let mut state = self.state.write().unwrap();
        state.data = new_data;
        state.ids = new_ids;
        state.centroids = centroids;
        state.cell_offsets = cell_offsets;
        state.trained = true;
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        // Lazy training
        {
            let trained = {
                let state = self.state.read().unwrap();
                state.trained
            };
            if !trained {
                self.train();
            }
        }

        let state = self.state.read().unwrap();
        let n = state.ids.len();
        let dim = self.dim;
        let top_k = top_k as usize;

        if n == 0 {
            return Vec::new();
        }

        let top_k = top_k.min(n);

        // Find top NUM_PROBE centroids
        let mut centroid_dists: Vec<(usize, f64)> = (0..NUM_CELLS)
            .map(|c| {
                let cent_start = c * dim;
                let dist = l2_distance(vector, &state.centroids[cent_start..cent_start + dim]);
                (c, dist)
            })
            .collect();
        centroid_dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

        // Search within probed cells
        let probed_cells: Vec<usize> = centroid_dists[..NUM_PROBE].iter().map(|(c, _)| *c).collect();

        let results: Vec<(usize, f64)> = probed_cells
            .par_iter()
            .flat_map(|&cell| {
                let vec_start_idx = state.cell_offsets[cell];
                let vec_end_idx = state.cell_offsets[cell + 1];
                let mut local_heap: Vec<(usize, f64)> = Vec::with_capacity(top_k + 1);

                for vec_idx in vec_start_idx..vec_end_idx {
                    let data_start = vec_idx * dim;
                    let dist = l2_distance(&state.data[data_start..data_start + dim], vector);

                    if local_heap.len() < top_k {
                        local_heap.push((vec_idx, dist));
                        if local_heap.len() == top_k {
                            local_heap.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                        }
                    } else if dist < local_heap[0].1 {
                        local_heap[0] = (vec_idx, dist);
                        // Bubble down to maintain max-heap
                        let mut i = 0;
                        loop {
                            let left = 2 * i + 1;
                            let right = 2 * i + 2;
                            let mut largest = i;
                            if left < top_k && local_heap[left].1 > local_heap[largest].1 {
                                largest = left;
                            }
                            if right < top_k && local_heap[right].1 > local_heap[largest].1 {
                                largest = right;
                            }
                            if largest == i {
                                break;
                            }
                            local_heap.swap(i, largest);
                            i = largest;
                        }
                    }
                }
                local_heap
            })
            .collect();

        // Merge results from all cells
        let mut final_heap: Vec<(usize, f64)> = Vec::with_capacity(top_k + 1);
        for (idx, dist) in results {
            if final_heap.len() < top_k {
                final_heap.push((idx, dist));
                if final_heap.len() == top_k {
                    final_heap.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                }
            } else if dist < final_heap[0].1 {
                final_heap[0] = (idx, dist);
                let mut i = 0;
                loop {
                    let left = 2 * i + 1;
                    let right = 2 * i + 2;
                    let mut largest = i;
                    if left < top_k && final_heap[left].1 > final_heap[largest].1 {
                        largest = left;
                    }
                    if right < top_k && final_heap[right].1 > final_heap[largest].1 {
                        largest = right;
                    }
                    if largest == i {
                        break;
                    }
                    final_heap.swap(i, largest);
                    i = largest;
                }
            }
        }

        final_heap.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

        final_heap
            .into_iter()
            .map(|(idx, dist)| SearchResult {
                id: state.ids[idx],
                distance: dist,
            })
            .collect()
    }
}