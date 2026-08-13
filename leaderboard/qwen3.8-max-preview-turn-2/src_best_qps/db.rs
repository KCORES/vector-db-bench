use crate::api::SearchResult;
use crate::distance;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::RwLock;

const DIM: usize = 128;
const N_CENTROIDS: usize = 1024;
const N_PROBE: usize = 24;
const KMEANS_ITERS: usize = 10;

#[derive(Clone, Copy, PartialEq)]
struct F32Ord(f32);
impl Eq for F32Ord {}
impl PartialOrd for F32Ord {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}
impl Ord for F32Ord {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.partial_cmp(&other.0).unwrap_or(Ordering::Equal)
    }
}

struct IVFIndex {
    centroids: Vec<f32>,
    cluster_offsets: Vec<usize>,
    /// Cluster vectors stored as f16 (u16 bit patterns) for reduced memory bandwidth
    cluster_data_f16: Vec<u16>,
    cluster_ids: Vec<u64>,
}

struct InnerState {
    vectors: Vec<f32>,
    ids: Vec<u64>,
    index: Option<IVFIndex>,
    index_dirty: bool,
}

pub struct VectorDB {
    state: RwLock<InnerState>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            state: RwLock::new(InnerState {
                vectors: Vec::new(),
                ids: Vec::new(),
                index: None,
                index_dirty: false,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut state = self.state.write().unwrap();
        state.vectors.extend_from_slice(&vector);
        state.ids.push(id);
        state.index_dirty = true;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut state = self.state.write().unwrap();
        let count = vectors.len();
        for (id, vec) in &vectors {
            state.vectors.extend_from_slice(vec);
            state.ids.push(*id);
        }
        state.index_dirty = true;
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let k = top_k as usize;
        if k == 0 { return Vec::new(); }

        {
            let state = self.state.read().unwrap();
            if state.ids.is_empty() { return Vec::new(); }
            if !state.index_dirty && state.index.is_some() {
                return do_search(&state, vector, k);
            }
        }

        {
            let mut state = self.state.write().unwrap();
            if state.index_dirty && !state.ids.is_empty() {
                let n = state.ids.len();
                let index = build_ivf_index(&state.vectors, &state.ids, n);
                state.index = Some(index);
                state.index_dirty = false;
            }
        }

        let state = self.state.read().unwrap();
        do_search(&state, vector, k)
    }
}

fn do_search(state: &InnerState, query: &[f32], k: usize) -> Vec<SearchResult> {
    if let Some(index) = &state.index {
        search_ivf(query, k, index)
    } else {
        let mut heap: BinaryHeap<(F32Ord, u64)> = BinaryHeap::with_capacity(k + 1);
        let mut threshold = f32::MAX;
        let n = state.ids.len();
        for i in 0..n {
            let dist = distance::l2_distance_sq(query, &state.vectors[i*DIM..(i+1)*DIM]);
            if dist < threshold {
                heap.push((F32Ord(dist), state.ids[i]));
                if heap.len() > k { heap.pop(); }
                if heap.len() >= k { threshold = heap.peek().unwrap().0.0; }
            }
        }
        let mut results: Vec<SearchResult> = heap.into_iter()
            .map(|(F32Ord(d), id)| SearchResult { id, distance: (d as f64).sqrt() })
            .collect();
        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        results
    }
}

fn search_ivf(query: &[f32], k: usize, index: &IVFIndex) -> Vec<SearchResult> {
    let n_centroids = index.cluster_offsets.len() - 1;
    let n_probe = N_PROBE.min(n_centroids);

    let top_centroids = unsafe {
        distance::find_top_n_centroids_128(
            query.as_ptr(), index.centroids.as_ptr(), n_centroids, n_probe,
        )
    };

    let mut heap: BinaryHeap<(F32Ord, u64)> = BinaryHeap::with_capacity(k + 1);
    let mut threshold = f32::MAX;

    for &(_dist, c) in &top_centroids {
        let start = index.cluster_offsets[c];
        let end = index.cluster_offsets[c + 1];
        let n = end - start;
        if n == 0 { continue; }

        let data_ptr = unsafe { index.cluster_data_f16.as_ptr().add(start * DIM) };
        let ids_ptr = unsafe { index.cluster_ids.as_ptr().add(start) };

        unsafe {
            distance::scan_cluster_f16_128(
                query.as_ptr(),
                data_ptr,
                n,
                |dist, idx| {
                    if dist < threshold {
                        heap.push((F32Ord(dist), *ids_ptr.add(idx)));
                        if heap.len() > k { heap.pop(); }
                        if heap.len() >= k { threshold = heap.peek().unwrap().0.0; }
                    }
                },
            );
        }
    }

    let mut results: Vec<SearchResult> = heap.into_iter()
        .map(|(F32Ord(d), id)| SearchResult { id, distance: (d as f64).sqrt() })
        .collect();
    results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
    results
}

// --- Index Building ---

struct SimpleRng { state: u64 }
impl SimpleRng {
    fn new(seed: u64) -> Self { SimpleRng { state: seed } }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.state = x; x
    }
    fn next_usize(&mut self, max: usize) -> usize {
        (self.next_u64() % max as u64) as usize
    }
}

fn build_ivf_index(vectors: &[f32], ids: &[u64], n: usize) -> IVFIndex {
    let n_centroids = N_CENTROIDS.min(n);

    let mut rng = SimpleRng::new(42);
    let mut sample_indices: Vec<usize> = (0..n).collect();
    for i in 0..n_centroids {
        let j = i + rng.next_usize(n - i);
        sample_indices.swap(i, j);
    }

    let mut centroids = vec![0.0f32; n_centroids * DIM];
    for i in 0..n_centroids {
        let src = sample_indices[i];
        centroids[i*DIM..(i+1)*DIM].copy_from_slice(&vectors[src*DIM..(src+1)*DIM]);
    }

    let mut assignments = vec![0usize; n];

    for _iter in 0..KMEANS_ITERS {
        assignments.par_iter_mut().enumerate().for_each(|(i, assign)| {
            let vec_ptr = unsafe { vectors.as_ptr().add(i * DIM) };
            let (_, nearest) = unsafe {
                distance::find_nearest_centroid_128(vec_ptr, centroids.as_ptr(), n_centroids)
            };
            *assign = nearest;
        });

        let mut sums = vec![0.0f32; n_centroids * DIM];
        let mut counts = vec![0usize; n_centroids];
        for i in 0..n {
            let c = assignments[i];
            counts[c] += 1;
            let vb = i * DIM;
            let cb = c * DIM;
            for d in 0..DIM { sums[cb + d] += vectors[vb + d]; }
        }
        for c in 0..n_centroids {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                for d in 0..DIM { centroids[c*DIM+d] = sums[c*DIM+d] * inv; }
            }
        }
    }

    // Final assignment
    assignments.par_iter_mut().enumerate().for_each(|(i, assign)| {
        let vec_ptr = unsafe { vectors.as_ptr().add(i * DIM) };
        let (_, nearest) = unsafe {
            distance::find_nearest_centroid_128(vec_ptr, centroids.as_ptr(), n_centroids)
        };
        *assign = nearest;
    });

    // Build cluster data with f16 storage
    let mut cluster_sizes = vec![0usize; n_centroids];
    for &c in &assignments { cluster_sizes[c] += 1; }

    let mut cluster_offsets = vec![0usize; n_centroids + 1];
    for c in 0..n_centroids {
        cluster_offsets[c + 1] = cluster_offsets[c] + cluster_sizes[c];
    }

    // First build f32 cluster data, then convert to f16
    let mut cluster_data_f32 = vec![0.0f32; n * DIM];
    let mut cluster_ids = vec![0u64; n];
    let mut write_pos = cluster_offsets.clone();

    for i in 0..n {
        let c = assignments[i];
        let pos = write_pos[c];
        cluster_data_f32[pos*DIM..(pos+1)*DIM].copy_from_slice(&vectors[i*DIM..(i+1)*DIM]);
        cluster_ids[pos] = ids[i];
        write_pos[c] += 1;
    }

    // Convert to f16
    let mut cluster_data_f16 = vec![0u16; n * DIM];
    unsafe {
        distance::convert_f32_to_f16(
            cluster_data_f32.as_ptr(),
            cluster_data_f16.as_mut_ptr(),
            n * DIM,
        );
    }

    IVFIndex { centroids, cluster_offsets, cluster_data_f16, cluster_ids }
}
