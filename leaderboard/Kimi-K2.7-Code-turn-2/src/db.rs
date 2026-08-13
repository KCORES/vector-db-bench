use crate::api::*;
use crate::distance::l2_distance_128;
use rayon::prelude::*;
use std::sync::RwLock;

const K: usize = 512;
const L: usize = 16;
const DIM: usize = 128;

struct IVFIndex {
    centroids: Vec<f32>, // K * DIM flat
    data: Vec<f32>, // reordered vectors: bucket0 vectors, bucket1 vectors, ...
    ids: Vec<u64>, // reordered IDs
    bucket_offsets: Vec<usize>, // K offsets
    bucket_sizes: Vec<usize>, // K sizes
}

pub struct VectorDB {
    ids: RwLock<Vec<u64>>,
    data: RwLock<Vec<f32>>, // N * DIM flat (insertion order)
    index: RwLock<Option<IVFIndex>>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            ids: RwLock::new(Vec::with_capacity(1_100_000)),
            data: RwLock::new(Vec::with_capacity(1_100_000 * DIM)),
            index: RwLock::new(None),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut ids = self.ids.write().unwrap();
        let mut data = self.data.write().unwrap();
        ids.push(id);
        data.extend_from_slice(&vector);
        let mut index = self.index.write().unwrap();
        *index = None;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut ids = self.ids.write().unwrap();
        let mut data = self.data.write().unwrap();
        let count = vectors.len();
        ids.reserve(count);
        data.reserve(count * DIM);
        for (id, vector) in vectors {
            ids.push(id);
            data.extend_from_slice(&vector);
        }
        let n = ids.len();
        drop(ids);
        drop(data);
        n
    }

    fn build_index(&self) {
        let ids = self.ids.read().unwrap();
        let data = self.data.read().unwrap();
        let n = ids.len();
        
        if n == 0 {
            return;
        }
        
        let mut rng = fastrand::Rng::new();
        
        // Sample K centroids
        let mut centroids: Vec<f32> = Vec::with_capacity(K * DIM);
        for _ in 0..K {
            let idx = rng.usize(0..n);
            centroids.extend_from_slice(&data[idx * DIM..(idx + 1) * DIM]);
        }
        
        // Assign vectors to buckets in parallel
        let chunk_size = (n + 3) / 4;
        let chunks: Vec<Vec<(usize, usize)>> = (0..4)
            .into_par_iter()
            .map(|t| {
                let start = t * chunk_size;
                let end = ((t + 1) * chunk_size).min(n);
                let mut local = Vec::with_capacity(end - start);
                
                for i in start..end {
                    let vec_offset = i * DIM;
                    let mut min_dist = f64::INFINITY;
                    let mut min_idx = 0;
                    
                    for j in 0..K {
                        let dist = l2_distance_128(&data[vec_offset..vec_offset + DIM], &centroids[j * DIM..(j + 1) * DIM]);
                        if dist < min_dist {
                            min_dist = dist;
                            min_idx = j;
                        }
                    }
                    
                    local.push((i, min_idx));
                }
                
                local
            })
            .collect();
        
        let mut all_assignments: Vec<(usize, usize)> = Vec::with_capacity(n);
        for chunk in chunks {
            all_assignments.extend(chunk);
        }
        
        // Build buckets and compute offsets
        let mut bucket_sizes: Vec<usize> = vec![0; K];
        for &(_, bucket_idx) in &all_assignments {
            bucket_sizes[bucket_idx] += 1;
        }
        
        let mut bucket_offsets: Vec<usize> = Vec::with_capacity(K);
        let mut offset = 0;
        for size in &bucket_sizes {
            bucket_offsets.push(offset);
            offset += size;
        }
        
        // Reorder data and ids by bucket
        let mut reordered_data: Vec<f32> = Vec::with_capacity(n * DIM);
        let mut reordered_ids: Vec<u64> = Vec::with_capacity(n);
        let mut bucket_current: Vec<usize> = bucket_offsets.clone();
        
        for (vec_idx, bucket_idx) in all_assignments {
            let pos = bucket_current[bucket_idx];
            reordered_data.extend_from_slice(&data[vec_idx * DIM..(vec_idx + 1) * DIM]);
            reordered_ids.push(ids[vec_idx]);
            bucket_current[bucket_idx] = pos + 1;
        }
        
        let mut index = self.index.write().unwrap();
        *index = Some(IVFIndex {
            centroids,
            data: reordered_data,
            ids: reordered_ids,
            bucket_offsets,
            bucket_sizes,
        });
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        // Ensure index is built
        {
            let index = self.index.read().unwrap();
            if index.is_none() {
                drop(index);
                self.build_index();
            }
        }
        
        let index = self.index.read().unwrap();
        let index = index.as_ref().unwrap();
        let top_k = top_k as usize;
        
        // Find nearest L centroids
        let mut centroid_dists: Vec<(usize, f64)> = Vec::with_capacity(K);
        for i in 0..K {
            let dist = l2_distance_128(vector, &index.centroids[i * DIM..(i + 1) * DIM]);
            centroid_dists.push((i, dist));
        }
        centroid_dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        
        // Search nearest L buckets - gather all candidate vectors first
        let mut total_candidates = 0;
        for c in 0..L {
            let bucket_idx = centroid_dists[c].0;
            total_candidates += index.bucket_sizes[bucket_idx];
        }
        
        let mut heap: Vec<(u64, f64)> = Vec::with_capacity(top_k);
        
        for c in 0..L {
            let bucket_idx = centroid_dists[c].0;
            let start = index.bucket_offsets[bucket_idx];
            let end = start + index.bucket_sizes[bucket_idx];
            
            for i in start..end {
                let offset = i * DIM;
                let dist = l2_distance_128(vector, &index.data[offset..offset + DIM]);
                
                if heap.len() < top_k {
                    heap.push((index.ids[i], dist));
                    if heap.len() == top_k {
                        heap.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                    }
                } else {
                    let last_idx = heap.len() - 1;
                    if dist < heap[last_idx].1 {
                        heap[last_idx] = (index.ids[i], dist);
                        let mut idx = heap.len() - 1;
                        while idx > 0 && heap[idx].1 < heap[idx - 1].1 {
                            heap.swap(idx, idx - 1);
                            idx -= 1;
                        }
                    }
                }
            }
        }
        
        heap.into_iter()
            .map(|(id, distance)| SearchResult { id, distance })
            .collect()
    }
}
