use crate::api::*;
use crate::distance::{l2_distance, l2_distance_squared};
use rand::seq::SliceRandom;
use rand::Rng;
use std::sync::RwLock;

const DIM: usize = 128;
const NUM_CLUSTERS: usize = 1024;
const NUM_CLUSTERS_TO_SEARCH: usize = 30;

pub struct VectorDB {
    data: RwLock<VectorData>,
}

struct VectorData {
    ids: Vec<u64>,
    vectors: Vec<f32>,
    // IVF index
    centroids: Vec<f32>,           // NUM_CLUSTERS * DIM
    cluster_assignments: Vec<Vec<usize>>,  // For each cluster, list of vector indices
    indexed: bool,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            data: RwLock::new(VectorData {
                ids: Vec::new(),
                vectors: Vec::new(),
                centroids: Vec::new(),
                cluster_assignments: Vec::new(),
                indexed: false,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut data = self.data.write().unwrap();
        data.ids.push(id);
        data.vectors.extend_from_slice(&vector);
        data.indexed = false;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut data = self.data.write().unwrap();
        let count = vectors.len();
        
        // Store all vectors
        for (id, vector) in &vectors {
            data.ids.push(*id);
            data.vectors.extend_from_slice(vector);
        }
        
        // Build IVF index after inserting all vectors
        self.build_index(&mut data);
        
        count
    }
    
    fn build_index(&self, data: &mut VectorData) {
        let num_vectors = data.ids.len();
        if num_vectors < NUM_CLUSTERS {
            return;
        }
        
        // Step 1: Initialize centroids using K-means++ initialization
        let mut centroids = vec![0.0f32; NUM_CLUSTERS * DIM];
        init_centroids_kmeans_plus_plus(&data.vectors, num_vectors, &mut centroids);
        
        // Step 2: Run K-means for a few iterations
        let mut assignments = vec![0usize; num_vectors];
        for _ in 0..15 {
            // E-step: assign vectors to nearest centroid
            for i in 0..num_vectors {
                let offset = i * DIM;
                let v = &data.vectors[offset..offset + DIM];
                assignments[i] = find_nearest_centroid(v, &centroids);
            }
            
            // M-step: update centroids
            for c in 0..NUM_CLUSTERS {
                let offset = c * DIM;
                for j in 0..DIM {
                    centroids[offset + j] = 0.0;
                }
            }
            
            let mut counts = vec![0u32; NUM_CLUSTERS];
            for i in 0..num_vectors {
                let centroid_idx = assignments[i];
                let v_offset = i * DIM;
                let c_offset = centroid_idx * DIM;
                for j in 0..DIM {
                    centroids[c_offset + j] += data.vectors[v_offset + j];
                }
                counts[centroid_idx] += 1;
            }
            
            for c in 0..NUM_CLUSTERS {
                let count = counts[c] as f32;
                if count > 0.0 {
                    let offset = c * DIM;
                    for j in 0..DIM {
                        centroids[offset + j] /= count;
                    }
                }
            }
        }
        
        // Build cluster assignments for search
        let mut cluster_assignments = vec![Vec::new(); NUM_CLUSTERS];
        for i in 0..num_vectors {
            let centroid_idx = assignments[i];
            cluster_assignments[centroid_idx].push(i);
        }
        
        data.centroids = centroids;
        data.cluster_assignments = cluster_assignments;
        data.indexed = true;
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let data = self.data.read().unwrap();
        let top_k = top_k as usize;
        
        // If no index built, fall back to brute force
        if !data.indexed || data.centroids.is_empty() {
            return self.search_brute_force(&data, vector, top_k);
        }
        
        // Step 1: Find nearest centroids
        let mut centroid_distances: Vec<(usize, f64)> = (0..NUM_CLUSTERS)
            .map(|i| {
                let offset = i * DIM;
                let centroid = &data.centroids[offset..offset + DIM];
                (i, l2_distance_squared(vector, centroid))
            })
            .collect();
        
        centroid_distances.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        centroid_distances.truncate(NUM_CLUSTERS_TO_SEARCH);
        
        // Step 2: Search within selected clusters
        use std::collections::BinaryHeap;
        use std::cmp::Ordering;
        
        #[derive(Debug, Clone, Copy)]
        struct HeapEntry {
            distance_sq: f64,
            index: usize,
        }
        
        impl PartialEq for HeapEntry {
            fn eq(&self, other: &Self) -> bool {
                self.distance_sq == other.distance_sq
            }
        }
        
        impl Eq for HeapEntry {}
        
        impl PartialOrd for HeapEntry {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                self.distance_sq.partial_cmp(&other.distance_sq)
            }
        }
        
        impl Ord for HeapEntry {
            fn cmp(&self, other: &Self) -> Ordering {
                self.partial_cmp(other).unwrap_or(Ordering::Equal)
            }
        }
        
        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(top_k + 1);
        
        // Search within selected clusters
        for (cluster_idx, _) in &centroid_distances {
            if let Some(indices) = data.cluster_assignments.get(*cluster_idx) {
                for &vec_idx in indices {
                    let offset = vec_idx * DIM;
                    let v = &data.vectors[offset..offset + DIM];
                    let distance_sq = l2_distance_squared(vector, v);
                    
                    if heap.len() < top_k {
                        heap.push(HeapEntry { distance_sq, index: vec_idx });
                    } else if let Some(top) = heap.peek() {
                        if distance_sq < top.distance_sq {
                            heap.pop();
                            heap.push(HeapEntry { distance_sq, index: vec_idx });
                        }
                    }
                }
            }
        }
        
        // Convert to results
        let mut results: Vec<SearchResult> = heap
            .into_sorted_vec()
            .into_iter()
            .map(|entry| SearchResult {
                id: data.ids[entry.index],
                distance: entry.distance_sq.sqrt(),
            })
            .collect();
        
        results.reverse();
        results
    }
    
    fn search_brute_force(&self, data: &VectorData, vector: &[f32], top_k: usize) -> Vec<SearchResult> {
        let num_vectors = data.ids.len();
        
        use std::collections::BinaryHeap;
        use std::cmp::Ordering;
        
        #[derive(Debug, Clone, Copy)]
        struct HeapEntry {
            distance_sq: f64,
            index: usize,
        }
        
        impl PartialEq for HeapEntry {
            fn eq(&self, other: &Self) -> bool {
                self.distance_sq == other.distance_sq
            }
        }
        
        impl Eq for HeapEntry {}
        
        impl PartialOrd for HeapEntry {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                self.distance_sq.partial_cmp(&other.distance_sq)
            }
        }
        
        impl Ord for HeapEntry {
            fn cmp(&self, other: &Self) -> Ordering {
                self.partial_cmp(other).unwrap_or(Ordering::Equal)
            }
        }
        
        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(top_k + 1);
        
        for i in 0..num_vectors {
            let offset = i * DIM;
            let v = &data.vectors[offset..offset + DIM];
            let distance_sq = l2_distance_squared(vector, v);
            
            if heap.len() < top_k {
                heap.push(HeapEntry { distance_sq, index: i });
            } else if let Some(top) = heap.peek() {
                if distance_sq < top.distance_sq {
                    heap.pop();
                    heap.push(HeapEntry { distance_sq, index: i });
                }
            }
        }
        
        let mut results: Vec<SearchResult> = heap
            .into_sorted_vec()
            .into_iter()
            .map(|entry| SearchResult {
                id: data.ids[entry.index],
                distance: entry.distance_sq.sqrt(),
            })
            .collect();
        
        results.reverse();
        results
    }
}

fn init_centroids_kmeans_plus_plus(all_vectors: &[f32], num_vectors: usize, centroids: &mut [f32]) {
    let mut rng = rand::thread_rng();
    
    // First centroid: random choice
    let first = rng.gen_range(0..num_vectors);
    let src_offset = first * DIM;
    let dst_offset = 0;
    centroids[dst_offset..dst_offset + DIM].copy_from_slice(&all_vectors[src_offset..src_offset + DIM]);
    
    // Remaining centroids: K-means++ initialization
    let mut distances = vec![f64::MAX; num_vectors];
    
    for c in 1..NUM_CLUSTERS {
        // Compute min distance to any existing centroid for each vector
        for i in 0..num_vectors {
            let v_offset = i * DIM;
            let v = &all_vectors[v_offset..v_offset + DIM];
            
            let mut min_dist = f64::MAX;
            for j in 0..c {
                let c_offset = j * DIM;
                let centroid = &centroids[c_offset..c_offset + DIM];
                let dist = l2_distance_squared(v, centroid);
                if dist < min_dist {
                    min_dist = dist;
                }
            }
            if min_dist < distances[i] {
                distances[i] = min_dist;
            }
        }
        
        // Choose next centroid with probability proportional to distance
        let total: f64 = distances.iter().sum();
        if total <= 0.0 {
            // Fallback: choose randomly
            let next = rng.gen_range(0..num_vectors);
            let src_offset = next * DIM;
            let dst_offset = c * DIM;
            centroids[dst_offset..dst_offset + DIM].copy_from_slice(&all_vectors[src_offset..src_offset + DIM]);
        } else {
            let mut r: f64 = rng.gen_range(0.0..total);
            let mut next = 0;
            for i in 0..num_vectors {
                r -= distances[i];
                if r <= 0.0 {
                    next = i;
                    break;
                }
            }
            
            // Copy the chosen vector to centroids
            let src_offset = next * DIM;
            let dst_offset = c * DIM;
            centroids[dst_offset..dst_offset + DIM].copy_from_slice(&all_vectors[src_offset..src_offset + DIM]);
        }
    }
}

fn find_nearest_centroid(vector: &[f32], centroids: &[f32]) -> usize {
    let mut min_dist = f64::MAX;
    let mut min_idx = 0;
    
    for i in 0..NUM_CLUSTERS {
        let offset = i * DIM;
        let centroid = &centroids[offset..offset + DIM];
        let dist = l2_distance_squared(vector, centroid);
        if dist < min_dist {
            min_dist = dist;
            min_idx = i;
        }
    }
    
    min_idx
}
