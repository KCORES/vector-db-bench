use crate::api::*;
use crate::distance::l2_distance;
use std::sync::RwLock;
use rayon::prelude::*;

const DIM: usize = 128;
const N_LISTS: usize = 4096; // Number of IVF clusters
const N_PROBE: usize = 64;   // Number of clusters to search
const K_MEANS_ITERS: usize = 5;

pub struct VectorDB {
    ids: RwLock<Vec<u64>>,
    vectors: RwLock<Vec<f32>>, // flat storage: all vectors contiguous
    // IVF index
    centroids: RwLock<Vec<f32>>, // N_LISTS x DIM
    assignments: RwLock<Vec<u16>>, // Which centroid each vector belongs to
    // For each centroid, store indices of vectors in that cluster
    inverted_lists: RwLock<Vec<Vec<u32>>>,
    use_ivf: RwLock<bool>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            ids: RwLock::new(Vec::new()),
            vectors: RwLock::new(Vec::new()),
            centroids: RwLock::new(Vec::new()),
            assignments: RwLock::new(Vec::new()),
            inverted_lists: RwLock::new((0..N_LISTS).map(|_| Vec::new()).collect()),
            use_ivf: RwLock::new(false),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut ids = self.ids.write().unwrap();
        let mut vectors = self.vectors.write().unwrap();
        let idx = ids.len() as u32;
        ids.push(id);
        vectors.extend_from_slice(&vector);
        
        // If IVF is built, assign to nearest centroid
        if *self.use_ivf.read().unwrap() {
            let centroids = self.centroids.read().unwrap();
            let mut min_dist = f64::MAX;
            let mut best_centroid = 0;
            for c in 0..N_LISTS {
                let dist = l2_distance(&vector, &centroids[c * DIM..(c + 1) * DIM]);
                if dist < min_dist {
                    min_dist = dist;
                    best_centroid = c;
                }
            }
            drop(centroids);
            
            let mut assignments = self.assignments.write().unwrap();
            let mut lists = self.inverted_lists.write().unwrap();
            assignments.push(best_centroid as u16);
            lists[best_centroid].push(idx);
        }
    }

    pub fn bulk_insert(&self, batch: Vec<(u64, Vec<f32>)>) -> usize {
        let count = batch.len();
        
        // Check if we should build IVF index
        let current_size = self.ids.read().unwrap().len();
        let should_build_ivf = current_size + count >= 100_000;
        
        if should_build_ivf && !*self.use_ivf.read().unwrap() {
            // First bulk insert - insert data then build index
            self.do_bulk_insert(batch);
            self.build_ivf();
        } else {
            self.do_bulk_insert(batch);
            if *self.use_ivf.read().unwrap() {
                self.update_ivf_assignments(current_size, current_size + count);
            }
        }
        
        count
    }
    
    fn do_bulk_insert(&self, batch: Vec<(u64, Vec<f32>)>) {
        let mut ids = self.ids.write().unwrap();
        let mut vectors = self.vectors.write().unwrap();
        let mut assignments = self.assignments.write().unwrap();
        
        ids.reserve(batch.len());
        vectors.reserve(batch.len() * DIM);
        assignments.reserve(batch.len());
        
        for (id, vector) in batch {
            ids.push(id);
            vectors.extend_from_slice(&vector);
            assignments.push(0); // Placeholder
        }
    }
    
    fn build_ivf(&self) {
        let vectors = self.vectors.read().unwrap();
        let n = vectors.len() / DIM;
        
        if n < N_LISTS {
            return;
        }
        
        // Random initialization of centroids
        let mut centroids: Vec<f32> = vec![0.0; N_LISTS * DIM];
        let step = n / N_LISTS;
        for c in 0..N_LISTS {
            let start = c * step * DIM;
            centroids[c * DIM..(c + 1) * DIM]
                .copy_from_slice(&vectors[start..start + DIM]);
        }
        
        // K-means iterations
        let mut assignments: Vec<u16> = vec![0; n];
        
        for _ in 0..K_MEANS_ITERS {
            // Assign step
            let new_assignments: Vec<u16> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let vec = &vectors[i * DIM..(i + 1) * DIM];
                    let mut min_dist = f64::MAX;
                    let mut best = 0;
                    for c in 0..N_LISTS {
                        let dist = l2_distance(vec, &centroids[c * DIM..(c + 1) * DIM]);
                        if dist < min_dist {
                            min_dist = dist;
                            best = c;
                        }
                    }
                    best as u16
                })
                .collect();
            
            assignments.copy_from_slice(&new_assignments);
            
            // Update step: compute new centroids
            let mut new_centroids: Vec<f32> = vec![0.0; N_LISTS * DIM];
            let mut counts: Vec<u32> = vec![0; N_LISTS];
            
            for i in 0..n {
                let c = assignments[i] as usize;
                counts[c] += 1;
                let base = i * DIM;
                for d in 0..DIM {
                    new_centroids[c * DIM + d] += vectors[base + d];
                }
            }
            
            for c in 0..N_LISTS {
                if counts[c] > 0 {
                    let count = counts[c] as f32;
                    for d in 0..DIM {
                        new_centroids[c * DIM + d] /= count;
                    }
                    centroids[c * DIM..(c + 1) * DIM]
                        .copy_from_slice(&new_centroids[c * DIM..(c + 1) * DIM]);
                }
            }
        }
        
        // Build inverted lists
        let mut lists: Vec<Vec<u32>> = (0..N_LISTS).map(|_| Vec::new()).collect();
        for i in 0..n {
            let c = assignments[i] as usize;
            lists[c].push(i as u32);
        }
        
        // Save
        *self.centroids.write().unwrap() = centroids;
        *self.assignments.write().unwrap() = assignments;
        *self.inverted_lists.write().unwrap() = lists;
        *self.use_ivf.write().unwrap() = true;
    }
    
    fn update_ivf_assignments(&self, start_idx: usize, end_idx: usize) {
        let centroids = self.centroids.read().unwrap();
        let vectors = self.vectors.read().unwrap();
        let mut assignments = self.assignments.write().unwrap();
        let mut lists = self.inverted_lists.write().unwrap();
        
        for i in start_idx..end_idx {
            let vec = &vectors[i * DIM..(i + 1) * DIM];
            let mut min_dist = f64::MAX;
            let mut best_centroid = 0;
            for c in 0..N_LISTS {
                let dist = l2_distance(vec, &centroids[c * DIM..(c + 1) * DIM]);
                if dist < min_dist {
                    min_dist = dist;
                    best_centroid = c;
                }
            }
            assignments[i] = best_centroid as u16;
            lists[best_centroid].push(i as u32);
        }
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let use_ivf = *self.use_ivf.read().unwrap();
        
        if use_ivf {
            self.search_ivf(query, top_k)
        } else {
            self.search_brute_force(query, top_k)
        }
    }
    
    fn search_ivf(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let centroids = self.centroids.read().unwrap();
        let ids = self.ids.read().unwrap();
        let vectors = self.vectors.read().unwrap();
        let lists = self.inverted_lists.read().unwrap();
        let top_k = top_k as usize;
        
        // Find N_PROBE closest centroids
        let mut centroid_dists: Vec<(usize, f64)> = (0..N_LISTS)
            .map(|c| {
                let dist = l2_distance(query, &centroids[c * DIM..(c + 1) * DIM]);
                (c, dist)
            })
            .collect();
        
        centroid_dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        centroid_dists.truncate(N_PROBE);
        
        // Collect all candidates from these centroids
        let mut candidates: Vec<u32> = Vec::new();
        for (c, _) in &centroid_dists {
            candidates.extend_from_slice(&lists[*c]);
        }
        
        // Search candidates
        let mut results: Vec<(u64, f64)> = Vec::with_capacity(top_k);
        
        for &idx in &candidates {
            let start = idx as usize * DIM;
            let vec = &vectors[start..start + DIM];
            let dist = l2_distance(query, vec);
            
            if results.len() < top_k {
                results.push((ids[idx as usize], dist));
                if results.len() == top_k {
                    results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                }
            } else if dist < results[top_k - 1].1 {
                results[top_k - 1] = (ids[idx as usize], dist);
                let mut j = top_k - 1;
                while j > 0 && results[j].1 < results[j - 1].1 {
                    results.swap(j, j - 1);
                    j -= 1;
                }
            }
        }
        
        results.into_iter()
            .map(|(id, distance)| SearchResult { id, distance })
            .collect()
    }
    
    fn search_brute_force(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let ids = self.ids.read().unwrap();
        let vectors = self.vectors.read().unwrap();
        let n = ids.len();
        if n == 0 {
            return Vec::new();
        }
        
        let top_k = top_k as usize;
        let mut results: Vec<(u64, f64)> = Vec::with_capacity(top_k);
        
        for i in 0..n {
            let start = i * DIM;
            let vec = &vectors[start..start + DIM];
            let dist = l2_distance(query, vec);
            
            if results.len() < top_k {
                results.push((ids[i], dist));
                if results.len() == top_k {
                    results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                }
            } else if dist < results[top_k - 1].1 {
                results[top_k - 1] = (ids[i], dist);
                let mut j = top_k - 1;
                while j > 0 && results[j].1 < results[j - 1].1 {
                    results.swap(j, j - 1);
                    j -= 1;
                }
            }
        }
        
        results.into_iter()
            .map(|(id, distance)| SearchResult { id, distance })
            .collect()
    }
}
