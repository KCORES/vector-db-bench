use crate::api::*;
use crate::distance::l2_distance;
use parking_lot::RwLock;
use rayon::prelude::*;
use std::collections::BinaryHeap;
use std::cmp::Ordering;

const DIM: usize = 128;
const N_LISTS: usize = 4096;
const N_PROBE: usize = 48;
const K_MEANS_ITERS: usize = 5;

#[derive(Clone, Copy)]
struct Candidate {
    id: u64,
    distance: f64,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance && self.id == other.id
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.distance.partial_cmp(&other.distance)
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance.partial_cmp(&other.distance).unwrap_or(Ordering::Equal)
    }
}

pub struct VectorDB {
    ids: RwLock<Vec<u64>>,
    vectors: RwLock<Vec<f32>>,
    centroids: RwLock<Vec<f32>>,
    assignments: RwLock<Vec<u16>>,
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
        let mut ids = self.ids.write();
        let mut vectors = self.vectors.write();
        ids.push(id);
        vectors.extend_from_slice(&vector);
    }

    pub fn bulk_insert(&self, batch: Vec<(u64, Vec<f32>)>) -> usize {
        let count = batch.len();
        let current_size = self.ids.read().len();
        let should_build_ivf = current_size + count >= 100_000;
        
        if should_build_ivf && !*self.use_ivf.read() {
            self.do_bulk_insert(batch);
            self.build_ivf();
        } else {
            let start_idx = current_size;
            self.do_bulk_insert(batch);
            if *self.use_ivf.read() {
                self.update_ivf_assignments(start_idx, start_idx + count);
            }
        }
        
        count
    }
    
    fn do_bulk_insert(&self, batch: Vec<(u64, Vec<f32>)>) {
        let mut ids = self.ids.write();
        let mut vectors = self.vectors.write();
        let mut assignments = self.assignments.write();
        
        ids.reserve(batch.len());
        vectors.reserve(batch.len() * DIM);
        assignments.reserve(batch.len());
        
        for (id, vector) in batch {
            ids.push(id);
            vectors.extend_from_slice(&vector);
            assignments.push(0);
        }
    }
    
    fn build_ivf(&self) {
        let vectors = self.vectors.read();
        let n = vectors.len() / DIM;
        
        if n < N_LISTS {
            return;
        }
        
        let mut centroids: Vec<f32> = vec![0.0; N_LISTS * DIM];
        let step = n / N_LISTS;
        for c in 0..N_LISTS {
            let start = c * step * DIM;
            centroids[c * DIM..(c + 1) * DIM]
                .copy_from_slice(&vectors[start..start + DIM]);
        }
        
        let mut assignments: Vec<u16> = vec![0; n];
        
        for _ in 0..K_MEANS_ITERS {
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
        
        let mut lists: Vec<Vec<u32>> = (0..N_LISTS).map(|_| Vec::new()).collect();
        for i in 0..n {
            let c = assignments[i] as usize;
            lists[c].push(i as u32);
        }
        
        *self.centroids.write() = centroids;
        *self.assignments.write() = assignments;
        *self.inverted_lists.write() = lists;
        *self.use_ivf.write() = true;
    }
    
    fn update_ivf_assignments(&self, start_idx: usize, end_idx: usize) {
        let centroids = self.centroids.read();
        let vectors = self.vectors.read();
        let mut assignments = self.assignments.write();
        let mut lists = self.inverted_lists.write();
        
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
        let use_ivf = *self.use_ivf.read();
        
        if use_ivf {
            self.search_ivf(query, top_k)
        } else {
            self.search_brute_force(query, top_k)
        }
    }
    
    fn search_ivf(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let centroids = self.centroids.read();
        let ids = self.ids.read();
        let vectors = self.vectors.read();
        let lists = self.inverted_lists.read();
        let top_k = top_k as usize;
        
        let mut centroid_dists: Vec<(usize, f64)> = (0..N_LISTS)
            .map(|c| {
                let dist = l2_distance(query, &centroids[c * DIM..(c + 1) * DIM]);
                (c, dist)
            })
            .collect();
        
        centroid_dists.select_nth_unstable_by(N_PROBE - 1, |a, b| a.1.partial_cmp(&b.1).unwrap());
        centroid_dists.truncate(N_PROBE);
        
        let mut heap: BinaryHeap<Candidate> = BinaryHeap::with_capacity(top_k + 1);
        
        for (c, _) in &centroid_dists {
            for &idx in &lists[*c] {
                let start = idx as usize * DIM;
                let vec = &vectors[start..start + DIM];
                let dist = l2_distance(query, vec);
                
                if heap.len() < top_k {
                    heap.push(Candidate { id: ids[idx as usize], distance: dist });
                } else if dist < heap.peek().unwrap().distance {
                    heap.pop();
                    heap.push(Candidate { id: ids[idx as usize], distance: dist });
                }
            }
        }
        
        let mut results: Vec<SearchResult> = heap.into_iter()
            .map(|c| SearchResult { id: c.id, distance: c.distance })
            .collect();
        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        results
    }
    
    fn search_brute_force(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let ids = self.ids.read();
        let vectors = self.vectors.read();
        let n = ids.len();
        if n == 0 {
            return Vec::new();
        }
        
        let top_k = top_k as usize;
        let mut heap: BinaryHeap<Candidate> = BinaryHeap::with_capacity(top_k + 1);
        
        for i in 0..n {
            let vec = &vectors[i * DIM..(i + 1) * DIM];
            let dist = l2_distance(query, vec);
            
            if heap.len() < top_k {
                heap.push(Candidate { id: ids[i], distance: dist });
            } else if dist < heap.peek().unwrap().distance {
                heap.pop();
                heap.push(Candidate { id: ids[i], distance: dist });
            }
        }
        
        let mut results: Vec<SearchResult> = heap.into_iter()
            .map(|c| SearchResult { id: c.id, distance: c.distance })
            .collect();
        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        results
    }
}
