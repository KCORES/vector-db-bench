use crate::api::*;
use crate::distance::l2_distance_f32;
use parking_lot::RwLock;
use rayon::{ThreadPool, ThreadPoolBuilder};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

struct IvfIndex {
    centroids: Vec<[f32; 128]>,
    lists: Vec<Vec<(u64, [f32; 128])>>,
}

pub struct VectorDB {
    vectors: RwLock<Vec<(u64, [f32; 128])>>,
    index: RwLock<Option<IvfIndex>>,
    pool: ThreadPool,
}

impl VectorDB {
    pub fn new() -> Self {
        let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        Self {
            vectors: RwLock::new(Vec::new()),
            index: RwLock::new(None),
            pool,
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut arr = [0.0f32; 128];
        let len = vector.len().min(128);
        arr[..len].copy_from_slice(&vector[..len]);
        
        self.vectors.write().push((id, arr));
        
        let mut index_guard = self.index.write();
        if let Some(ref mut index) = *index_guard {
            let mut best_dist = f32::INFINITY;
            let mut best_idx = 0;
            for (i, centroid) in index.centroids.iter().enumerate() {
                let dist = l2_distance_f32(&arr, centroid);
                if dist < best_dist {
                    best_dist = dist;
                    best_idx = i;
                }
            }
            index.lists[best_idx].push((id, arr));
        }
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        for (id, vector) in vectors {
            let mut arr = [0.0f32; 128];
            let len = vector.len().min(128);
            arr[..len].copy_from_slice(&vector[..len]);
            self.vectors.write().push((id, arr));
        }
        count
    }
    
    fn build_index_internal(&self) -> IvfIndex {
        let vecs = self.vectors.read();
        let n = vecs.len();
        if n == 0 {
            return IvfIndex {
                centroids: Vec::new(),
                lists: Vec::new(),
            };
        }
        
        let k = 1024;
        let max_iters = 1;
        let prime = 7919;
        
        let mut centroids: Vec<[f32; 128]> = (0..k).map(|i| vecs[(i * prime) % n].1).collect();
        let mut assignments: Vec<usize> = vec![0; n];
        
        for iter in 0..max_iters {
            self.pool.install(|| {
                assignments.par_iter_mut().enumerate().for_each(|(i, assign)| {
                    let vec = &vecs[i].1;
                    let mut best_dist = f32::INFINITY;
                    let mut best_idx = 0;
                    for (j, centroid) in centroids.iter().enumerate() {
                        let dist = l2_distance_f32(vec, centroid);
                        if dist < best_dist {
                            best_dist = dist;
                            best_idx = j;
                        }
                    }
                    *assign = best_idx;
                });
            });
            
            let mut new_centroids = vec![[0.0f32; 128]; k];
            let mut counts = vec![0usize; k];
            
            for (i, (_, vec)) in vecs.iter().enumerate() {
                let c = assignments[i];
                for d in 0..128 {
                    new_centroids[c][d] += vec[d];
                }
                counts[c] += 1;
            }
            
            for j in 0..k {
                if counts[j] > 0 {
                    for d in 0..128 {
                        new_centroids[j][d] /= counts[j] as f32;
                    }
                } else {
                    new_centroids[j] = vecs[((j + iter) * prime) % n].1;
                }
            }
            
            centroids = new_centroids;
        }
        
        let mut lists: Vec<Vec<(u64, [f32; 128])>> = vec![Vec::new(); k];
        for (i, &(id, vec)) in vecs.iter().enumerate() {
            let c = assignments[i];
            lists[c].push((id, vec));
        }
        
        IvfIndex { centroids, lists }
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let mut query = [0.0f32; 128];
        let len = vector.len().min(128);
        query[..len].copy_from_slice(&vector[..len]);
        
        let top_k = top_k as usize;
        if top_k == 0 {
            return Vec::new();
        }
        
        let index_guard = self.index.read();
        if index_guard.is_none() {
            drop(index_guard);
            let mut index_write = self.index.write();
            if index_write.is_none() {
                let index = self.build_index_internal();
                *index_write = Some(index);
            }
            drop(index_write);
        }
        
        let index_guard = self.index.read();
        
        if let Some(ref index) = *index_guard {
            if is_x86_feature_detected!("avx512f") {
                unsafe { self.search_avx512(&query, top_k, index) }
            } else {
                self.search_scalar(&query, top_k, index)
            }
        } else {
            drop(index_guard);
            let vecs = self.vectors.read();
            let mut heap = BinaryHeap::with_capacity(top_k + 1);
            
            for &(id, ref vec) in vecs.iter() {
                let dist = l2_distance_f32(&query, vec);
                if heap.len() < top_k {
                    heap.push(DistId(dist, id));
                } else if dist < heap.peek().unwrap().0 {
                    heap.pop();
                    heap.push(DistId(dist, id));
                }
            }
            
            let mut results: Vec<SearchResult> = heap.into_iter()
                .map(|DistId(dist, id)| SearchResult { id, distance: dist as f64 })
                .collect();
            results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
            results
        }
    }
    
    #[target_feature(enable = "avx512f")]
    unsafe fn search_avx512(&self, query: &[f32; 128], top_k: usize, index: &IvfIndex) -> Vec<SearchResult> {
        use std::arch::x86_64::*;
        
        let nprobe = 25;
        let mut centroid_dists: Vec<(f32, usize)> = Vec::with_capacity(index.centroids.len());
        
        for (i, centroid) in index.centroids.iter().enumerate() {
            let mut sum = _mm512_setzero_ps();
            for d in (0..128).step_by(16) {
                let q = _mm512_loadu_ps(query.as_ptr().add(d));
                let c = _mm512_loadu_ps(centroid.as_ptr().add(d));
                let diff = _mm512_sub_ps(q, c);
                sum = _mm512_fmadd_ps(diff, diff, sum);
            }
            let mut result = [0.0f32; 16];
            _mm512_storeu_ps(result.as_mut_ptr(), sum);
            let dist = result.iter().sum::<f32>();
            centroid_dists.push((dist, i));
        }
        centroid_dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        
        let mut heap = BinaryHeap::with_capacity(top_k + 1);
        
        for &(_, ci) in &centroid_dists[..nprobe.min(centroid_dists.len())] {
            for &(id, ref vec) in &index.lists[ci] {
                let mut sum = _mm512_setzero_ps();
                for d in (0..128).step_by(16) {
                    let q = _mm512_loadu_ps(query.as_ptr().add(d));
                    let v = _mm512_loadu_ps(vec.as_ptr().add(d));
                    let diff = _mm512_sub_ps(q, v);
                    sum = _mm512_fmadd_ps(diff, diff, sum);
                }
                let mut result = [0.0f32; 16];
                _mm512_storeu_ps(result.as_mut_ptr(), sum);
                let dist = result.iter().sum::<f32>();
                
                if heap.len() < top_k {
                    heap.push(DistId(dist, id));
                } else if dist < heap.peek().unwrap().0 {
                    heap.pop();
                    heap.push(DistId(dist, id));
                }
            }
        }
        
        let mut results: Vec<SearchResult> = heap.into_iter()
            .map(|DistId(dist, id)| SearchResult { id, distance: dist as f64 })
            .collect();
        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        results
    }
    
    fn search_scalar(&self, query: &[f32; 128], top_k: usize, index: &IvfIndex) -> Vec<SearchResult> {
        let nprobe = 25;
        
        let mut centroid_dists: Vec<(f32, usize)> = index.centroids.iter().enumerate()
            .map(|(i, c)| (l2_distance_f32(query, c), i))
            .collect();
        centroid_dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        
        let mut heap = BinaryHeap::with_capacity(top_k + 1);
        
        for &(_, ci) in &centroid_dists[..nprobe.min(centroid_dists.len())] {
            for &(id, ref vec) in &index.lists[ci] {
                let dist = l2_distance_f32(query, vec);
                if heap.len() < top_k {
                    heap.push(DistId(dist, id));
                } else if dist < heap.peek().unwrap().0 {
                    heap.pop();
                    heap.push(DistId(dist, id));
                }
            }
        }
        
        let mut results: Vec<SearchResult> = heap.into_iter()
            .map(|DistId(dist, id)| SearchResult { id, distance: dist as f64 })
            .collect();
        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        results
    }
}

#[derive(Debug, Clone, Copy)]
struct DistId(f32, u64);

impl PartialEq for DistId {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0 && self.1 == other.1
    }
}

impl Eq for DistId {}

impl PartialOrd for DistId {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DistId {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.partial_cmp(&other.0).unwrap_or(Ordering::Equal)
            .then_with(|| self.1.cmp(&other.1))
    }
}
