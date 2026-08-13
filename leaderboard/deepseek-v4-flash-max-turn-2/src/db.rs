use crate::api::*;
use crate::distance::l2_distance;
use std::sync::RwLock;

/// Simple IVF (Inverted File) index for approximate nearest neighbor search.
pub struct VectorDB {
    /// All vectors stored contiguously: [v0_0, v0_1, ..., v0_127, ...]
    vectors: RwLock<Vec<f32>>,
    /// Corresponding IDs
    ids: RwLock<Vec<u64>>,
    /// Dimensionality
    dim: usize,
    // IVF index components (built lazily on first search)
    num_clusters: usize,
    /// Cluster centroids (flat array: centroids[ci*dim .. (ci+1)*dim])
    centroids: RwLock<Vec<f32>>,
    /// For each centroid, list of vector indices that belong to it
    cluster_members: RwLock<Vec<Vec<usize>>>,
    /// Whether the index has been built
    index_ready: std::sync::atomic::AtomicBool,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            vectors: RwLock::new(Vec::new()),
            ids: RwLock::new(Vec::new()),
            dim: 128,
            num_clusters: 256,
            centroids: RwLock::new(Vec::new()),
            cluster_members: RwLock::new(Vec::new()),
            index_ready: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut vectors = self.vectors.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        vectors.extend_from_slice(&vector);
        ids.push(id);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut vecs = self.vectors.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        
        let total_floats: usize = vectors.iter().map(|(_, v)| v.len()).sum();
        vecs.reserve(total_floats);
        ids.reserve(count);
        
        for (id, vector) in vectors {
            vecs.extend_from_slice(&vector);
            ids.push(id);
        }
        
        count
    }
    
    /// Build the IVF index lazily on first search
    fn ensure_index_built(&self) {
        if self.index_ready.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        
        let (n, dim, num_clusters) = {
            let ids = self.ids.read().unwrap();
            if ids.len() < 256 {
                return;
            }
            (ids.len(), self.dim, self.num_clusters)
        };
        
        // Select centroids by uniform sampling
        let cents = {
            let vectors = self.vectors.read().unwrap();
            let mut cents = Vec::with_capacity(num_clusters * dim);
            let step = n / num_clusters;
            for i in 0..num_clusters {
                let idx = (i * step) % n;
                let start = idx * dim;
                cents.extend_from_slice(&vectors[start..start + dim]);
            }
            cents
        };
        
        // Assign all vectors to nearest centroid using parallel computation
        use rayon::prelude::*;
        let assignments: Vec<usize> = {
            let vectors = self.vectors.read().unwrap();
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let start = i * dim;
                    let v = &vectors[start..start + dim];
                    let mut best_dist = f64::MAX;
                    let mut best_c = 0;
                    for c in 0..num_clusters {
                        let cs = c * dim;
                        let cv = &cents[cs..cs + dim];
                        let d = l2_distance(v, cv);
                        if d < best_dist {
                            best_dist = d;
                            best_c = c;
                        }
                    }
                    best_c
                })
                .collect()
        };
        
        // Build cluster member lists
        let mut members: Vec<Vec<usize>> = (0..num_clusters).map(|_| Vec::new()).collect();
        for (i, &cluster) in assignments.iter().enumerate() {
            members[cluster].push(i);
        }
        
        // Store the index
        *self.centroids.write().unwrap() = cents;
        *self.cluster_members.write().unwrap() = members;
        self.index_ready.store(true, std::sync::atomic::Ordering::Release);
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let n = self.ids.read().unwrap().len();
        if n == 0 {
            return Vec::new();
        }
        
        let dim = self.dim;
        let top_k = top_k as usize;
        
        // Ensure index is built
        self.ensure_index_built();
        
        // Check if index is ready
        if !self.index_ready.load(std::sync::atomic::Ordering::Acquire) {
            return self.brute_force_search(query, top_k);
        }
        
        // IVF search
        let vectors = self.vectors.read().unwrap();
        let ids = self.ids.read().unwrap();
        let centroids = self.centroids.read().unwrap();
        let cluster_members = self.cluster_members.read().unwrap();
        
        if centroids.is_empty() || cluster_members.is_empty() {
            drop((centroids, cluster_members, vectors, ids));
            return self.brute_force_search(query, top_k);
        }
        
        let num_clusters = self.num_clusters;
        
        // Compute distance to all centroids
        let mut centroid_dists: Vec<(f64, usize)> = (0..num_clusters)
            .map(|c| {
                let cs = c * dim;
                let cv = &centroids[cs..cs + dim];
                let d = l2_distance(query, cv);
                (d, c)
            })
            .collect();
        
        // Sort centroids by distance
        centroid_dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        
        // Search the nearest clusters
        let num_probe = std::cmp::min(20, num_clusters);
        
        // Collect all candidate indices
        let mut candidates = Vec::new();
        for &(_, ci) in centroid_dists.iter().take(num_probe) {
            candidates.extend_from_slice(&cluster_members[ci]);
        }
        
        use rayon::prelude::*;
        let mut results: Vec<(f64, u64)> = candidates
            .par_iter()
            .map(|&vi| {
                let start = vi * dim;
                let v = &vectors[start..start + dim];
                let d = l2_distance(query, v);
                (d, ids[vi])
            })
            .collect();
        
        // Sort and get top-k
        results.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        results.truncate(top_k);
        
        results.into_iter().map(|(dist, id)| SearchResult {
            id,
            distance: dist,
        }).collect()
    }
    
    /// Brute-force search (fallback)
    fn brute_force_search(&self, query: &[f32], top_k: usize) -> Vec<SearchResult> {
        let vectors = self.vectors.read().unwrap();
        let ids = self.ids.read().unwrap();
        let n = ids.len();
        let dim = self.dim;
        
        use rayon::prelude::*;
        
        let mut results: Vec<(f64, u64)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let start = i * dim;
                let v = &vectors[start..start + dim];
                let d = l2_distance(query, v);
                (d, ids[i])
            })
            .collect();
        
        if top_k < n {
            results.select_nth_unstable_by(top_k, |a, b| a.0.partial_cmp(&b.0).unwrap());
            results.truncate(top_k);
        }
        
        results.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        
        results.into_iter().map(|(dist, id)| SearchResult {
            id,
            distance: dist,
        }).collect()
    }
}
