use crate::api::*;
use std::sync::RwLock;
use rayon::prelude::*;

pub struct VectorDB {
    ids: RwLock<Vec<u64>>,
    vectors: RwLock<Vec<f32>>,
}

struct TempSearchResult {
    id: u64,
    distance_sq: f32,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            ids: RwLock::new(Vec::new()),
            vectors: RwLock::new(Vec::new()),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut ids = self.ids.write().unwrap();
        let mut vectors = self.vectors.write().unwrap();
        ids.push(id);
        vectors.extend(vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut ids = self.ids.write().unwrap();
        let mut vec_data = self.vectors.write().unwrap();
        let len = vectors.len();
        
        ids.reserve(len);
        vec_data.reserve(len * 128);
        
        for (id, v) in vectors {
            ids.push(id);
            vec_data.extend(v);
        }
        len
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        use crate::distance::l2_distance_avx512_squared;
        
        let ids = self.ids.read().unwrap();
        let vectors = self.vectors.read().unwrap();
        
        let top_k_len = top_k as usize;
        let num_vectors = ids.len();
        
        if num_vectors == 0 {
            return Vec::new();
        }

        // Compare squared distances first to avoid sqrt overhead!
        let best_results = (0..num_vectors)
            .into_par_iter()
            .fold(
                || Vec::with_capacity(top_k_len + 1),
                |mut local_best: Vec<TempSearchResult>, idx| {
                    let start = idx * 128;
                    let end = start + 128;
                    let v = &vectors[start..end];
                    
                    let dist_sq = unsafe { l2_distance_avx512_squared(vector, v) };
                    let id = ids[idx];
                    
                    if local_best.len() < top_k_len {
                        let pos = local_best.binary_search_by(|probe| probe.distance_sq.partial_cmp(&dist_sq).unwrap());
                        let insert_idx = match pos {
                            Ok(i) => i,
                            Err(i) => i,
                        };
                        local_best.insert(insert_idx, TempSearchResult { id, distance_sq: dist_sq });
                    } else if dist_sq < local_best[top_k_len - 1].distance_sq {
                        let pos = local_best.binary_search_by(|probe| probe.distance_sq.partial_cmp(&dist_sq).unwrap());
                        let insert_idx = match pos {
                            Ok(i) => i,
                            Err(i) => i,
                        };
                        local_best.insert(insert_idx, TempSearchResult { id, distance_sq: dist_sq });
                        local_best.pop();
                    }
                    local_best
                }
            ).reduce(
                || Vec::new(),
                |mut a, b| {
                    if a.is_empty() { return b; }
                    if b.is_empty() { return a; }
                    let mut merged = Vec::with_capacity(top_k_len);
                    let mut i = 0;
                    let mut j = 0;
                    while merged.len() < top_k_len && (i < a.len() || j < b.len()) {
                        if i < a.len() && j < b.len() {
                            if a[i].distance_sq <= b[j].distance_sq {
                                merged.push(TempSearchResult { id: a[i].id, distance_sq: a[i].distance_sq });
                                i += 1;
                            } else {
                                merged.push(TempSearchResult { id: b[j].id, distance_sq: b[j].distance_sq });
                                j += 1;
                            }
                        } else if i < a.len() {
                            merged.push(TempSearchResult { id: a[i].id, distance_sq: a[i].distance_sq });
                            i += 1;
                        } else {
                            merged.push(TempSearchResult { id: b[j].id, distance_sq: b[j].distance_sq });
                            j += 1;
                        }
                    }
                    merged
                }
            );

        // Convert the squared results back to actual L2 distance via sqrt
        best_results.into_iter().map(|item| {
            SearchResult {
                id: item.id,
                distance: (item.distance_sq as f64).sqrt(),
            }
        }).collect()
    }
}
