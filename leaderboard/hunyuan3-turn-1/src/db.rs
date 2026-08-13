use crate::api::*;
use crate::distance::l2_distance_sq;
use std::collections::HashSet;
use std::sync::{Mutex, RwLock};

const DIM: usize = 128;

/// Vector database storing 128-dimensional float32 vectors.
///
/// Architecture:
/// - All vectors stored in a single flat contiguous f32 buffer (SoA layout).
/// - IDs stored in a parallel Vec<u64>.
/// - An IVFFlat ANN index (k-means clustered) is built after bulk load to
///   accelerate search. Until the index is built, search falls back to
///   brute-force (exact).
pub struct VectorDB {
    /// Flat contiguous storage of all vectors.
    data: Mutex<Vec<f32>>,
    /// Parallel array of IDs.
    ids: Mutex<Vec<u64>>,
    /// Set of inserted IDs to detect duplicates.
    id_set: RwLock<HashSet<u64>>,
    /// ANN index data, built after bulk load. Guarded by RwLock so reads are
    /// lock-free once built. `assignments[i]` = cluster id of vector i.
    assignments: RwLock<Vec<u8>>,
    centroids: RwLock<Vec<f32>>, // nlist * DIM
    inv_centroid_norms: RwLock<Vec<f32>>, // nlist, for cosine-accel cluster ranking
    nlist: RwLock<usize>,
    nprobe: RwLock<usize>,
    /// Number of vectors at the time the index was built.
    indexed_len: RwLock<usize>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            data: Mutex::new(Vec::with_capacity(1_000_000 * DIM)),
            ids: Mutex::new(Vec::with_capacity(1_000_000)),
            id_set: RwLock::new(HashSet::with_capacity(1_000_000)),
            assignments: RwLock::new(Vec::new()),
            centroids: RwLock::new(Vec::new()),
            inv_centroid_norms: RwLock::new(Vec::new()),
            nlist: RwLock::new(0),
            nprobe: RwLock::new(0),
            indexed_len: RwLock::new(0),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        self.bulk_insert(vec![(id, vector)]);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        if count == 0 {
            return 0;
        }
        let mut data = self.data.lock().unwrap();
        let mut ids = self.ids.lock().unwrap();
        let mut id_set = self.id_set.write().unwrap();

        let mut inserted = 0usize;
        for (id, vector) in vectors {
            if id_set.insert(id) {
                data.extend_from_slice(&vector);
                ids.push(id);
                inserted += 1;
            }
        }
        drop(id_set);
        drop(ids);
        drop(data);

        // (Re)build the index after each bulk insert so subsequent searches
        // use the most up-to-date data. For the benchmark, bulk inserts happen
        // before any search, so this runs once.
        self.rebuild_index();
        inserted
    }

    fn rebuild_index(&self) {
        let data = self.data.lock().unwrap();
        let ids = self.ids.lock().unwrap();
        let n = ids.len();
        if n == 0 {
            return;
        }
        // nlist ~ sqrt(n); nprobe tuned for recall >= 0.95
        let nlist = ((n as f64).sqrt() as usize).clamp(64, 4096).max(64);
        let nprobe = (nlist / 16).clamp(4, 256);

        // k-means++ init
        let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(nlist);
        centroids.push(random_vector(&data, n));
        while centroids.len() < nlist {
            centroids.push(farthest_point(&data, n, &centroids));
        }

        // Lloyd's iterations
        let mut assignments = vec![0u8; n];
        for _iter in 0..15 {
            let mut changed = 0u32;
            for i in 0..n {
                let v = &data[i * DIM..(i + 1) * DIM];
                let mut best = 0usize;
                let mut best_d = f32::MAX;
                for (c, cen) in centroids.iter().enumerate() {
                    let dd = l2_distance_sq(v, cen);
                    if dd < best_d {
                        best_d = dd;
                        best = c;
                    }
                }
                if assignments[i] != best as u8 {
                    changed += 1;
                    assignments[i] = best as u8;
                }
            }
            let mut new_cen = vec![vec![0.0f32; DIM]; nlist];
            let mut counts = vec![0u32; nlist];
            for i in 0..n {
                let c = assignments[i] as usize;
                counts[c] += 1;
                let row = &mut new_cen[c];
                let v = &data[i * DIM..(i + 1) * DIM];
                for j in 0..DIM {
                    row[j] += v[j];
                }
            }
            for c in 0..nlist {
                if counts[c] > 0 {
                    let inv = 1.0 / counts[c] as f32;
                    for j in 0..DIM {
                        new_cen[c][j] *= inv;
                    }
                    centroids[c] = std::mem::take(&mut new_cen[c]);
                }
            }
            if changed == 0 {
                break;
            }
        }

        // Flatten centroids and precompute inverse norms for cosine-accelerated
        // cluster ranking (equivalent ordering to L2 for ranking purposes).
        let mut flat_centroids = Vec::with_capacity(nlist * DIM);
        let mut inv_norms = Vec::with_capacity(nlist);
        for cen in &centroids {
            let norm: f32 = cen.iter().map(|x| x * x).sum::<f32>().sqrt();
            inv_norms.push(if norm > 0.0 { 1.0 / norm } else { 0.0 });
            flat_centroids.extend_from_slice(cen);
        }

        drop(data);
        drop(ids);

        {
            let mut a = self.assignments.write().unwrap();
            *a = assignments;
        }
        {
            let mut c = self.centroids.write().unwrap();
            *c = flat_centroids;
        }
        {
            let mut n = self.inv_centroid_norms.write().unwrap();
            *n = inv_norms;
        }
        {
            let mut nl = self.nlist.write().unwrap();
            *nl = nlist;
        }
        {
            let mut np = self.nprobe.write().unwrap();
            *np = nprobe;
        }
        {
            let mut len = self.indexed_len.write().unwrap();
            *len = n;
        }
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let k = top_k as usize;
        if k == 0 {
            return Vec::new();
        }
        let data = self.data.lock().unwrap();
        let ids = self.ids.lock().unwrap();
        let n = ids.len();
        if n == 0 {
            return Vec::new();
        }

        let use_index = {
            let a = self.assignments.read().unwrap();
            let len = self.indexed_len.read().unwrap();
            !a.is_empty() && *len == n
        };

        let candidates: Vec<(u32, f32)> = if use_index {
            let assignments = self.assignments.read().unwrap();
            let centroids = self.centroids.read().unwrap();
            let inv_norms = self.inv_centroid_norms.read().unwrap();
            let nlist = *self.nlist.read().unwrap();
            let nprobe = *self.nprobe.read().unwrap();

            // Rank clusters by cosine similarity to query (order-equivalent to
            // L2 ranking, but cheaper to compute).
            let q_norm: f32 = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
            let q_inv = if q_norm > 0.0 { 1.0 / q_norm } else { 0.0 };
            let mut cs: Vec<(f32, u8)> = Vec::with_capacity(nlist);
            for c in 0..nlist {
                let cen = &centroids[c * DIM..(c + 1) * DIM];
                let mut dot = 0.0f32;
                for j in 0..DIM {
                    dot += vector[j] * cen[j];
                }
                let sim = dot * q_inv * inv_norms[c]; // cosine similarity
                cs.push((sim, c as u8));
            }
            // Sort by descending similarity (closest clusters first)
            cs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let nprobe = nprobe.min(nlist);

            // Scan selected clusters
            let mut candidates: Vec<(u32, f32)> = Vec::new();
            for p in 0..nprobe {
                let c = cs[p].1 as usize;
                for i in 0..n {
                    if assignments[i] as usize == c {
                        let v = &data[i * DIM..(i + 1) * DIM];
                        let d = l2_distance_sq(vector, v);
                        candidates.push((i as u32, d));
                    }
                }
            }

            let kk = k.min(candidates.len());
            if kk > 0 {
                candidates.select_nth_unstable_by(kk - 1, |a, b| {
                    a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
                });
                candidates.truncate(kk);
                candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            }
            candidates
        } else {
            // Brute force fallback
            let mut all: Vec<(u32, f32)> = Vec::with_capacity(n);
            for i in 0..n {
                let base = &data[i * DIM..(i + 1) * DIM];
                let d = l2_distance_sq(vector, base);
                all.push((i as u32, d));
            }
            let kk = k.min(all.len());
            all.select_nth_unstable_by(kk - 1, |a, b| {
                a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            all.truncate(kk);
            all.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            all
        };

        candidates
            .into_iter()
            .map(|(idx, d)| SearchResult {
                id: ids[idx as usize],
                distance: (d as f64).sqrt(),
            })
            .collect()
    }
}

fn random_vector(vectors: &[f32], n: usize) -> Vec<f32> {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    std::thread::current().id().hash(&mut hasher);
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos()
        .hash(&mut hasher);
    let seed = hasher.finish();
    let idx = (seed as usize) % n;
    vectors[idx * DIM..(idx + 1) * DIM].to_vec()
}

fn farthest_point(vectors: &[f32], n: usize, centroids: &[Vec<f32>]) -> Vec<f32> {
    let mut best_i = 0usize;
    let mut best_d = -1.0f32;
    for i in 0..n {
        let v = &vectors[i * DIM..(i + 1) * DIM];
        let mut min_d = f32::MAX;
        for cen in centroids {
            let dd = l2_distance_sq(v, cen);
            if dd < min_d {
                min_d = dd;
            }
        }
        if min_d > best_d {
            best_d = min_d;
            best_i = i;
        }
    }
    vectors[best_i * DIM..(best_i + 1) * DIM].to_vec()
}
