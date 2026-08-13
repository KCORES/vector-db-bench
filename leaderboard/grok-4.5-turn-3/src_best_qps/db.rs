use crate::api::*;
use crate::distance::*;
use parking_lot::{Mutex, RwLock};
use rayon::prelude::*;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

const DIM: usize = 128;
const NLIST: usize = 2048;
const NPROBE: usize = 36;
const KMEANS_ITERS: usize = 15;
const KMEANS_SAMPLE: usize = 120_000;

const PQ_M: usize = 16;
const PQ_KS: usize = 256;
const PQ_DS: usize = DIM / PQ_M;
const PQ_TRAIN_ITERS: usize = 10;
const RERANK_K: usize = 160;

struct ApproxCand {
    distance: f32,
    list_idx: u32,
    local_i: u32,
    id: u64,
}

impl PartialEq for ApproxCand {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
    }
}
impl Eq for ApproxCand {}
impl PartialOrd for ApproxCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.distance.partial_cmp(&other.distance)
    }
}
impl Ord for ApproxCand {
    fn cmp(&self, other: &Self) -> Ordering {
        self.partial_cmp(other).unwrap_or(Ordering::Equal)
    }
}

struct ExactCand {
    distance: f32,
    id: u64,
}
impl PartialEq for ExactCand {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
    }
}
impl Eq for ExactCand {}
impl PartialOrd for ExactCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.distance.partial_cmp(&other.distance)
    }
}
impl Ord for ExactCand {
    fn cmp(&self, other: &Self) -> Ordering {
        self.partial_cmp(other).unwrap_or(Ordering::Equal)
    }
}

struct IvfPqIndex {
    centroids: Vec<f32>,
    nlist: usize,
    codebooks: Vec<f32>,
    list_ids: Vec<Vec<u64>>,
    list_codes: Vec<Vec<u8>>,
    list_data: Vec<Vec<f32>>,
}

pub struct VectorDB {
    ids: RwLock<Vec<u64>>,
    data: RwLock<Vec<f32>>,
    index: RwLock<Option<IvfPqIndex>>,
    build_lock: Mutex<()>,
}

impl VectorDB {
    pub fn new() -> Self {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build_global();
        Self {
            ids: RwLock::new(Vec::with_capacity(1_000_000)),
            data: RwLock::new(Vec::with_capacity(1_000_000 * DIM)),
            index: RwLock::new(None),
            build_lock: Mutex::new(()),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        debug_assert_eq!(vector.len(), DIM);
        let mut ids = self.ids.write();
        let mut data = self.data.write();
        ids.push(id);
        data.extend_from_slice(&vector);
        *self.index.write() = None;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        if count == 0 {
            return 0;
        }
        {
            let mut ids = self.ids.write();
            let mut data = self.data.write();
            ids.reserve(count);
            data.reserve(count * DIM);
            for (id, vector) in vectors {
                debug_assert_eq!(vector.len(), DIM);
                ids.push(id);
                data.extend_from_slice(&vector);
            }
        }
        *self.index.write() = None;
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        debug_assert_eq!(vector.len(), DIM);
        let top_k = top_k as usize;
        if top_k == 0 {
            return Vec::new();
        }

        self.ensure_index();

        let index_guard = self.index.read();
        let index = match index_guard.as_ref() {
            Some(idx) => idx,
            None => {
                drop(index_guard);
                return self.brute_force_search(vector, top_k);
            }
        };

        let nlist = index.nlist;
        let nprobe = NPROBE.min(nlist);

        let mut centroid_dists: Vec<(f32, usize)> = Vec::with_capacity(nlist);
        unsafe {
            let cptr = index.centroids.as_ptr();
            for i in 0..nlist {
                let c = std::slice::from_raw_parts(cptr.add(i * DIM), DIM);
                centroid_dists.push((l2_distance_sq_128(vector, c), i));
            }
        }
        centroid_dists.select_nth_unstable_by(nprobe - 1, |a, b| {
            a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal)
        });
        // Sort probed lists by distance so better candidates fill heap first
        centroid_dists[..nprobe]
            .sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));

        // PQ LUT
        let mut lut = [0.0f32; PQ_M * PQ_KS];
        unsafe {
            let cbp = index.codebooks.as_ptr();
            let qp = vector.as_ptr();
            for m in 0..PQ_M {
                let q_base = qp.add(m * PQ_DS);
                let cb_base = cbp.add(m * PQ_KS * PQ_DS);
                for k in 0..PQ_KS {
                    let cw = cb_base.add(k * PQ_DS);
                    let d0 = *q_base - *cw;
                    let d1 = *q_base.add(1) - *cw.add(1);
                    let d2 = *q_base.add(2) - *cw.add(2);
                    let d3 = *q_base.add(3) - *cw.add(3);
                    let d4 = *q_base.add(4) - *cw.add(4);
                    let d5 = *q_base.add(5) - *cw.add(5);
                    let d6 = *q_base.add(6) - *cw.add(6);
                    let d7 = *q_base.add(7) - *cw.add(7);
                    lut[m * PQ_KS + k] =
                        d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
                }
            }
        }

        let rerank_k = RERANK_K.max(top_k);
        let mut heap: BinaryHeap<ApproxCand> = BinaryHeap::with_capacity(rerank_k + 1);
        let mut threshold = f32::MAX;

        for &(_, list_idx) in &centroid_dists[..nprobe] {
            let ids = &index.list_ids[list_idx];
            let codes = &index.list_codes[list_idx];
            let n = ids.len();
            if n == 0 {
                continue;
            }

            // Prefetch first page of codes and data
            #[cfg(target_arch = "x86_64")]
            unsafe {
                use std::arch::x86_64::_mm_prefetch;
                use std::arch::x86_64::_MM_HINT_T0;
                _mm_prefetch(codes.as_ptr() as *const i8, _MM_HINT_T0);
            }

            for i in 0..n {
                #[cfg(target_arch = "x86_64")]
                if i + 8 < n {
                    unsafe {
                        use std::arch::x86_64::_mm_prefetch;
                        use std::arch::x86_64::_MM_HINT_T0;
                        _mm_prefetch(codes.as_ptr().add((i + 8) * PQ_M) as *const i8, _MM_HINT_T0);
                    }
                }

                let dist = unsafe {
                    let cp = codes.as_ptr().add(i * PQ_M);
                    let mut d = 0.0f32;
                    d += *lut.get_unchecked((*cp as usize) + 0 * PQ_KS);
                    d += *lut.get_unchecked((*cp.add(1) as usize) + 1 * PQ_KS);
                    d += *lut.get_unchecked((*cp.add(2) as usize) + 2 * PQ_KS);
                    d += *lut.get_unchecked((*cp.add(3) as usize) + 3 * PQ_KS);
                    d += *lut.get_unchecked((*cp.add(4) as usize) + 4 * PQ_KS);
                    d += *lut.get_unchecked((*cp.add(5) as usize) + 5 * PQ_KS);
                    d += *lut.get_unchecked((*cp.add(6) as usize) + 6 * PQ_KS);
                    d += *lut.get_unchecked((*cp.add(7) as usize) + 7 * PQ_KS);
                    d += *lut.get_unchecked((*cp.add(8) as usize) + 8 * PQ_KS);
                    d += *lut.get_unchecked((*cp.add(9) as usize) + 9 * PQ_KS);
                    d += *lut.get_unchecked((*cp.add(10) as usize) + 10 * PQ_KS);
                    d += *lut.get_unchecked((*cp.add(11) as usize) + 11 * PQ_KS);
                    d += *lut.get_unchecked((*cp.add(12) as usize) + 12 * PQ_KS);
                    d += *lut.get_unchecked((*cp.add(13) as usize) + 13 * PQ_KS);
                    d += *lut.get_unchecked((*cp.add(14) as usize) + 14 * PQ_KS);
                    d += *lut.get_unchecked((*cp.add(15) as usize) + 15 * PQ_KS);
                    d
                };

                if dist < threshold {
                    if heap.len() < rerank_k {
                        heap.push(ApproxCand {
                            distance: dist,
                            list_idx: list_idx as u32,
                            local_i: i as u32,
                            id: ids[i],
                        });
                        if heap.len() >= rerank_k {
                            threshold = heap.peek().unwrap().distance;
                        }
                    } else {
                        heap.pop();
                        heap.push(ApproxCand {
                            distance: dist,
                            list_idx: list_idx as u32,
                            local_i: i as u32,
                            id: ids[i],
                        });
                        threshold = heap.peek().unwrap().distance;
                    }
                }
            }
        }

        let mut exact_heap: BinaryHeap<ExactCand> = BinaryHeap::with_capacity(top_k + 1);
        for cand in heap {
            let data = &index.list_data[cand.list_idx as usize];
            let i = cand.local_i as usize;
            let v = unsafe {
                std::slice::from_raw_parts(data.as_ptr().add(i * DIM), DIM)
            };
            let dist = l2_distance_sq_128(vector, v);
            if exact_heap.len() < top_k {
                exact_heap.push(ExactCand {
                    distance: dist,
                    id: cand.id,
                });
            } else if dist < exact_heap.peek().unwrap().distance {
                exact_heap.pop();
                exact_heap.push(ExactCand {
                    distance: dist,
                    id: cand.id,
                });
            }
        }

        let mut results: Vec<SearchResult> = exact_heap
            .into_iter()
            .map(|c| SearchResult {
                id: c.id,
                distance: (c.distance as f64).sqrt(),
            })
            .collect();
        results.sort_unstable_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap_or(Ordering::Equal));
        results
    }

    fn brute_force_search(&self, vector: &[f32], top_k: usize) -> Vec<SearchResult> {
        let ids = self.ids.read();
        let data = self.data.read();
        let n = ids.len();
        if n == 0 {
            return Vec::new();
        }
        let mut heap: BinaryHeap<ExactCand> = BinaryHeap::with_capacity(top_k + 1);
        for i in 0..n {
            let v = &data[i * DIM..(i + 1) * DIM];
            let dist = l2_distance_sq_128(vector, v);
            if heap.len() < top_k {
                heap.push(ExactCand {
                    distance: dist,
                    id: ids[i],
                });
            } else if dist < heap.peek().unwrap().distance {
                heap.pop();
                heap.push(ExactCand {
                    distance: dist,
                    id: ids[i],
                });
            }
        }
        let mut results: Vec<SearchResult> = heap
            .into_iter()
            .map(|c| SearchResult {
                id: c.id,
                distance: (c.distance as f64).sqrt(),
            })
            .collect();
        results.sort_unstable_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap_or(Ordering::Equal));
        results
    }

    fn ensure_index(&self) {
        if self.index.read().is_some() {
            return;
        }
        let _guard = self.build_lock.lock();
        if self.index.read().is_some() {
            return;
        }
        let ids = self.ids.read();
        let data = self.data.read();
        let n = ids.len();
        if n < 10_000 {
            return;
        }
        let nlist = NLIST.min(n / 32).max(1);
        let index = Self::build_ivf_pq(&ids, &data, n, nlist);
        *self.index.write() = Some(index);
    }

    fn build_ivf_pq(ids: &[u64], data: &[f32], n: usize, nlist: usize) -> IvfPqIndex {
        let sample_size = KMEANS_SAMPLE.min(n);
        let mut rng = StdRng::seed_from_u64(42);
        let mut sample_indices: Vec<usize> = (0..n).collect();
        sample_indices.shuffle(&mut rng);
        sample_indices.truncate(sample_size);

        let mut centroids = vec![0.0f32; nlist * DIM];
        {
            let src = sample_indices[0];
            centroids[0..DIM].copy_from_slice(&data[src * DIM..(src + 1) * DIM]);
        }
        let mut min_dists = vec![f32::MAX; sample_size];
        for c in 1..nlist {
            let prev = &centroids[(c - 1) * DIM..c * DIM];
            for (si, &idx) in sample_indices.iter().enumerate() {
                let v = &data[idx * DIM..(idx + 1) * DIM];
                let d = l2_distance_sq_128(v, prev);
                if d < min_dists[si] {
                    min_dists[si] = d;
                }
            }
            let total: f64 = min_dists.iter().map(|&d| d as f64).sum();
            let mut target = rng.gen::<f64>() * total;
            let mut chosen = sample_size - 1;
            for (si, &d) in min_dists.iter().enumerate() {
                target -= d as f64;
                if target <= 0.0 {
                    chosen = si;
                    break;
                }
            }
            let src = sample_indices[chosen];
            centroids[c * DIM..(c + 1) * DIM]
                .copy_from_slice(&data[src * DIM..(src + 1) * DIM]);
        }

        let mut assignments = vec![0usize; sample_size];
        for _iter in 0..KMEANS_ITERS {
            assignments
                .par_iter_mut()
                .enumerate()
                .for_each(|(si, assignment)| {
                    let idx = sample_indices[si];
                    let v = &data[idx * DIM..(idx + 1) * DIM];
                    let mut best_dist = f32::MAX;
                    let mut best = 0usize;
                    for c_idx in 0..nlist {
                        let dist =
                            l2_distance_sq_128(v, &centroids[c_idx * DIM..(c_idx + 1) * DIM]);
                        if dist < best_dist {
                            best_dist = dist;
                            best = c_idx;
                        }
                    }
                    *assignment = best;
                });
            let mut counts = vec![0usize; nlist];
            let mut new_c = vec![0.0f32; nlist * DIM];
            for (si, &a) in assignments.iter().enumerate() {
                let idx = sample_indices[si];
                counts[a] += 1;
                for d in 0..DIM {
                    new_c[a * DIM + d] += data[idx * DIM + d];
                }
            }
            for c_idx in 0..nlist {
                if counts[c_idx] > 0 {
                    let inv = 1.0 / counts[c_idx] as f32;
                    for d in 0..DIM {
                        new_c[c_idx * DIM + d] *= inv;
                    }
                } else {
                    new_c[c_idx * DIM..(c_idx + 1) * DIM]
                        .copy_from_slice(&centroids[c_idx * DIM..(c_idx + 1) * DIM]);
                }
            }
            centroids = new_c;
        }

        // Parallel PQ training per subspace
        let mut codebooks = vec![0.0f32; PQ_M * PQ_KS * PQ_DS];
        let codebook_chunks: Vec<Vec<f32>> = (0..PQ_M)
            .into_par_iter()
            .map(|m| {
                let mut local_rng = StdRng::seed_from_u64(42 + m as u64);
                let mut cb = vec![0.0f32; PQ_KS * PQ_DS];
                let mut used = std::collections::HashSet::new();
                for k in 0..PQ_KS {
                    let mut pick = local_rng.gen_range(0..sample_size);
                    while !used.insert(pick) {
                        pick = local_rng.gen_range(0..sample_size);
                    }
                    let src = sample_indices[pick];
                    for d in 0..PQ_DS {
                        cb[k * PQ_DS + d] = data[src * DIM + m * PQ_DS + d];
                    }
                }
                let mut sub_assign = vec![0u8; sample_size];
                for _ in 0..PQ_TRAIN_ITERS {
                    for (si, &idx) in sample_indices.iter().enumerate() {
                        let mut best = 0usize;
                        let mut best_d = f32::MAX;
                        for k in 0..PQ_KS {
                            let mut dist = 0.0f32;
                            for d in 0..PQ_DS {
                                let diff = data[idx * DIM + m * PQ_DS + d] - cb[k * PQ_DS + d];
                                dist += diff * diff;
                            }
                            if dist < best_d {
                                best_d = dist;
                                best = k;
                            }
                        }
                        sub_assign[si] = best as u8;
                    }
                    let mut counts = [0u32; PQ_KS];
                    let mut sums = vec![0.0f32; PQ_KS * PQ_DS];
                    for (si, &idx) in sample_indices.iter().enumerate() {
                        let k = sub_assign[si] as usize;
                        counts[k] += 1;
                        for d in 0..PQ_DS {
                            sums[k * PQ_DS + d] += data[idx * DIM + m * PQ_DS + d];
                        }
                    }
                    for k in 0..PQ_KS {
                        if counts[k] > 0 {
                            let inv = 1.0 / counts[k] as f32;
                            for d in 0..PQ_DS {
                                cb[k * PQ_DS + d] = sums[k * PQ_DS + d] * inv;
                            }
                        }
                    }
                }
                cb
            })
            .collect();
        for m in 0..PQ_M {
            let off = m * PQ_KS * PQ_DS;
            codebooks[off..off + PQ_KS * PQ_DS].copy_from_slice(&codebook_chunks[m]);
        }

        let assignments_all: Vec<usize> = (0..n)
            .into_par_iter()
            .map(|i| {
                let v = &data[i * DIM..(i + 1) * DIM];
                let mut best_dist = f32::MAX;
                let mut best = 0usize;
                for c_idx in 0..nlist {
                    let dist = l2_distance_sq_128(v, &centroids[c_idx * DIM..(c_idx + 1) * DIM]);
                    if dist < best_dist {
                        best_dist = dist;
                        best = c_idx;
                    }
                }
                best
            })
            .collect();

        let codes_all: Vec<u8> = (0..n)
            .into_par_iter()
            .flat_map_iter(|i| {
                let mut codes = [0u8; PQ_M];
                for m in 0..PQ_M {
                    let mut best = 0usize;
                    let mut best_d = f32::MAX;
                    let base = m * PQ_KS * PQ_DS;
                    for k in 0..PQ_KS {
                        let mut dist = 0.0f32;
                        let off = base + k * PQ_DS;
                        for d in 0..PQ_DS {
                            let diff = data[i * DIM + m * PQ_DS + d] - codebooks[off + d];
                            dist += diff * diff;
                        }
                        if dist < best_d {
                            best_d = dist;
                            best = k;
                        }
                    }
                    codes[m] = best as u8;
                }
                codes
            })
            .collect();

        let mut counts = vec![0usize; nlist];
        for &a in &assignments_all {
            counts[a] += 1;
        }
        let mut list_ids: Vec<Vec<u64>> = counts.iter().map(|&c| Vec::with_capacity(c)).collect();
        let mut list_codes: Vec<Vec<u8>> =
            counts.iter().map(|&c| Vec::with_capacity(c * PQ_M)).collect();
        let mut list_data: Vec<Vec<f32>> =
            counts.iter().map(|&c| Vec::with_capacity(c * DIM)).collect();

        for i in 0..n {
            let list = assignments_all[i];
            list_ids[list].push(ids[i]);
            list_codes[list].extend_from_slice(&codes_all[i * PQ_M..(i + 1) * PQ_M]);
            list_data[list].extend_from_slice(&data[i * DIM..(i + 1) * DIM]);
        }

        IvfPqIndex {
            centroids,
            nlist,
            codebooks,
            list_ids,
            list_codes,
            list_data,
        }
    }
}
