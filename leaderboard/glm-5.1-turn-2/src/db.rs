use crate::api::*;
use crate::distance::l2_distance_sq;
use parking_lot::RwLock;
use rayon::prelude::*;
use std::arch::x86_64::*;
use std::cmp::Ordering;

const DIM: usize = 128;
const NLIST: usize = 256;
const NPROBE: usize = 10;
const KMEANS_ITERS: usize = 20;
const RERANK_COUNT: usize = 200;

struct Storage {
    ids: Vec<u64>,
    vectors: Vec<f32>,
}

struct IVFIndex {
    centroids: Vec<f32>,
    offsets: Vec<usize>,
    ids: Vec<u64>,
    vectors: Vec<f32>,
    qvecs: Vec<i8>,
    q_scale: f32,
}

pub struct VectorDB {
    data: RwLock<Storage>,
    index: RwLock<Option<IVFIndex>>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            data: RwLock::new(Storage {
                ids: Vec::with_capacity(1_100_000),
                vectors: Vec::with_capacity(DIM * 1_100_000),
            }),
            index: RwLock::new(None),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        {
            let mut g = self.data.write();
            g.ids.push(id);
            g.vectors.extend_from_slice(&vector);
        }
        *self.index.write() = None;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let n = vectors.len();
        {
            let mut g = self.data.write();
            g.ids.reserve(n);
            g.vectors.reserve(n * DIM);
            for (id, v) in vectors {
                g.ids.push(id);
                g.vectors.extend_from_slice(&v);
            }
        }
        *self.index.write() = None;
        n
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        {
            let ig = self.index.read();
            if let Some(ref idx) = *ig {
                if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
                    return unsafe { Self::search_avx512(query, top_k, idx) };
                } else {
                    return Self::search_scalar(query, top_k, idx);
                }
            }
        }

        {
            let mut ig = self.index.write();
            if ig.is_none() {
                let dg = self.data.read();
                let n = dg.ids.len();
                if n == 0 {
                    return Vec::new();
                }
                *ig = Some(Self::build_ivf(&dg.ids, &dg.vectors));
            }
        }

        let ig = self.index.read();
        let idx = ig.as_ref().unwrap();
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            unsafe { Self::search_avx512(query, top_k, idx) }
        } else {
            Self::search_scalar(query, top_k, idx)
        }
    }

    fn build_ivf(ids: &[u64], vectors: &[f32]) -> IVFIndex {
        let n = ids.len();
        let nlist = NLIST.min(n);

        let mut max_abs = 0.0f32;
        for &v in vectors.iter() {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let q_scale = if max_abs > 0.0 { 127.0 / max_abs } else { 1.0 };

        let mut qvecs = vec![0i8; n * DIM];
        for i in 0..n {
            for d in 0..DIM {
                let val = vectors[i * DIM + d] * q_scale;
                qvecs[i * DIM + d] = val.round().clamp(-127.0, 127.0) as i8;
            }
        }

        let mut centroids = vec![0.0f32; nlist * DIM];
        let mut rng = Lcg::new(12345);
        for c in 0..nlist {
            let idx = rng.next() % n;
            centroids[c * DIM..(c + 1) * DIM]
                .copy_from_slice(&vectors[idx * DIM..(idx + 1) * DIM]);
        }

        let mut assignments = vec![0usize; n];
        for _ in 0..KMEANS_ITERS {
            let centroids_ref = &centroids;
            assignments.par_iter_mut().enumerate().for_each(|(i, asgn)| {
                let v = &vectors[i * DIM..(i + 1) * DIM];
                let mut best_dist = f32::MAX;
                let mut best_c = 0usize;
                for c in 0..nlist {
                    let d = l2_distance_sq(v, &centroids_ref[c * DIM..(c + 1) * DIM]);
                    if d < best_dist {
                        best_dist = d;
                        best_c = c;
                    }
                }
                *asgn = best_c;
            });

            centroids.fill(0.0);
            let mut counts = vec![0u32; nlist];
            for i in 0..n {
                let c = assignments[i];
                counts[c] += 1;
                for d in 0..DIM {
                    centroids[c * DIM + d] += vectors[i * DIM + d];
                }
            }
            for c in 0..nlist {
                if counts[c] > 0 {
                    let inv = 1.0f32 / counts[c] as f32;
                    for d in 0..DIM {
                        centroids[c * DIM + d] *= inv;
                    }
                }
            }
        }

        let mut sizes = vec![0usize; nlist];
        for &c in &assignments {
            sizes[c] += 1;
        }
        let mut offsets = vec![0usize; nlist + 1];
        for i in 0..nlist {
            offsets[i + 1] = offsets[i] + sizes[i];
        }
        let mut sorted_ids = vec![0u64; n];
        let mut sorted_vecs = vec![0.0f32; n * DIM];
        let mut sorted_qvecs = vec![0i8; n * DIM];
        let mut pos = offsets.clone();

        for i in 0..n {
            let c = assignments[i];
            let p = pos[c];
            sorted_ids[p] = ids[i];
            sorted_vecs[p * DIM..(p + 1) * DIM]
                .copy_from_slice(&vectors[i * DIM..(i + 1) * DIM]);
            sorted_qvecs[p * DIM..(p + 1) * DIM]
                .copy_from_slice(&qvecs[i * DIM..(i + 1) * DIM]);
            pos[c] += 1;
        }

        IVFIndex {
            centroids,
            offsets,
            ids: sorted_ids,
            vectors: sorted_vecs,
            qvecs: sorted_qvecs,
            q_scale,
        }
    }

    #[target_feature(enable = "avx512f")]
    #[target_feature(enable = "avx512bw")]
    unsafe fn search_avx512(query: &[f32], top_k: u32, index: &IVFIndex) -> Vec<SearchResult> {
        let k = top_k as usize;
        let nlist = index.offsets.len() - 1;
        let nprobe = NPROBE.min(nlist);

        let mut q_query = [0i8; DIM];
        for d in 0..DIM {
            let val = query[d] * index.q_scale;
            q_query[d] = val.round().clamp(-127.0, 127.0) as i8;
        }

        let mut cdists: Vec<(usize, f32)> = (0..nlist)
            .map(|c| {
                let b_ptr = index.centroids.as_ptr().add(c * DIM);
                (c, dist_sq_f32_avx512(query.as_ptr(), b_ptr))
            })
            .collect();
        if nprobe < nlist {
            cdists.select_nth_unstable_by(nprobe - 1, |a, b| {
                a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal)
            });
        }

        let rerank = RERANK_COUNT;
        let mut cand_dists: Vec<i32> = Vec::with_capacity(rerank);
        let mut cand_idx: Vec<usize> = Vec::with_capacity(rerank);
        let mut cand_len: usize = 0;

        for i in 0..nprobe {
            let c = cdists[i].0;
            let start = index.offsets[c];
            let end = index.offsets[c + 1];
            for j in start..end {
                let b_ptr = index.qvecs.as_ptr().add(j * DIM);
                let d = q_dist_sq_avx512(&q_query, b_ptr);
                if cand_len < rerank {
                    cand_dists.push(d);
                    cand_idx.push(j);
                    cand_len += 1;
                    if cand_len == rerank {
                        for h in (0..rerank / 2).rev() {
                            sift_down_i32(&mut cand_dists, &mut cand_idx, h);
                        }
                    }
                } else if d < cand_dists[0] {
                    cand_dists[0] = d;
                    cand_idx[0] = j;
                    sift_down_i32(&mut cand_dists, &mut cand_idx, 0);
                }
            }
        }

        let mut top_dists: [f32; 16] = [f32::MAX; 16];
        let mut top_ids: [u64; 16] = [0; 16];
        let mut top_len: usize = 0;

        for i in 0..cand_len {
            let j = cand_idx[i];
            let b_ptr = index.vectors.as_ptr().add(j * DIM);
            let d = dist_sq_f32_avx512(query.as_ptr(), b_ptr);
            let id = *index.ids.get_unchecked(j);
            if top_len < k {
                top_dists[top_len] = d;
                top_ids[top_len] = id;
                top_len += 1;
                if top_len == k {
                    build_max_heap_f32(&mut top_dists[..k], &mut top_ids[..k]);
                }
            } else if d < top_dists[0] {
                top_dists[0] = d;
                top_ids[0] = id;
                sift_down_f32(&mut top_dists[..k], &mut top_ids[..k], 0);
            }
        }

        let mut results = Vec::with_capacity(top_len);
        for i in 0..top_len {
            results.push(SearchResult {
                id: top_ids[i],
                distance: (top_dists[i] as f64).sqrt(),
            });
        }
        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap_or(Ordering::Equal));
        results
    }

    fn search_scalar(query: &[f32], top_k: u32, index: &IVFIndex) -> Vec<SearchResult> {
        let k = top_k as usize;
        let nlist = index.offsets.len() - 1;
        let nprobe = NPROBE.min(nlist);

        let mut cdists: Vec<(usize, f32)> = (0..nlist)
            .map(|c| (c, l2_distance_sq(query, &index.centroids[c * DIM..(c + 1) * DIM])))
            .collect();
        if nprobe < nlist {
            cdists.select_nth_unstable_by(nprobe - 1, |a, b| {
                a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal)
            });
        }

        let mut results: Vec<(u64, f32)> = Vec::new();
        for i in 0..nprobe {
            let c = cdists[i].0;
            let start = index.offsets[c];
            let end = index.offsets[c + 1];
            for j in start..end {
                let d = l2_distance_sq(query, &index.vectors[j * DIM..(j + 1) * DIM]);
                results.push((index.ids[j], d));
            }
        }

        let k = k.min(results.len());
        if k == 0 {
            return Vec::new();
        }
        if k < results.len() {
            results.select_nth_unstable_by(k - 1, |a, b| {
                a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal)
            });
            results.truncate(k);
        }
        results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));

        results
            .into_iter()
            .map(|(id, dsq)| SearchResult {
                id,
                distance: (dsq as f64).sqrt(),
            })
            .collect()
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn dist_sq_f32_avx512(a_ptr: *const f32, b_ptr: *const f32) -> f32 {
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    let mut i = 0;

    while i + 32 <= DIM {
        let a0 = _mm512_loadu_ps(a_ptr.add(i));
        let a1 = _mm512_loadu_ps(a_ptr.add(i + 16));
        let b0 = _mm512_loadu_ps(b_ptr.add(i));
        let b1 = _mm512_loadu_ps(b_ptr.add(i + 16));
        let d0 = _mm512_sub_ps(a0, b0);
        let d1 = _mm512_sub_ps(a1, b1);
        sum0 = _mm512_fmadd_ps(d0, d0, sum0);
        sum1 = _mm512_fmadd_ps(d1, d1, sum1);
        i += 32;
    }
    sum0 = _mm512_add_ps(sum0, sum1);

    while i + 16 <= DIM {
        let av = _mm512_loadu_ps(a_ptr.add(i));
        let bv = _mm512_loadu_ps(b_ptr.add(i));
        let d = _mm512_sub_ps(av, bv);
        sum0 = _mm512_fmadd_ps(d, d, sum0);
        i += 16;
    }

    let mut result = _mm512_reduce_add_ps(sum0);
    while i < DIM {
        let d = *a_ptr.add(i) - *b_ptr.add(i);
        result += d * d;
        i += 1;
    }
    result
}

#[target_feature(enable = "avx512f")]
#[target_feature(enable = "avx512bw")]
#[inline]
unsafe fn q_dist_sq_avx512(a: &[i8; DIM], b_ptr: *const i8) -> i32 {
    let mut sum = _mm512_setzero_si512();
    let pa = a.as_ptr();

    for i in (0..DIM).step_by(32) {
        let av = _mm256_loadu_si256(pa.add(i) as *const __m256i);
        let bv = _mm256_loadu_si256(b_ptr.add(i) as *const __m256i);
        let a16 = _mm512_cvtepi8_epi16(av);
        let b16 = _mm512_cvtepi8_epi16(bv);
        let diff = _mm512_sub_epi16(a16, b16);
        let sq = _mm512_madd_epi16(diff, diff);
        sum = _mm512_add_epi32(sum, sq);
    }

    _mm512_reduce_add_epi32(sum)
}

fn sift_down_i32(dists: &mut [i32], idx: &mut [usize], mut i: usize) {
    let n = dists.len();
    loop {
        let left = 2 * i + 1;
        let right = 2 * i + 2;
        let mut largest = i;
        if left < n && dists[left] > dists[largest] {
            largest = left;
        }
        if right < n && dists[right] > dists[largest] {
            largest = right;
        }
        if largest == i {
            break;
        }
        dists.swap(i, largest);
        idx.swap(i, largest);
        i = largest;
    }
}

fn build_max_heap_f32(dists: &mut [f32], ids: &mut [u64]) {
    let n = dists.len();
    for i in (0..n / 2).rev() {
        sift_down_f32(dists, ids, i);
    }
}

fn sift_down_f32(dists: &mut [f32], ids: &mut [u64], mut i: usize) {
    let n = dists.len();
    loop {
        let left = 2 * i + 1;
        let right = 2 * i + 2;
        let mut largest = i;
        if left < n && dists[left] > dists[largest] {
            largest = left;
        }
        if right < n && dists[right] > dists[largest] {
            largest = right;
        }
        if largest == i {
            break;
        }
        dists.swap(i, largest);
        ids.swap(i, largest);
        i = largest;
    }
}

struct Lcg {
    state: u64,
}

impl Lcg {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    fn next(&mut self) -> usize {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.state >> 33) as usize
    }
}
