use crate::api::*;
use std::sync::RwLock;

const DIM: usize = 128;
const NLIST: usize = 1024;
const NPROBE: usize = 24;
const KMEANS_ITERS: usize = 5;
const SAMPLE_SIZE: usize = 100_000;

pub struct VectorDB {
    inner: RwLock<DBInner>,
}

struct DBInner {
    ids: Vec<u64>,
    vectors: Vec<f32>,
    index: Option<IVFIndex>,
}

struct IVFIndex {
    centroids: Vec<f32>,
    bucket_offsets: Vec<u32>,
}

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Rng {
            state: if seed == 0 { 1 } else { seed },
        }
    }
    fn next(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }
    fn next_f64(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn dist_sq_avx512(a_ptr: *const f32, b_ptr: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let mut s0 = _mm512_setzero_ps();
    let mut s1 = _mm512_setzero_ps();
    let mut q = _mm512_loadu_ps(a_ptr);
    let mut v = _mm512_loadu_ps(b_ptr);
    s0 = _mm512_fmadd_ps(_mm512_sub_ps(q, v), _mm512_sub_ps(q, v), s0);
    q = _mm512_loadu_ps(a_ptr.add(16));
    v = _mm512_loadu_ps(b_ptr.add(16));
    s1 = _mm512_fmadd_ps(_mm512_sub_ps(q, v), _mm512_sub_ps(q, v), s1);
    q = _mm512_loadu_ps(a_ptr.add(32));
    v = _mm512_loadu_ps(b_ptr.add(32));
    s0 = _mm512_fmadd_ps(_mm512_sub_ps(q, v), _mm512_sub_ps(q, v), s0);
    q = _mm512_loadu_ps(a_ptr.add(48));
    v = _mm512_loadu_ps(b_ptr.add(48));
    s1 = _mm512_fmadd_ps(_mm512_sub_ps(q, v), _mm512_sub_ps(q, v), s1);
    q = _mm512_loadu_ps(a_ptr.add(64));
    v = _mm512_loadu_ps(b_ptr.add(64));
    s0 = _mm512_fmadd_ps(_mm512_sub_ps(q, v), _mm512_sub_ps(q, v), s0);
    q = _mm512_loadu_ps(a_ptr.add(80));
    v = _mm512_loadu_ps(b_ptr.add(80));
    s1 = _mm512_fmadd_ps(_mm512_sub_ps(q, v), _mm512_sub_ps(q, v), s1);
    q = _mm512_loadu_ps(a_ptr.add(96));
    v = _mm512_loadu_ps(b_ptr.add(96));
    s0 = _mm512_fmadd_ps(_mm512_sub_ps(q, v), _mm512_sub_ps(q, v), s0);
    q = _mm512_loadu_ps(a_ptr.add(112));
    v = _mm512_loadu_ps(b_ptr.add(112));
    s1 = _mm512_fmadd_ps(_mm512_sub_ps(q, v), _mm512_sub_ps(q, v), s1);
    _mm512_reduce_add_ps(_mm512_add_ps(s0, s1))
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: RwLock::new(DBInner {
                ids: Vec::with_capacity(1_100_000),
                vectors: Vec::with_capacity(1_100_000 * DIM),
                index: None,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write().unwrap();
        inner.ids.push(id);
        inner.vectors.extend(vector);
        inner.index = None;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut inner = self.inner.write().unwrap();
        inner.ids.reserve(count);
        inner.vectors.reserve(count * DIM);
        for (id, vec) in vectors {
            inner.ids.push(id);
            inner.vectors.extend(vec);
        }
        inner.index = None;
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        {
            let inner = self.inner.read().unwrap();
            if inner.index.is_some() {
                return inner.search_indexed(vector, top_k);
            }
            if inner.ids.is_empty() {
                return Vec::new();
            }
        }
        {
            let mut inner = self.inner.write().unwrap();
            if inner.index.is_none() {
                inner.build_index();
            }
        }
        let inner = self.inner.read().unwrap();
        inner.search_indexed(vector, top_k)
    }
}

impl DBInner {
    fn build_index(&mut self) {
        let n = self.ids.len();
        if n == 0 {
            return;
        }
        let nlist = NLIST.min(n);

        let sample_size = SAMPLE_SIZE.min(n);
        let mut sample_data = vec![0.0f32; sample_size * DIM];
        for i in 0..sample_size {
            let idx = i * n / sample_size;
            sample_data[i * DIM..(i + 1) * DIM]
                .copy_from_slice(&self.vectors[idx * DIM..(idx + 1) * DIM]);
        }

        let mut rng = Rng::new(42);
        let mut centroids = vec![0.0f32; nlist * DIM];

        let first = (rng.next() as usize) % sample_size;
        centroids[..DIM].copy_from_slice(&sample_data[first * DIM..(first + 1) * DIM]);

        let mut min_dists = vec![f32::MAX; sample_size];
        for c in 1..nlist {
            let c_ptr = centroids[(c - 1) * DIM..].as_ptr();
            for i in 0..sample_size {
                let d = unsafe { dist_sq_avx512(sample_data[i * DIM..].as_ptr(), c_ptr) };
                if d < min_dists[i] {
                    min_dists[i] = d;
                }
            }
            let total: f64 = min_dists.iter().map(|&d| d as f64).sum();
            if total <= 0.0 {
                let idx = (rng.next() as usize) % sample_size;
                centroids[c * DIM..(c + 1) * DIM]
                    .copy_from_slice(&sample_data[idx * DIM..(idx + 1) * DIM]);
                continue;
            }
            let mut r = rng.next_f64() * total;
            let mut chosen = sample_size - 1;
            for i in 0..sample_size {
                r -= min_dists[i] as f64;
                if r <= 0.0 {
                    chosen = i;
                    break;
                }
            }
            centroids[c * DIM..(c + 1) * DIM]
                .copy_from_slice(&sample_data[chosen * DIM..(chosen + 1) * DIM]);
        }

        for _ in 0..KMEANS_ITERS {
            let mut new_centroids = vec![0.0f32; nlist * DIM];
            let mut counts = vec![0u32; nlist];

            for i in 0..sample_size {
                let v_ptr = sample_data[i * DIM..].as_ptr();
                let mut best = 0;
                let mut best_d = f32::MAX;
                for c in 0..nlist {
                    let d = unsafe { dist_sq_avx512(v_ptr, centroids[c * DIM..].as_ptr()) };
                    if d < best_d {
                        best_d = d;
                        best = c;
                    }
                }
                for j in 0..DIM {
                    new_centroids[best * DIM + j] += sample_data[i * DIM + j];
                }
                counts[best] += 1;
            }

            for c in 0..nlist {
                if counts[c] > 0 {
                    let inv = 1.0 / counts[c] as f32;
                    for j in 0..DIM {
                        centroids[c * DIM + j] = new_centroids[c * DIM + j] * inv;
                    }
                }
            }
        }

        drop(sample_data);

        let vectors = &self.vectors;
        let mut bucket_counts = vec![0u32; nlist];
        let assignments: Vec<u32> = (0..n)
            .map(|i| {
                let v_ptr = vectors[i * DIM..].as_ptr();
                let mut best = 0u32;
                let mut best_d = f32::MAX;
                for c in 0..nlist {
                    let d = unsafe { dist_sq_avx512(v_ptr, centroids[c * DIM..].as_ptr()) };
                    if d < best_d {
                        best_d = d;
                        best = c as u32;
                    }
                }
                bucket_counts[best as usize] += 1;
                best
            })
            .collect();

        let mut bucket_offsets = vec![0u32; nlist + 1];
        for i in 0..nlist {
            bucket_offsets[i + 1] = bucket_offsets[i] + bucket_counts[i];
        }

        let mut new_vectors = vec![0.0f32; n * DIM];
        let mut new_ids = vec![0u64; n];
        let mut pos = bucket_offsets.clone();

        for i in 0..n {
            let c = assignments[i] as usize;
            let p = pos[c] as usize;
            new_vectors[p * DIM..(p + 1) * DIM].copy_from_slice(&self.vectors[i * DIM..(i + 1) * DIM]);
            new_ids[p] = self.ids[i];
            pos[c] += 1;
        }

        self.vectors = new_vectors;
        self.ids = new_ids;
        self.index = Some(IVFIndex {
            centroids,
            bucket_offsets,
        });
    }

    fn search_indexed(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let index = self.index.as_ref().unwrap();
        let nlist = index.bucket_offsets.len() - 1;
        let nprobe = NPROBE.min(nlist);
        let top_k = top_k as usize;
        if top_k == 0 {
            return Vec::new();
        }

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f") {
                return unsafe {
                    search_hot_avx512(
                        query,
                        &self.vectors,
                        &self.ids,
                        &index.centroids,
                        &index.bucket_offsets,
                        nprobe,
                        top_k,
                    )
                };
            }
        }
        search_hot_scalar(
            query,
            &self.vectors,
            &self.ids,
            &index.centroids,
            &index.bucket_offsets,
            nprobe,
            top_k,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn search_hot_avx512(
    query: &[f32],
    vectors: &[f32],
    ids: &[u64],
    centroids: &[f32],
    bucket_offsets: &[u32],
    nprobe: usize,
    top_k: usize,
) -> Vec<SearchResult> {
    let nlist = bucket_offsets.len() - 1;
    let pq = query.as_ptr();
    let pc = centroids.as_ptr();

    let mut c_dists: Vec<(f32, usize)> = (0..nlist)
        .map(|c| {
            let d = dist_sq_avx512(pq, pc.add(c * DIM));
            (d, c)
        })
        .collect();

    let probe_count = nprobe.min(nlist);
    c_dists.select_nth_unstable_by(probe_count - 1, |a, b| a.0.partial_cmp(&b.0).unwrap());

    let mut best_dists: [f32; 128] = [f32::MAX; 128];
    let mut best_ids: [u64; 128] = [0; 128];
    let mut best_len: usize = 0;
    let mut max_d: f32 = f32::MAX;
    let mut max_idx: usize = 0;

    let pv = vectors.as_ptr();
    let pids = ids.as_ptr();

    for i in 0..probe_count {
        let ci = c_dists[i].1;
        let start = bucket_offsets[ci] as usize;
        let end = bucket_offsets[ci + 1] as usize;

        for vi in start..end {
            let d = dist_sq_avx512(pq, pv.add(vi * DIM));

            if best_len < top_k {
                best_dists[best_len] = d;
                best_ids[best_len] = *pids.add(vi);
                if d > max_d || best_len == 0 {
                    max_d = d;
                    max_idx = best_len;
                }
                best_len += 1;
            } else if d < max_d {
                best_dists[max_idx] = d;
                best_ids[max_idx] = *pids.add(vi);
                max_d = best_dists[0];
                max_idx = 0;
                for j in 1..best_len {
                    if best_dists[j] > max_d {
                        max_d = best_dists[j];
                        max_idx = j;
                    }
                }
            }
        }
    }

    let mut results: Vec<SearchResult> = (0..best_len)
        .map(|i| SearchResult {
            id: best_ids[i],
            distance: best_dists[i].sqrt() as f64,
        })
        .collect();
    results.sort_unstable_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
    results
}

fn search_hot_scalar(
    query: &[f32],
    vectors: &[f32],
    ids: &[u64],
    centroids: &[f32],
    bucket_offsets: &[u32],
    nprobe: usize,
    top_k: usize,
) -> Vec<SearchResult> {
    let nlist = bucket_offsets.len() - 1;
    let mut c_dists: Vec<(f32, usize)> = (0..nlist)
        .map(|c| {
            let d = l2_distance_sq_scalar(query, &centroids[c * DIM..(c + 1) * DIM]);
            (d, c)
        })
        .collect();

    let probe_count = nprobe.min(nlist);
    c_dists.select_nth_unstable_by(probe_count - 1, |a, b| a.0.partial_cmp(&b.0).unwrap());

    let mut best_dists: [f32; 128] = [f32::MAX; 128];
    let mut best_ids: [u64; 128] = [0; 128];
    let mut best_len: usize = 0;
    let mut max_d: f32 = f32::MAX;
    let mut max_idx: usize = 0;

    for i in 0..probe_count {
        let ci = c_dists[i].1;
        let start = bucket_offsets[ci] as usize;
        let end = bucket_offsets[ci + 1] as usize;

        for vi in start..end {
            let d = l2_distance_sq_scalar(query, &vectors[vi * DIM..(vi + 1) * DIM]);

            if best_len < top_k {
                best_dists[best_len] = d;
                best_ids[best_len] = ids[vi];
                if d > max_d || best_len == 0 {
                    max_d = d;
                    max_idx = best_len;
                }
                best_len += 1;
            } else if d < max_d {
                best_dists[max_idx] = d;
                best_ids[max_idx] = ids[vi];
                max_d = best_dists[0];
                max_idx = 0;
                for j in 1..best_len {
                    if best_dists[j] > max_d {
                        max_d = best_dists[j];
                        max_idx = j;
                    }
                }
            }
        }
    }

    let mut results: Vec<SearchResult> = (0..best_len)
        .map(|i| SearchResult {
            id: best_ids[i],
            distance: best_dists[i].sqrt() as f64,
        })
        .collect();
    results.sort_unstable_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
    results
}

fn l2_distance_sq_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..a.len().min(b.len()) {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum
}
