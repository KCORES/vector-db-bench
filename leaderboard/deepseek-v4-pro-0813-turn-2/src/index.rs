use crate::api::SearchResult;
use crate::db::Candidate;
use crate::distance;
use rayon::prelude::*;
use std::collections::BinaryHeap;

const DIM: usize = 128;
const NLIST: usize = 1024;
const PROBE: usize = 22;
const MAX_ITER: usize = 8;
const SAMPLE_SIZE: usize = 100_000;
const SMALL_TOPK: usize = 64;

struct IVFList {
    vectors: Vec<f32>,
    ids: Vec<u64>,
}

pub struct IVFIndex {
    centroids: Vec<f32>,
    lists: Vec<IVFList>,
    nlist: usize,
}

struct TopK {
    k: usize,
    // Sorted in descending candidate order: the worst (farthest) is at index 0.
    vals: Vec<Candidate>,
}

impl TopK {
    fn new(k: usize) -> Self {
        TopK {
            k,
            vals: Vec::with_capacity(k),
        }
    }

    #[inline]
    fn push(&mut self, c: Candidate) {
        if self.vals.len() < self.k {
            self.vals.push(c);
            let mut i = self.vals.len() - 1;
            while i > 0 && self.vals[i - 1] < self.vals[i] {
                self.vals.swap(i - 1, i);
                i -= 1;
            }
        } else if c < self.vals[0] {
            self.vals[0] = c;
            let mut i = 0;
            while i + 1 < self.k && self.vals[i] < self.vals[i + 1] {
                self.vals.swap(i, i + 1);
                i += 1;
            }
        }
    }

    fn into_results(self) -> Vec<SearchResult> {
        self.vals
            .into_iter()
            .rev()
            .map(|c| SearchResult {
                id: c.id,
                distance: (c.dist as f64).sqrt(),
            })
            .collect()
    }
}

impl IVFIndex {
    pub fn build(data: &[f32], ids: &[u64], n: usize) -> Self {
        let nlist = NLIST.min(n);
        if nlist == 0 {
            return IVFIndex {
                centroids: Vec::new(),
                lists: Vec::new(),
                nlist: 0,
            };
        }

        let nearest = choose_nearest();
        let mut rng = XorShift64::new(0x9E37_79B9_7F4A_7C15);
        let sample_size = SAMPLE_SIZE.min(n);
        let sample_indices: Vec<usize> = (0..sample_size)
            .map(|_| (rng.next() % n as u64) as usize)
            .collect();

        let mut centroids = vec![0.0f32; nlist * DIM];
        for c in 0..nlist {
            let idx = sample_indices[(rng.next() as usize) % sample_size];
            let src = &data[idx * DIM..idx * DIM + DIM];
            centroids[c * DIM..c * DIM + DIM].copy_from_slice(src);
        }

        for _ in 0..MAX_ITER {
            let (sums, counts) =
                assign_and_accumulate(data, &sample_indices, &centroids, nlist, nearest);
            let mut changed = 0u32;

            for c in 0..nlist {
                if counts[c] > 0 {
                    let inv = 1.0 / counts[c] as f32;
                    for d in 0..DIM {
                        let new = sums[c * DIM + d] * inv;
                        if new.to_bits() != centroids[c * DIM + d].to_bits() {
                            changed += 1;
                        }
                        centroids[c * DIM + d] = new;
                    }
                } else {
                    let idx = sample_indices[(rng.next() as usize) % sample_size];
                    let src = &data[idx * DIM..idx * DIM + DIM];
                    centroids[c * DIM..c * DIM + DIM].copy_from_slice(src);
                    changed += 1;
                }
            }

            if changed == 0 {
                break;
            }
        }

        let assignments = assign_all(data, n, &centroids, nlist, nearest);

        let mut list_counts = vec![0usize; nlist];
        for &cid in &assignments {
            list_counts[cid as usize] += 1;
        }

        let mut lists: Vec<IVFList> = list_counts
            .iter()
            .map(|&c| IVFList {
                vectors: Vec::with_capacity(c * DIM),
                ids: Vec::with_capacity(c),
            })
            .collect();

        for (i, &cid) in assignments.iter().enumerate() {
            let list = &mut lists[cid as usize];
            list.vectors.extend_from_slice(&data[i * DIM..i * DIM + DIM]);
            list.ids.push(ids[i]);
        }

        IVFIndex {
            centroids,
            lists,
            nlist,
        }
    }

    pub fn search(&self, query: &[f32], top_k: usize) -> Vec<SearchResult> {
        if top_k == 0 || self.nlist == 0 {
            return Vec::new();
        }

        let dist_fn = choose_distance();
        let query_ptr = query.as_ptr();

        let mut centroid_dists: Vec<(f32, usize)> = Vec::with_capacity(self.nlist);
        for c in 0..self.nlist {
            let d = unsafe { dist_fn(query_ptr, self.centroids.as_ptr().add(c * DIM)) };
            centroid_dists.push((d, c));
        }
        centroid_dists.sort_by(|a, b| a.0.total_cmp(&b.0));

        let probe = PROBE.min(self.nlist);

        if top_k <= SMALL_TOPK {
            let mut top = TopK::new(top_k);
            for &(_, cid) in centroid_dists[..probe].iter() {
                let list = &self.lists[cid];
                let vectors = list.vectors.as_ptr();
                for j in 0..list.ids.len() {
                    let d = unsafe { dist_fn(query_ptr, vectors.add(j * DIM)) };
                    top.push(Candidate {
                        dist: d,
                        id: list.ids[j],
                    });
                }
            }
            return top.into_results();
        }

        let mut heap = BinaryHeap::with_capacity(top_k + 1);
        for &(_, cid) in centroid_dists[..probe].iter() {
            let list = &self.lists[cid];
            let vectors = list.vectors.as_ptr();
            for j in 0..list.ids.len() {
                let d = unsafe { dist_fn(query_ptr, vectors.add(j * DIM)) };
                let cand = Candidate {
                    dist: d,
                    id: list.ids[j],
                };
                if heap.len() < top_k {
                    heap.push(cand);
                } else if cand < *heap.peek().unwrap() {
                    heap.pop();
                    heap.push(cand);
                }
            }
        }

        heap.into_sorted_vec()
            .into_iter()
            .map(|c| SearchResult {
                id: c.id,
                distance: (c.dist as f64).sqrt(),
            })
            .collect()
    }
}

fn assign_and_accumulate(
    data: &[f32],
    indices: &[usize],
    centroids: &[f32],
    nlist: usize,
    nearest: unsafe fn(*const f32, *const f32, usize) -> usize,
) -> (Vec<f32>, Vec<u32>) {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(4);
    let chunk_size = (indices.len() / threads).max(1024);

    indices
        .par_chunks(chunk_size)
        .map(|chunk| {
            let mut sums = vec![0.0f32; nlist * DIM];
            let mut counts = vec![0u32; nlist];
            let data_ptr = data.as_ptr();
            let centroids_ptr = centroids.as_ptr();

            for &idx in chunk {
                unsafe {
                    let v = data_ptr.add(idx * DIM);
                    let cid = nearest(v, centroids_ptr, nlist);
                    counts[cid] += 1;
                    let base = cid * DIM;
                    for d in 0..DIM {
                        sums[base + d] += *v.add(d);
                    }
                }
            }

            (sums, counts)
        })
        .reduce(
            || (vec![0.0f32; nlist * DIM], vec![0u32; nlist]),
            |(mut asum, mut acount), (bsum, bcount)| {
                for c in 0..nlist {
                    acount[c] += bcount[c];
                }
                for d in 0..nlist * DIM {
                    asum[d] += bsum[d];
                }
                (asum, acount)
            },
        )
}

fn assign_all(
    data: &[f32],
    n: usize,
    centroids: &[f32],
    nlist: usize,
    nearest: unsafe fn(*const f32, *const f32, usize) -> usize,
) -> Vec<u32> {
    let mut assignments = vec![0u32; n];
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(4);
    let chunk_size = (n / threads).max(4096);

    assignments
        .par_chunks_mut(chunk_size)
        .enumerate()
        .for_each(|(chunk_idx, out)| {
            let start = chunk_idx * chunk_size;
            let data_ptr = data.as_ptr();
            let centroids_ptr = centroids.as_ptr();

            for j in 0..out.len() {
                let i = start + j;
                unsafe {
                    let v = data_ptr.add(i * DIM);
                    out[j] = nearest(v, centroids_ptr, nlist) as u32;
                }
            }
        });

    assignments
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn nearest_centroid_avx512(
    v: *const f32,
    centroids: *const f32,
    nlist: usize,
) -> usize {
    use std::arch::x86_64::*;

    let mut best_idx = 0usize;
    let mut best = f32::INFINITY;

    for c in 0..nlist {
        let mut sum = _mm512_setzero_ps();
        let mut j = 0;
        while j < DIM {
            let va = _mm512_loadu_ps(v.add(j));
            let vb = _mm512_loadu_ps(centroids.add(c * DIM + j));
            let diff = _mm512_sub_ps(va, vb);
            sum = _mm512_fmadd_ps(diff, diff, sum);
            j += 16;
        }
        let d = _mm512_reduce_add_ps(sum);
        if d < best {
            best = d;
            best_idx = c;
        }
    }

    best_idx
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn nearest_centroid_avx2(
    v: *const f32,
    centroids: *const f32,
    nlist: usize,
) -> usize {
    use std::arch::x86_64::*;

    let mut best_idx = 0usize;
    let mut best = f32::INFINITY;

    for c in 0..nlist {
        let mut sum = _mm256_setzero_ps();
        let mut j = 0;
        while j < DIM {
            let va = _mm256_loadu_ps(v.add(j));
            let vb = _mm256_loadu_ps(centroids.add(c * DIM + j));
            let diff = _mm256_sub_ps(va, vb);
            sum = _mm256_fmadd_ps(diff, diff, sum);
            j += 8;
        }

        let low = _mm256_castps256_ps128(sum);
        let high = _mm256_extractf128_ps(sum, 1);
        let s = _mm_add_ps(low, high);
        let shuf = _mm_movehl_ps(s, s);
        let s2 = _mm_add_ps(s, shuf);
        let shuf2 = _mm_shuffle_ps(s2, s2, 0x55);
        let s3 = _mm_add_ss(s2, shuf2);
        let d = _mm_cvtss_f32(s3);

        if d < best {
            best = d;
            best_idx = c;
        }
    }

    best_idx
}

unsafe fn nearest_centroid_scalar(
    v: *const f32,
    centroids: *const f32,
    nlist: usize,
) -> usize {
    let mut best_idx = 0usize;
    let mut best = f32::INFINITY;

    for c in 0..nlist {
        let mut sum = 0.0f32;
        for j in 0..DIM {
            let diff = *v.add(j) - *centroids.add(c * DIM + j);
            sum += diff * diff;
        }
        if sum < best {
            best = sum;
            best_idx = c;
        }
    }

    best_idx
}

fn choose_nearest() -> unsafe fn(*const f32, *const f32, usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return nearest_centroid_avx512;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return nearest_centroid_avx2;
        }
    }
    nearest_centroid_scalar
}

unsafe fn squared_l2_scalar_wrapper(a: *const f32, b: *const f32) -> f32 {
    distance::squared_l2_scalar(a, b)
}

fn choose_distance() -> unsafe fn(*const f32, *const f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return distance::squared_l2_avx512;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return distance::squared_l2_avx2;
        }
    }
    squared_l2_scalar_wrapper
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        XorShift64(seed)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}
