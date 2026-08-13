use crate::api::*;
use crate::distance::{l2_sq, l2_sq_avx512_128, l2_sq_avx512_128_x4};
use parking_lot::RwLock;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

const DIM: usize = 128;

struct IvfList {
    ids: Vec<u64>,
    data: Vec<f32>,
}

impl IvfList {
    fn new() -> Self { Self { ids: Vec::new(), data: Vec::new() } }
    fn push(&mut self, id: u64, v: &[f32]) {
        self.ids.push(id);
        self.data.extend_from_slice(v);
    }
    fn len(&self) -> usize { self.ids.len() }
}

struct Index {
    centroids: Vec<f32>,
    nlist: usize,
    lists: Vec<IvfList>,
}

pub struct VectorDB {
    staging_ids: RwLock<Vec<u64>>,
    staging_data: RwLock<Vec<f32>>,
    index: RwLock<Option<Index>>,
    built: AtomicBool,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            staging_ids: RwLock::new(Vec::with_capacity(1_000_000)),
            staging_data: RwLock::new(Vec::with_capacity(1_000_000 * DIM)),
            index: RwLock::new(None),
            built: AtomicBool::new(false),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        self.built.store(false, Ordering::Relaxed);
        let mut ids = self.staging_ids.write();
        let mut data = self.staging_data.write();
        ids.push(id);
        data.extend_from_slice(&vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        self.built.store(false, Ordering::Relaxed);
        let mut ids = self.staging_ids.write();
        let mut data = self.staging_data.write();
        let n = vectors.len();
        ids.reserve(n);
        data.reserve(n * DIM);
        for (id, v) in vectors {
            ids.push(id);
            data.extend_from_slice(&v);
        }
        n
    }

    fn ensure_built(&self) {
        if self.built.load(Ordering::Acquire) { return; }
        let mut index_guard = self.index.write();
        if self.built.load(Ordering::Acquire) { return; }
        let ids = self.staging_ids.read();
        let data = self.staging_data.read();
        let n = ids.len();
        if n == 0 {
            *index_guard = Some(Index { centroids: Vec::new(), nlist: 0, lists: Vec::new() });
            self.built.store(true, Ordering::Release);
            return;
        }

        let nlist = if n >= 500_000 {
            4096
        } else if n >= 50_000 {
            ((n as f64 / 64.0).sqrt() as usize).max(64).next_power_of_two().min(2048)
        } else if n >= 2000 {
            64
        } else {
            1
        };

        let centroids = if nlist == 1 {
            vec![0f32; DIM]
        } else {
            train_kmeans(&data, n, nlist, 15)
        };

        let assignments: Vec<u32> = (0..n)
            .into_par_iter()
            .map(|i| {
                let v = &data[i * DIM..(i + 1) * DIM];
                nearest_centroid(v, &centroids, nlist) as u32
            })
            .collect();

        let mut lists: Vec<IvfList> = (0..nlist).map(|_| IvfList::new()).collect();
        let mut counts = vec![0usize; nlist];
        for &a in &assignments { counts[a as usize] += 1; }
        for (l, &c) in lists.iter_mut().zip(counts.iter()) {
            l.ids.reserve(c);
            l.data.reserve(c * DIM);
        }
        for i in 0..n {
            let a = assignments[i] as usize;
            let v = &data[i * DIM..(i + 1) * DIM];
            lists[a].push(ids[i], v);
        }

        *index_guard = Some(Index { centroids, nlist, lists });
        self.built.store(true, Ordering::Release);
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        self.ensure_built();
        let guard = self.index.read();
        let index = guard.as_ref().unwrap();
        let k = top_k as usize;
        if k == 0 { return Vec::new(); }

        if index.nlist <= 1 {
            let data = self.staging_data.read();
            let ids = self.staging_ids.read();
            return brute_force_topk(vector, &data, &ids, k);
        }

        let nprobe = choose_nprobe(index.nlist);
        let probes = nearest_centroids(vector, &index.centroids, index.nlist, nprobe);

        let mut heap = TopK::new(k);

        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};

        for (pi, &ci) in probes.iter().enumerate() {
            let list = &index.lists[ci];
            let m = list.len();
            if m == 0 { continue; }
            let data_ptr = list.data.as_ptr();
            let ids = &list.ids;

            #[cfg(target_arch = "x86_64")]
            if pi + 1 < probes.len() {
                let nl = &index.lists[probes[pi + 1]];
                if nl.len() > 0 {
                    unsafe {
                        let p = nl.data.as_ptr() as *const i8;
                        _mm_prefetch(p, _MM_HINT_T0);
                        _mm_prefetch(p.add(64), _MM_HINT_T0);
                        _mm_prefetch(p.add(128), _MM_HINT_T0);
                        _mm_prefetch(p.add(192), _MM_HINT_T0);
                    }
                }
            }

            let mut j = 0usize;
            const PF_AHEAD: usize = 6;
            while j + 4 <= m {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    if j + 4 + PF_AHEAD < m {
                        let p = data_ptr.add((j + 4 + PF_AHEAD) * DIM) as *const i8;
                        _mm_prefetch(p, _MM_HINT_T0);
                        _mm_prefetch(p.add(64), _MM_HINT_T0);
                    }
                }
                unsafe {
                    let d = l2_sq_avx512_128_x4(
                        vector.as_ptr(),
                        data_ptr.add(j * DIM),
                        data_ptr.add((j + 1) * DIM),
                        data_ptr.add((j + 2) * DIM),
                        data_ptr.add((j + 3) * DIM),
                    );
                    heap.push(*ids.get_unchecked(j), d[0]);
                    heap.push(*ids.get_unchecked(j + 1), d[1]);
                    heap.push(*ids.get_unchecked(j + 2), d[2]);
                    heap.push(*ids.get_unchecked(j + 3), d[3]);
                }
                j += 4;
            }
            while j < m {
                let d = unsafe { l2_sq_avx512_128(vector.as_ptr(), data_ptr.add(j * DIM)) };
                heap.push(ids[j], d);
                j += 1;
            }
        }
        heap.into_sorted()
    }
}

fn choose_nprobe(nlist: usize) -> usize {
    match nlist {
        0..=64 => nlist,
        65..=256 => 18,
        257..=1024 => 28,
        1025..=2048 => 38,
        _ => 52, // nlist >= 4096
    }
}

#[inline]
fn nearest_centroid(v: &[f32], centroids: &[f32], nlist: usize) -> usize {
    let mut best = 0usize;
    let mut best_d = f32::INFINITY;
    let has_avx512 = is_x86_feature_detected!("avx512f");
    if has_avx512 && v.len() == 128 {
        let vp = v.as_ptr();
        let cp = centroids.as_ptr();
        let mut i = 0usize;
        while i + 4 <= nlist {
            unsafe {
                let d = l2_sq_avx512_128_x4(
                    vp,
                    cp.add(i * DIM),
                    cp.add((i + 1) * DIM),
                    cp.add((i + 2) * DIM),
                    cp.add((i + 3) * DIM),
                );
                for (k, &dk) in d.iter().enumerate() {
                    if dk < best_d { best_d = dk; best = i + k; }
                }
            }
            i += 4;
        }
        while i < nlist {
            let d = unsafe { l2_sq_avx512_128(vp, cp.add(i * DIM)) };
            if d < best_d { best_d = d; best = i; }
            i += 1;
        }
    } else {
        for i in 0..nlist {
            let c = &centroids[i * DIM..(i + 1) * DIM];
            let d = l2_sq(v, c);
            if d < best_d { best_d = d; best = i; }
        }
    }
    best
}

fn nearest_centroids(v: &[f32], centroids: &[f32], nlist: usize, nprobe: usize) -> Vec<usize> {
    let mut dists: Vec<(f32, u32)> = Vec::with_capacity(nlist);
    let has_avx512 = is_x86_feature_detected!("avx512f") && v.len() == 128;
    if has_avx512 {
        let vp = v.as_ptr();
        let cp = centroids.as_ptr();
        let mut i = 0usize;
        while i + 4 <= nlist {
            unsafe {
                let d = l2_sq_avx512_128_x4(
                    vp,
                    cp.add(i * DIM),
                    cp.add((i + 1) * DIM),
                    cp.add((i + 2) * DIM),
                    cp.add((i + 3) * DIM),
                );
                dists.push((d[0], i as u32));
                dists.push((d[1], (i + 1) as u32));
                dists.push((d[2], (i + 2) as u32));
                dists.push((d[3], (i + 3) as u32));
            }
            i += 4;
        }
        while i < nlist {
            let d = unsafe { l2_sq_avx512_128(vp, cp.add(i * DIM)) };
            dists.push((d, i as u32));
            i += 1;
        }
    } else {
        for i in 0..nlist {
            let c = &centroids[i * DIM..(i + 1) * DIM];
            dists.push((l2_sq(v, c), i as u32));
        }
    }

    let np = nprobe.min(nlist);
    if np < dists.len() {
        dists.select_nth_unstable_by(np, |a, b| a.0.partial_cmp(&b.0).unwrap());
        dists.truncate(np);
    }
    dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    dists.into_iter().map(|(_, i)| i as usize).collect()
}

fn brute_force_topk(q: &[f32], data: &[f32], ids: &[u64], k: usize) -> Vec<SearchResult> {
    let n = ids.len();
    let mut heap = TopK::new(k);
    for i in 0..n {
        let v = &data[i * DIM..(i + 1) * DIM];
        let d = l2_sq(q, v);
        heap.push(ids[i], d);
    }
    heap.into_sorted()
}

struct TopK {
    k: usize,
    heap: Vec<(f32, u64)>,
}

impl TopK {
    fn new(k: usize) -> Self { Self { k, heap: Vec::with_capacity(k + 1) } }
    #[inline]
    fn push(&mut self, id: u64, d: f32) {
        if self.heap.len() < self.k {
            self.heap.push((d, id));
            self.sift_up(self.heap.len() - 1);
        } else if d < self.heap[0].0 {
            self.heap[0] = (d, id);
            self.sift_down(0);
        }
    }
    fn sift_up(&mut self, mut i: usize) {
        while i > 0 {
            let parent = (i - 1) / 2;
            if self.heap[i].0 > self.heap[parent].0 {
                self.heap.swap(i, parent);
                i = parent;
            } else { break; }
        }
    }
    fn sift_down(&mut self, mut i: usize) {
        let n = self.heap.len();
        loop {
            let l = 2 * i + 1;
            let r = 2 * i + 2;
            let mut biggest = i;
            if l < n && self.heap[l].0 > self.heap[biggest].0 { biggest = l; }
            if r < n && self.heap[r].0 > self.heap[biggest].0 { biggest = r; }
            if biggest != i {
                self.heap.swap(i, biggest);
                i = biggest;
            } else { break; }
        }
    }
    fn into_sorted(mut self) -> Vec<SearchResult> {
        self.heap.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        self.heap.into_iter().map(|(d, id)| SearchResult {
            id,
            distance: (d as f64).sqrt(),
        }).collect()
    }
}

fn train_kmeans(data: &[f32], n: usize, nlist: usize, iters: usize) -> Vec<f32> {
    let sample_size = (nlist * 128).min(n);
    let sample: Vec<usize> = if sample_size == n {
        (0..n).collect()
    } else {
        let mut s = 0x9E3779B97F4A7C15u64;
        let mut out = Vec::with_capacity(sample_size);
        for _ in 0..sample_size {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            out.push((s as usize) % n);
        }
        out
    };

    let mut centroids = vec![0f32; nlist * DIM];
    for c in 0..nlist {
        let src = sample[c % sample.len()];
        let v = &data[src * DIM..(src + 1) * DIM];
        centroids[c * DIM..(c + 1) * DIM].copy_from_slice(v);
    }

    for _it in 0..iters {
        let assigns: Vec<u32> = sample
            .par_iter()
            .map(|&idx| {
                let v = &data[idx * DIM..(idx + 1) * DIM];
                nearest_centroid(v, &centroids, nlist) as u32
            })
            .collect();

        let (sums, counts) = sample
            .par_iter()
            .zip(assigns.par_iter())
            .fold(
                || (vec![0f64; nlist * DIM], vec![0u32; nlist]),
                |(mut sums, mut counts), (&idx, &a)| {
                    let a = a as usize;
                    let v = &data[idx * DIM..(idx + 1) * DIM];
                    let base = a * DIM;
                    for d in 0..DIM { sums[base + d] += v[d] as f64; }
                    counts[a] += 1;
                    (sums, counts)
                },
            )
            .reduce(
                || (vec![0f64; nlist * DIM], vec![0u32; nlist]),
                |(mut a_s, mut a_c), (b_s, b_c)| {
                    for i in 0..a_s.len() { a_s[i] += b_s[i]; }
                    for i in 0..a_c.len() { a_c[i] += b_c[i]; }
                    (a_s, a_c)
                },
            );

        for c in 0..nlist {
            if counts[c] == 0 {
                let src = sample[(c.wrapping_mul(2654435761)) % sample.len()];
                let v = &data[src * DIM..(src + 1) * DIM];
                centroids[c * DIM..(c + 1) * DIM].copy_from_slice(v);
            } else {
                let inv = 1.0 / counts[c] as f64;
                for d in 0..DIM {
                    centroids[c * DIM + d] = (sums[c * DIM + d] * inv) as f32;
                }
            }
        }
    }

    centroids
}
