use crate::api::*;
use crate::distance::*;
use rayon::prelude::*;
use std::sync::RwLock;

const DIM: usize = 128;
const PQ_M: usize = 16;
const PQ_DS: usize = 8;
const PQ_KS: usize = 256;

const NLIST: usize = 2048;
const NPROBE: usize = 40;
const RERANK: usize = 220;
const KMEANS_SAMPLE: usize = 65536;
const KMEANS_ITERS: usize = 10;
const PQ_ITERS: usize = 8;

#[repr(align(64))]
#[derive(Clone, Copy)]
struct Aligned128(pub [f32; DIM]);

struct IvfPq {
    nlist: usize,
    nprobe: usize,
    centroids: Vec<Aligned128>,
    packed_vecs: Vec<Aligned128>,
    packed_ids: Vec<u64>,
    list_offsets: Vec<u32>,
    codebooks: Vec<f32>,
    codes: Vec<u8>,
}

struct Inner {
    ids: Vec<u64>,
    vectors: Vec<Aligned128>,
    index: Option<IvfPq>,
}

pub struct VectorDB {
    inner: RwLock<Inner>,
}

impl VectorDB {
    pub fn new() -> Self {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build_global();
        Self {
            inner: RwLock::new(Inner {
                ids: Vec::new(),
                vectors: Vec::new(),
                index: None,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write().unwrap();
        inner.ids.push(id);
        inner.vectors.push(to_aligned(&vector));
        inner.index = None;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let n = vectors.len();
        if n == 0 {
            return 0;
        }
        let mut inner = self.inner.write().unwrap();
        inner.ids.reserve(n);
        inner.vectors.reserve(n);
        for (id, v) in vectors {
            inner.ids.push(id);
            inner.vectors.push(to_aligned(&v));
        }
        inner.index = None;
        n
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let top_k = top_k as usize;
        if top_k == 0 {
            return Vec::new();
        }
        let q = to_aligned(vector);

        {
            let inner = self.inner.read().unwrap();
            if let Some(ref idx) = inner.index {
                return search_ivfpq(idx, &q, top_k);
            }
            if inner.vectors.is_empty() {
                return Vec::new();
            }
            if inner.vectors.len() <= 50_000 {
                return brute_force(&inner.ids, &inner.vectors, &q, top_k);
            }
        }

        {
            let mut inner = self.inner.write().unwrap();
            if inner.index.is_none() && inner.vectors.len() > 50_000 {
                inner.build_index();
            }
            if let Some(ref idx) = inner.index {
                return search_ivfpq(idx, &q, top_k);
            }
            brute_force(&inner.ids, &inner.vectors, &q, top_k)
        }
    }
}

impl Inner {
    fn build_index(&mut self) {
        let n = self.vectors.len();
        if n == 0 {
            return;
        }
        let nlist = NLIST.min(n / 16).max(1);
        let sample = subsample(&self.vectors, n.min(KMEANS_SAMPLE));
        let centroids = kmeans(&sample, nlist, KMEANS_ITERS);

        let assignments: Vec<u32> = self
            .vectors
            .par_iter()
            .map(|v| nearest_centroid(v, &centroids) as u32)
            .collect();

        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); nlist];
        for (i, &a) in assignments.iter().enumerate() {
            lists[a as usize].push(i as u32);
        }

        // Non-residual PQ on original vectors → one ADC table per query
        let codebooks = train_pq(&sample);

        let mut list_offsets = Vec::with_capacity(nlist + 1);
        list_offsets.push(0u32);
        let mut packed_src = Vec::with_capacity(n);
        for list in lists.iter() {
            packed_src.extend_from_slice(list);
            list_offsets.push(packed_src.len() as u32);
        }

        let mut packed_vecs = vec![Aligned128([0.0; DIM]); n];
        let mut packed_ids = vec![0u64; n];
        let mut codes = vec![0u8; n * PQ_M];

        let pv = packed_vecs.as_mut_ptr() as usize;
        let pi = packed_ids.as_mut_ptr() as usize;
        let pc = codes.as_mut_ptr() as usize;
        let vp = self.vectors.as_ptr() as usize;
        let ip = self.ids.as_ptr() as usize;
        let cb = &codebooks;

        packed_src.par_iter().enumerate().for_each(|(dst, &src)| {
            let src = src as usize;
            unsafe {
                let v = *(vp as *const Aligned128).add(src);
                *(pv as *mut Aligned128).add(dst) = v;
                *(pi as *mut u64).add(dst) = *(ip as *const u64).add(src);
                encode_pq(&v, cb, (pc as *mut u8).add(dst * PQ_M));
            }
        });

        self.index = Some(IvfPq {
            nlist,
            nprobe: NPROBE.min(nlist),
            centroids,
            packed_vecs,
            packed_ids,
            list_offsets,
            codebooks,
            codes,
        });
    }
}

fn to_aligned(v: &[f32]) -> Aligned128 {
    let mut a = [0.0f32; DIM];
    let n = v.len().min(DIM);
    a[..n].copy_from_slice(&v[..n]);
    Aligned128(a)
}

fn subsample(vecs: &[Aligned128], sample_n: usize) -> Vec<Aligned128> {
    if vecs.len() <= sample_n {
        return vecs.to_vec();
    }
    let mut out = Vec::with_capacity(sample_n);
    let step = vecs.len() as f64 / sample_n as f64;
    let mut rng = SplitMix64::new(0xC0FFEE);
    for i in 0..sample_n {
        let base = (i as f64 * step) as usize;
        let span = (step as usize).max(1);
        let jitter = (rng.next() as usize) % span;
        out.push(vecs[(base + jitter).min(vecs.len() - 1)]);
    }
    out
}

struct SplitMix64 {
    state: u64,
}
impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
}

fn kmeans(data: &[Aligned128], k: usize, iters: usize) -> Vec<Aligned128> {
    let n = data.len();
    let k = k.min(n).max(1);
    let mut rng = SplitMix64::new(0xDEADBEEF);
    let mut centroids: Vec<Aligned128> = Vec::with_capacity(k);
    let stride = (n / k).max(1);
    for i in 0..k {
        let jitter = (rng.next() as usize) % stride;
        centroids.push(data[(i * stride + jitter).min(n - 1)]);
    }
    let mut assign = vec![0u32; n];
    for _ in 0..iters {
        assign
            .par_iter_mut()
            .zip(data.par_iter())
            .for_each(|(a, v)| {
                *a = nearest_centroid(v, &centroids) as u32;
            });
        let mut sums = vec![[0.0f64; DIM]; k];
        let mut counts = vec![0u32; k];
        for i in 0..n {
            let a = assign[i] as usize;
            counts[a] += 1;
            for d in 0..DIM {
                sums[a][d] += data[i].0[d] as f64;
            }
        }
        for c in 0..k {
            if counts[c] == 0 {
                centroids[c] = data[rng.next() as usize % n];
            } else {
                let inv = 1.0 / counts[c] as f64;
                let mut arr = [0.0f32; DIM];
                for d in 0..DIM {
                    arr[d] = (sums[c][d] * inv) as f32;
                }
                centroids[c] = Aligned128(arr);
            }
        }
    }
    centroids
}

fn nearest_centroid(v: &Aligned128, centroids: &[Aligned128]) -> usize {
    let mut best = 0usize;
    let mut best_d = f32::MAX;
    let vp = v.0.as_ptr();
    for (i, c) in centroids.iter().enumerate() {
        let d = l2_squared_128_ptr(vp, c.0.as_ptr());
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    best
}

fn train_pq(sample: &[Aligned128]) -> Vec<f32> {
    let cbs: Vec<Vec<f32>> = (0..PQ_M)
        .into_par_iter()
        .map(|m| {
            let mut sub: Vec<[f32; PQ_DS]> = sample
                .iter()
                .map(|r| {
                    let mut s = [0.0f32; PQ_DS];
                    s.copy_from_slice(&r.0[m * PQ_DS..(m + 1) * PQ_DS]);
                    s
                })
                .collect();
            let cb = kmeans_small(&mut sub, PQ_KS, PQ_ITERS);
            let mut flat = vec![0.0f32; PQ_KS * PQ_DS];
            for (ki, cent) in cb.iter().enumerate() {
                flat[ki * PQ_DS..(ki + 1) * PQ_DS].copy_from_slice(cent);
            }
            flat
        })
        .collect();
    let mut codebooks = vec![0.0f32; PQ_M * PQ_KS * PQ_DS];
    for m in 0..PQ_M {
        let off = m * PQ_KS * PQ_DS;
        codebooks[off..off + PQ_KS * PQ_DS].copy_from_slice(&cbs[m]);
    }
    codebooks
}

fn kmeans_small(data: &mut [[f32; PQ_DS]], k: usize, iters: usize) -> Vec<[f32; PQ_DS]> {
    let n = data.len();
    let k = k.min(n).max(1);
    let mut rng = SplitMix64::new(0xABCDEF123456u64.wrapping_mul(n as u64 + 17));
    let mut centroids = vec![[0.0f32; PQ_DS]; k];
    for i in 0..k {
        centroids[i] = data[rng.next() as usize % n];
    }
    let mut assign = vec![0u16; n];
    for _ in 0..iters {
        for i in 0..n {
            let mut best = 0usize;
            let mut best_d = f32::MAX;
            for (c, cent) in centroids.iter().enumerate() {
                let mut s = 0.0f32;
                for d in 0..PQ_DS {
                    let diff = data[i][d] - cent[d];
                    s += diff * diff;
                }
                if s < best_d {
                    best_d = s;
                    best = c;
                }
            }
            assign[i] = best as u16;
        }
        let mut sums = vec![[0.0f64; PQ_DS]; k];
        let mut counts = vec![0u32; k];
        for i in 0..n {
            let a = assign[i] as usize;
            counts[a] += 1;
            for d in 0..PQ_DS {
                sums[a][d] += data[i][d] as f64;
            }
        }
        for c in 0..k {
            if counts[c] == 0 {
                centroids[c] = data[rng.next() as usize % n];
            } else {
                let inv = 1.0 / counts[c] as f64;
                for d in 0..PQ_DS {
                    centroids[c][d] = (sums[c][d] * inv) as f32;
                }
            }
        }
    }
    centroids
}

fn encode_pq(v: &Aligned128, codebooks: &[f32], out: *mut u8) {
    unsafe {
        for m in 0..PQ_M {
            let sub = &v.0[m * PQ_DS..m * PQ_DS + PQ_DS];
            let mut best = 0u8;
            let mut best_d = f32::MAX;
            let base = m * PQ_KS * PQ_DS;
            for k in 0..PQ_KS {
                let cb = &codebooks[base + k * PQ_DS..base + k * PQ_DS + PQ_DS];
                let mut s = 0.0f32;
                for d in 0..PQ_DS {
                    let diff = sub[d] - cb[d];
                    s += diff * diff;
                }
                if s < best_d {
                    best_d = s;
                    best = k as u8;
                }
            }
            *out.add(m) = best;
        }
    }
}

#[derive(Copy, Clone)]
struct HeapItem {
    dist: f32,
    idx: u32,
}

fn brute_force(
    ids: &[u64],
    vecs: &[Aligned128],
    q: &Aligned128,
    top_k: usize,
) -> Vec<SearchResult> {
    let n = vecs.len();
    let top_k = top_k.min(n);
    let mut heap: Vec<HeapItem> = Vec::with_capacity(top_k + 1);
    let qptr = q.0.as_ptr();
    for i in 0..n {
        let d = l2_squared_128_ptr(qptr, vecs[i].0.as_ptr());
        push_heap(&mut heap, top_k, d, i as u32);
    }
    heap.sort_unstable_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap());
    heap.iter()
        .map(|h| SearchResult {
            id: ids[h.idx as usize],
            distance: (h.dist as f64).sqrt(),
        })
        .collect()
}

#[inline(always)]
fn push_heap(heap: &mut Vec<HeapItem>, k: usize, d: f32, idx: u32) {
    if heap.len() < k {
        heap.push(HeapItem { dist: d, idx });
        if heap.len() == k {
            make_max_heap(heap);
        }
    } else if d < heap[0].dist {
        heap[0] = HeapItem { dist: d, idx };
        sift_down(heap);
    }
}

fn make_max_heap(heap: &mut [HeapItem]) {
    let n = heap.len();
    if n < 2 {
        return;
    }
    for i in (0..n / 2).rev() {
        sift_down_at(heap, i);
    }
}
#[inline(always)]
fn sift_down(heap: &mut [HeapItem]) {
    sift_down_at(heap, 0);
}
fn sift_down_at(heap: &mut [HeapItem], mut i: usize) {
    let n = heap.len();
    loop {
        let l = 2 * i + 1;
        let r = l + 1;
        if l >= n {
            break;
        }
        let mut largest = i;
        if heap[l].dist > heap[largest].dist {
            largest = l;
        }
        if r < n && heap[r].dist > heap[largest].dist {
            largest = r;
        }
        if largest == i {
            break;
        }
        heap.swap(i, largest);
        i = largest;
    }
}

fn search_ivfpq(idx: &IvfPq, q: &Aligned128, top_k: usize) -> Vec<SearchResult> {
    let nlist = idx.nlist;
    let nprobe = idx.nprobe.min(nlist);
    let qptr = q.0.as_ptr();

    let mut probe: Vec<(f32, u32)> = Vec::with_capacity(nprobe);
    for i in 0..nlist {
        let d = l2_squared_128_ptr(qptr, idx.centroids[i].0.as_ptr());
        if probe.len() < nprobe {
            probe.push((d, i as u32));
            if probe.len() == nprobe {
                probe.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            }
        } else if d < probe[0].0 {
            probe[0] = (d, i as u32);
            let nn = probe.len();
            let mut j = 0usize;
            loop {
                let l = 2 * j + 1;
                let r = l + 1;
                if l >= nn {
                    break;
                }
                let mut largest = j;
                if probe[l].0 > probe[largest].0 {
                    largest = l;
                }
                if r < nn && probe[r].0 > probe[largest].0 {
                    largest = r;
                }
                if largest == j {
                    break;
                }
                probe.swap(j, largest);
                j = largest;
            }
        }
    }

    // Single ADC table for non-residual PQ
    let mut table = [0.0f32; PQ_M * PQ_KS];
    build_adc_table(&q.0, &idx.codebooks, &mut table);

    let rerank_k = RERANK.max(top_k);
    let mut cand: Vec<HeapItem> = Vec::with_capacity(rerank_k + 1);
    let codes_ptr = idx.codes.as_ptr();

    for &(_cd, li) in probe.iter() {
        let li = li as usize;
        let start = idx.list_offsets[li] as usize;
        let end = idx.list_offsets[li + 1] as usize;
        let mut i = start;
        while i < end {
            prefetch_t0(unsafe { codes_ptr.add((i + 16) * PQ_M) });
            let d = adc_dist(&table, unsafe { codes_ptr.add(i * PQ_M) });
            push_heap(&mut cand, rerank_k, d, i as u32);
            i += 1;
        }
    }

    if cand.is_empty() {
        return Vec::new();
    }

    let mut exact: Vec<HeapItem> = Vec::with_capacity(cand.len());
    for h in cand.iter() {
        let i = h.idx as usize;
        let d = l2_squared_128_ptr(qptr, idx.packed_vecs[i].0.as_ptr());
        exact.push(HeapItem {
            dist: d,
            idx: h.idx,
        });
    }
    exact.sort_unstable_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap());
    let take = top_k.min(exact.len());
    exact
        .into_iter()
        .take(take)
        .map(|h| SearchResult {
            id: idx.packed_ids[h.idx as usize],
            distance: (h.dist as f64).sqrt(),
        })
        .collect()
}
