use crate::api::*;
use crate::distance::l2_distance_sq;
use parking_lot::RwLock;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

const DIM: usize = 128;

// Restore working point: 8192 lists × nprobe 80 → 2626 QPS / 95.86% recall.
// Slight bump nprobe=72 to search balance (want >95% for margin).
const NLIST: usize = 8192;
const NPROBE: usize = 72;
const KMEANS_ITERS: usize = 4;
const KMEANS_SAMPLE: usize = 60_000;

// ---------------------------------------------------------------------------
// Storage
// ---------------------------------------------------------------------------

struct Storage {
    data: Vec<f32>,
    ids: Vec<u64>,
}

impl Storage {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            ids: Vec::new(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.ids.len()
    }

    fn reserve(&mut self, n: usize) {
        self.data.reserve(n * DIM);
        self.ids.reserve(n);
    }

    fn push(&mut self, id: u64, v: &[f32]) {
        self.data.extend_from_slice(v);
        self.ids.push(id);
    }

    #[inline(always)]
    fn vec_at(&self, i: usize) -> &[f32] {
        let s = i * DIM;
        unsafe { self.data.get_unchecked(s..s + DIM) }
    }

    #[inline(always)]
    fn vec_ptr(&self, i: usize) -> *const f32 {
        unsafe { self.data.as_ptr().add(i * DIM) }
    }
}

struct Ivf {
    nlist: usize,
    centroids: Vec<f32>,
    list_start: Vec<u32>,
    list_len: Vec<u32>,
}

// ---------------------------------------------------------------------------
// Top-k
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Nb {
    dist: f32,
    id: u64,
}

impl PartialEq for Nb {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist
    }
}
impl Eq for Nb {}
impl PartialOrd for Nb {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Nb {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .partial_cmp(&other.dist)
            .unwrap_or(Ordering::Equal)
    }
}

// ---------------------------------------------------------------------------
// DB
// ---------------------------------------------------------------------------

pub struct VectorDB {
    inner: RwLock<Inner>,
}

struct Inner {
    store: Storage,
    ivf: Option<Ivf>,
    dirty: bool,
}

impl VectorDB {
    pub fn new() -> Self {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build_global();
        let z = [0.0f32; 128];
        let _ = l2_distance_sq(&z, &z);

        Self {
            inner: RwLock::new(Inner {
                store: Storage::new(),
                ivf: None,
                dirty: false,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        if vector.len() != DIM {
            return;
        }
        let mut db = self.inner.write();
        db.store.push(id, &vector);
        db.dirty = true;
        db.ivf = None;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut db = self.inner.write();
        db.store.reserve(count);
        for (id, v) in &vectors {
            if v.len() == DIM {
                db.store.push(*id, v);
            }
        }
        db.dirty = true;
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let k = top_k as usize;
        if k == 0 || vector.len() != DIM {
            return Vec::new();
        }

        if self.inner.read().dirty {
            let mut db = self.inner.write();
            if db.dirty {
                if db.store.len() >= 10_000 {
                    let t0 = std::time::Instant::now();
                    build_ivf(&mut db);
                    eprintln!(
                        "[ivf] built in {:.2}s (n={})",
                        t0.elapsed().as_secs_f64(),
                        db.store.len()
                    );
                }
                db.dirty = false;
            }
        }

        let db = self.inner.read();
        if db.store.len() == 0 {
            return Vec::new();
        }

        let nbs = match db.ivf {
            Some(ref ivf) => ivf_search(&db.store, ivf, vector, k, NPROBE),
            None => brute_search(&db.store, vector, k),
        };

        nbs.into_iter()
            .map(|nb| SearchResult {
                id: nb.id,
                distance: (nb.dist as f64).sqrt(),
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

fn brute_search(store: &Storage, query: &[f32], k: usize) -> Vec<Nb> {
    let n = store.len();
    let mut heap: BinaryHeap<Nb> = BinaryHeap::with_capacity(k + 1);
    for i in 0..n {
        let dist = l2_distance_sq(query, store.vec_at(i));
        push_k(&mut heap, Nb { dist, id: store.ids[i] }, k);
    }
    finish(heap)
}

fn ivf_search(store: &Storage, ivf: &Ivf, query: &[f32], k: usize, nprobe: usize) -> Vec<Nb> {
    let nlist = ivf.nlist;
    let nprobe = nprobe.min(nlist);

    let mut cd: Vec<(f32, u32)> = Vec::with_capacity(nlist);
    let cents = ivf.centroids.as_ptr();
    for c in 0..nlist {
        let cent = unsafe { std::slice::from_raw_parts(cents.add(c * DIM), DIM) };
        cd.push((l2_distance_sq(query, cent), c as u32));
    }
    cd.select_nth_unstable_by(nprobe - 1, |a, b| {
        a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal)
    });

    if k == 10 {
        return ivf_search_topk10(store, ivf, query, &cd[..nprobe]);
    }

    let mut heap: BinaryHeap<Nb> = BinaryHeap::with_capacity(k + 1);
    let ids = store.ids.as_slice();
    let data_ptr = store.data.as_ptr();
    for &(_, c) in &cd[..nprobe] {
        let c = c as usize;
        let start = ivf.list_start[c] as usize;
        let end = start + ivf.list_len[c] as usize;
        let mut i = start;
        while i < end {
            if i + 8 < end {
                unsafe {
                    let p = data_ptr.add((i + 8) * DIM) as *const i8;
                    std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p);
                }
            }
            let dist = unsafe {
                l2_distance_sq(
                    query,
                    std::slice::from_raw_parts(data_ptr.add(i * DIM), DIM),
                )
            };
            push_k(
                &mut heap,
                Nb {
                    dist,
                    id: unsafe { *ids.get_unchecked(i) },
                },
                k,
            );
            i += 1;
        }
    }
    finish(heap)
}

#[inline(never)]
fn ivf_search_topk10(
    store: &Storage,
    ivf: &Ivf,
    query: &[f32],
    probes: &[(f32, u32)],
) -> Vec<Nb> {
    let mut hd = [f32::MAX; 10];
    let mut hi = [0u64; 10];
    let mut hsize = 0usize;
    let mut worst = f32::MAX;

    let ids = store.ids.as_slice();
    let data_ptr = store.data.as_ptr();

    for &(_, c) in probes {
        let c = c as usize;
        let start = ivf.list_start[c] as usize;
        let end = start + ivf.list_len[c] as usize;
        let mut i = start;
        while i < end {
            if i + 8 < end {
                unsafe {
                    let p = data_ptr.add((i + 8) * DIM) as *const i8;
                    std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p);
                }
            }
            let dist = unsafe {
                l2_distance_sq(
                    query,
                    std::slice::from_raw_parts(data_ptr.add(i * DIM), DIM),
                )
            };

            if hsize < 10 {
                hd[hsize] = dist;
                hi[hsize] = unsafe { *ids.get_unchecked(i) };
                let mut j = hsize;
                while j > 0 {
                    let p = (j - 1) / 2;
                    if hd[j] <= hd[p] {
                        break;
                    }
                    hd.swap(j, p);
                    hi.swap(j, p);
                    j = p;
                }
                hsize += 1;
                if hsize == 10 {
                    worst = hd[0];
                }
            } else if dist < worst {
                hd[0] = dist;
                hi[0] = unsafe { *ids.get_unchecked(i) };
                let mut j = 0usize;
                loop {
                    let l = 2 * j + 1;
                    if l >= 10 {
                        break;
                    }
                    let r = l + 1;
                    let mut largest = j;
                    if hd[l] > hd[largest] {
                        largest = l;
                    }
                    if r < 10 && hd[r] > hd[largest] {
                        largest = r;
                    }
                    if largest == j {
                        break;
                    }
                    hd.swap(j, largest);
                    hi.swap(j, largest);
                    j = largest;
                }
                worst = hd[0];
            }
            i += 1;
        }
    }

    let mut out: Vec<Nb> = (0..hsize)
        .map(|j| Nb {
            dist: hd[j],
            id: hi[j],
        })
        .collect();
    out.sort_unstable_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(Ordering::Equal));
    out
}

#[inline(always)]
fn push_k(heap: &mut BinaryHeap<Nb>, nb: Nb, k: usize) {
    if heap.len() < k {
        heap.push(nb);
    } else if nb.dist < heap.peek().unwrap().dist {
        *heap.peek_mut().unwrap() = nb;
    }
}

fn finish(heap: BinaryHeap<Nb>) -> Vec<Nb> {
    let mut v: Vec<Nb> = heap.into_vec();
    v.sort_unstable_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(Ordering::Equal));
    v
}

// ---------------------------------------------------------------------------
// IVF build
// ---------------------------------------------------------------------------

fn build_ivf(db: &mut Inner) {
    let n = db.store.len();
    let nlist = NLIST.min(n / 40).max(1);

    let sample_size = KMEANS_SAMPLE.min(n);
    let step = (n / sample_size).max(1);
    let samples: Vec<usize> = (0..sample_size).map(|i| (i * step) % n).collect();

    let mut centroids = vec![0.0f32; nlist * DIM];
    let init_step = (sample_size / nlist).max(1);
    for c in 0..nlist {
        let src = samples[(c * init_step) % sample_size];
        centroids[c * DIM..(c + 1) * DIM].copy_from_slice(db.store.vec_at(src));
    }

    let mut assign = vec![0u32; sample_size];
    for _ in 0..KMEANS_ITERS {
        {
            let store = &db.store;
            let cents = &centroids;
            assign.par_iter_mut().enumerate().for_each(|(si, a)| {
                let v = store.vec_at(samples[si]);
                let mut best = f32::MAX;
                let mut bc = 0u32;
                for c in 0..nlist {
                    let d = l2_distance_sq(v, &cents[c * DIM..(c + 1) * DIM]);
                    if d < best {
                        best = d;
                        bc = c as u32;
                    }
                }
                *a = bc;
            });
        }
        let mut counts = vec![0u32; nlist];
        let mut new_c = vec![0.0f32; nlist * DIM];
        for (si, &c) in assign.iter().enumerate() {
            counts[c as usize] += 1;
            let v = db.store.vec_at(samples[si]);
            let dest = &mut new_c[(c as usize) * DIM..(c as usize + 1) * DIM];
            for d in 0..DIM {
                dest[d] += v[d];
            }
        }
        for c in 0..nlist {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                for d in 0..DIM {
                    centroids[c * DIM + d] = new_c[c * DIM + d] * inv;
                }
            }
        }
    }

    let store = &db.store;
    let cents = &centroids;
    let all_assign: Vec<u32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let v = store.vec_at(i);
            let mut best = f32::MAX;
            let mut bc = 0u32;
            for c in 0..nlist {
                let d = l2_distance_sq(v, &cents[c * DIM..(c + 1) * DIM]);
                if d < best {
                    best = d;
                    bc = c as u32;
                }
            }
            bc
        })
        .collect();

    let mut list_len = vec![0u32; nlist];
    for &a in &all_assign {
        list_len[a as usize] += 1;
    }
    let mut list_start = vec![0u32; nlist];
    let mut pos = 0u32;
    for c in 0..nlist {
        list_start[c] = pos;
        pos += list_len[c];
    }

    let mut new_data = vec![0.0f32; n * DIM];
    let mut new_ids = vec![0u64; n];
    let mut cursor = list_start.clone();
    for i in 0..n {
        let c = all_assign[i] as usize;
        let dst = cursor[c] as usize;
        cursor[c] += 1;
        unsafe {
            std::ptr::copy_nonoverlapping(
                store.vec_ptr(i),
                new_data.as_mut_ptr().add(dst * DIM),
                DIM,
            );
        }
        new_ids[dst] = store.ids[i];
    }
    db.store.data = new_data;
    db.store.ids = new_ids;

    db.ivf = Some(Ivf {
        nlist,
        centroids,
        list_start,
        list_len,
    });
}
