use crate::api::*;
use crate::distance::l2_sq_128;
use parking_lot::{Mutex, RwLock};
use rayon::prelude::*;
use std::cmp::Ordering;

const DIM: usize = 128;
// Best known correct config: 8192 clusters, nprobe 80 → ~3468 QPS @ 0.961 recall
const N_CLUSTERS: usize = 8192;
const NPROBE: usize = 80;
const MIN_INDEX_SIZE: usize = 1000;
const TOPK_CAP: usize = 64;

struct TopK {
    dists: [f32; TOPK_CAP],
    ids: [u64; TOPK_CAP],
    len: usize,
    k: usize,
    worst: f32,
}

impl TopK {
    #[inline(always)]
    fn new(k: usize) -> Self {
        let k = k.min(TOPK_CAP).max(1);
        Self {
            dists: [f32::MAX; TOPK_CAP],
            ids: [0; TOPK_CAP],
            len: 0,
            k,
            worst: f32::MAX,
        }
    }

    #[inline(always)]
    fn push(&mut self, dist: f32, id: u64) {
        if self.len < self.k {
            let mut i = self.len;
            self.dists[i] = dist;
            self.ids[i] = id;
            self.len += 1;
            while i > 0 {
                let p = (i - 1) / 2;
                if self.dists[p] >= self.dists[i] {
                    break;
                }
                self.dists.swap(i, p);
                self.ids.swap(i, p);
                i = p;
            }
            if self.len == self.k {
                self.worst = self.dists[0];
            }
        } else if dist < self.worst {
            self.dists[0] = dist;
            self.ids[0] = id;
            let mut i = 0;
            loop {
                let l = 2 * i + 1;
                let r = l + 1;
                if l >= self.k {
                    break;
                }
                let mut largest = i;
                if self.dists[l] > self.dists[largest] {
                    largest = l;
                }
                if r < self.k && self.dists[r] > self.dists[largest] {
                    largest = r;
                }
                if largest == i {
                    break;
                }
                self.dists.swap(i, largest);
                self.ids.swap(i, largest);
                i = largest;
            }
            self.worst = self.dists[0];
        }
    }

    fn into_sorted_results(self) -> Vec<SearchResult> {
        let n = self.len;
        let mut pairs: Vec<(f32, u64)> = (0..n).map(|i| (self.dists[i], self.ids[i])).collect();
        pairs.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
        pairs
            .into_iter()
            .map(|(d, id)| SearchResult {
                id,
                distance: (d as f64).sqrt(),
            })
            .collect()
    }
}

#[inline(always)]
fn sort_f32(a: f32, b: f32) -> Ordering {
    a.partial_cmp(&b).unwrap_or(Ordering::Equal)
}

struct VectorStore {
    data: Vec<f32>,
    ids: Vec<u64>,
}

impl VectorStore {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            ids: Vec::new(),
        }
    }
    fn len(&self) -> usize {
        self.ids.len()
    }
    fn push(&mut self, id: u64, vector: &[f32]) {
        self.ids.push(id);
        let len = vector.len().min(DIM);
        self.data.extend_from_slice(&vector[..len]);
        if len < DIM {
            self.data.extend(std::iter::repeat(0.0).take(DIM - len));
        }
    }
    #[inline(always)]
    fn vector_ptr(&self, i: usize) -> *const f32 {
        unsafe { self.data.as_ptr().add(i * DIM) }
    }
}

struct IvfIndex {
    centroids: Vec<f32>,
    flat_data: Vec<f32>,
    flat_ids: Vec<u64>,
    list_offsets: Vec<u32>,
    n_vectors: usize,
    k: usize,
}

impl IvfIndex {
    fn build(store: &VectorStore, n_clusters: usize) -> Self {
        let n = store.len();
        if n == 0 {
            return Self {
                centroids: vec![],
                flat_data: vec![],
                flat_ids: vec![],
                list_offsets: vec![0],
                n_vectors: 0,
                k: 0,
            };
        }
        let k = n_clusters.min(n).max(1);

        let mut centroids = vec![0.0f32; k * DIM];
        let step = (n / k).max(1);
        for c in 0..k {
            let idx = (c * step).min(n - 1);
            let base = idx * DIM;
            centroids[c * DIM..(c + 1) * DIM].copy_from_slice(&store.data[base..base + DIM]);
        }

        let max_iters = 8;
        let mut assignments = vec![0u32; n];

        for iter in 0..max_iters {
            let centroids_ref = &centroids;
            assignments.par_iter_mut().enumerate().for_each(|(i, a)| {
                let vp = store.vector_ptr(i);
                let mut best = 0u32;
                let mut best_d = f32::MAX;
                let cp = centroids_ref.as_ptr();
                for c in 0..k {
                    let d = unsafe { l2_sq_128(vp, cp.add(c * DIM)) };
                    if d < best_d {
                        best_d = d;
                        best = c as u32;
                    }
                }
                *a = best;
            });

            let mut sums = vec![0.0f32; k * DIM];
            let mut counts = vec![0u32; k];
            for i in 0..n {
                let c = assignments[i] as usize;
                counts[c] += 1;
                let base = c * DIM;
                let vp = store.vector_ptr(i);
                for d in 0..DIM {
                    sums[base + d] += unsafe { *vp.add(d) };
                }
            }
            for c in 0..k {
                if counts[c] > 0 {
                    let inv = 1.0 / counts[c] as f32;
                    let base = c * DIM;
                    for d in 0..DIM {
                        centroids[base + d] = sums[base + d] * inv;
                    }
                } else {
                    let idx = (c * 9973 + iter * 17 + 3) % n;
                    let base = idx * DIM;
                    centroids[c * DIM..(c + 1) * DIM]
                        .copy_from_slice(&store.data[base..base + DIM]);
                }
            }
        }

        {
            let centroids_ref = &centroids;
            assignments.par_iter_mut().enumerate().for_each(|(i, a)| {
                let vp = store.vector_ptr(i);
                let mut best = 0u32;
                let mut best_d = f32::MAX;
                let cp = centroids_ref.as_ptr();
                for c in 0..k {
                    let d = unsafe { l2_sq_128(vp, cp.add(c * DIM)) };
                    if d < best_d {
                        best_d = d;
                        best = c as u32;
                    }
                }
                *a = best;
            });
        }

        let mut lists: Vec<Vec<usize>> = vec![Vec::new(); k];
        for i in 0..n {
            lists[assignments[i] as usize].push(i);
        }

        let mut flat_data = Vec::with_capacity(n * DIM);
        let mut flat_ids = Vec::with_capacity(n);
        let mut list_offsets = Vec::with_capacity(k + 1);
        list_offsets.push(0u32);
        for c in 0..k {
            for &idx in &lists[c] {
                let base = idx * DIM;
                flat_data.extend_from_slice(&store.data[base..base + DIM]);
                flat_ids.push(store.ids[idx]);
            }
            list_offsets.push(flat_ids.len() as u32);
        }

        Self {
            centroids,
            flat_data,
            flat_ids,
            list_offsets,
            n_vectors: n,
            k,
        }
    }

    #[inline(always)]
    fn nprobe_clusters(&self, query: *const f32, nprobe: usize) -> Vec<u32> {
        let k = self.k;
        let nprobe = nprobe.min(k);
        let mut scores: Vec<(f32, u32)> = Vec::with_capacity(k);
        let cp = self.centroids.as_ptr();
        for c in 0..k {
            let d = unsafe { l2_sq_128(query, cp.add(c * DIM)) };
            scores.push((d, c as u32));
        }
        scores.select_nth_unstable_by(nprobe - 1, |a, b| sort_f32(a.0, b.0));
        scores.truncate(nprobe);
        scores.sort_unstable_by(|a, b| sort_f32(a.0, b.0));
        scores.into_iter().map(|(_, c)| c).collect()
    }
}

pub struct VectorDB {
    store: RwLock<VectorStore>,
    index: RwLock<Option<IvfIndex>>,
    dirty: Mutex<bool>,
    building: Mutex<bool>,
}

impl VectorDB {
    pub fn new() -> Self {
        let _ = l2_sq_128([0.0f32; 128].as_ptr(), [0.0f32; 128].as_ptr());
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build_global()
            .ok();
        Self {
            store: RwLock::new(VectorStore::new()),
            index: RwLock::new(None),
            dirty: Mutex::new(false),
            building: Mutex::new(false),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut store = self.store.write();
        store.push(id, &vector);
        *self.dirty.lock() = true;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut store = self.store.write();
        store.data.reserve(count * DIM);
        store.ids.reserve(count);
        for (id, vector) in vectors {
            store.push(id, &vector);
        }
        *self.dirty.lock() = true;
        count
    }

    fn ensure_index(&self) {
        let store = self.store.read();
        let n = store.len();
        if n < MIN_INDEX_SIZE {
            return;
        }
        let needs = {
            let dirty = *self.dirty.lock();
            let idx = self.index.read();
            match &*idx {
                None => true,
                Some(ix) => dirty && ix.n_vectors != n,
            }
        };
        if !needs {
            return;
        }
        let mut building = self.building.lock();
        if *building {
            return;
        }
        {
            let dirty = *self.dirty.lock();
            let idx = self.index.read();
            let still = match &*idx {
                None => true,
                Some(ix) => dirty && ix.n_vectors != n,
            };
            if !still {
                return;
            }
        }
        *building = true;
        drop(building);

        let index = IvfIndex::build(&store, N_CLUSTERS);
        drop(store);
        *self.index.write() = Some(index);
        *self.dirty.lock() = false;
        *self.building.lock() = false;
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let top_k = top_k as usize;
        if top_k == 0 {
            return Vec::new();
        }
        self.ensure_index();

        let mut query = [0.0f32; DIM];
        let len = vector.len().min(DIM);
        query[..len].copy_from_slice(&vector[..len]);

        if let Some(ref index) = *self.index.read() {
            return search_ivf(index, query.as_ptr(), top_k);
        }

        let store = self.store.read();
        let n = store.len();
        let mut topk = TopK::new(top_k);
        for i in 0..n {
            let d = l2_sq_128(query.as_ptr(), store.vector_ptr(i));
            topk.push(d, store.ids[i]);
        }
        topk.into_sorted_results()
    }
}

fn search_ivf(index: &IvfIndex, query: *const f32, top_k: usize) -> Vec<SearchResult> {
    let clusters = index.nprobe_clusters(query, NPROBE);
    let mut topk = TopK::new(top_k);
    let data_ptr = index.flat_data.as_ptr();

    for &c in &clusters {
        let start = index.list_offsets[c as usize] as usize;
        let end = index.list_offsets[c as usize + 1] as usize;
        let count = end - start;
        if count == 0 {
            continue;
        }
        let list_ptr = unsafe { data_ptr.add(start * DIM) };
        let ids = &index.flat_ids[start..end];
        let mut i = 0usize;
        while i < count {
            if i + 2 < count {
                unsafe {
                    let p = list_ptr.add((i + 2) * DIM) as *const i8;
                    std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p);
                }
            }
            let d = unsafe { l2_sq_128(query, list_ptr.add(i * DIM)) };
            topk.push(d, ids[i]);
            i += 1;
        }
    }
    topk.into_sorted_results()
}
