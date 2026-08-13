use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::RwLock;

use crate::api::SearchResult;
use crate::distance::l2_sq_128;

const DIM: usize = 128;
const MIN_INDEX_N: usize = 20_000;

#[repr(align(64))]
#[derive(Clone, Copy)]
struct AlignedVector([f32; DIM]);

impl AlignedVector {
    fn from_slice(v: &[f32]) -> Self {
        let mut arr = [0.0f32; DIM];
        let len = v.len().min(DIM);
        arr[..len].copy_from_slice(&v[..len]);
        Self(arr)
    }
}

pub struct VectorDB {
    inner: RwLock<DBInner>,
}

struct DBInner {
    ids: Vec<u64>,
    vectors: Vec<AlignedVector>,
    centroids: Vec<AlignedVector>,
    cluster_ranges: Vec<(usize, usize)>,
    nlist: usize,
    base_nprobe: usize,
    indexed: bool,
}

impl DBInner {
    fn new() -> Self {
        Self {
            ids: Vec::new(),
            vectors: Vec::new(),
            centroids: Vec::new(),
            cluster_ranges: Vec::new(),
            nlist: 0,
            base_nprobe: 0,
            indexed: false,
        }
    }

    fn add_vector(&mut self, id: u64, vector: &[f32]) {
        self.ids.push(id);
        self.vectors.push(AlignedVector::from_slice(vector));
        self.indexed = false;
    }

    fn search(&self, query: &AlignedVector, top_k: usize) -> Vec<SearchResult> {
        if self.vectors.is_empty() || top_k == 0 {
            return Vec::new();
        }
        if !self.indexed || self.vectors.len() < MIN_INDEX_N {
            return self.search_brute(query, top_k);
        }
        self.search_indexed(query, top_k)
    }

    fn search_brute(&self, query: &AlignedVector, top_k: usize) -> Vec<SearchResult> {
        let mut heap = BinaryHeap::with_capacity(top_k);
        for (id, vec) in self.ids.iter().zip(self.vectors.iter()) {
            let d = unsafe { l2_sq_128(&query.0, &vec.0) };
            push_candidate(&mut heap, top_k, *id, d);
        }
        heap_to_results(heap)
    }

    fn search_indexed(&self, query: &AlignedVector, top_k: usize) -> Vec<SearchResult> {
        let nprobe = self.nprobe_for(top_k);

        let mut centroid_dists: Vec<(f32, usize)> = Vec::with_capacity(self.nlist);
        for (i, c) in self.centroids.iter().enumerate() {
            let d = unsafe { l2_sq_128(&query.0, &c.0) };
            centroid_dists.push((d, i));
        }
        centroid_dists.sort_unstable_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });

        let mut heap = BinaryHeap::with_capacity(top_k);
        for &(_cdist, cidx) in &centroid_dists[..nprobe] {
            let (start, end) = self.cluster_ranges[cidx];
            if start >= end {
                continue;
            }
            for (id, vec) in self.ids[start..end].iter().zip(&self.vectors[start..end]) {
                let d = unsafe { l2_sq_128(&query.0, &vec.0) };
                push_candidate(&mut heap, top_k, *id, d);
            }
        }
        heap_to_results(heap)
    }

    fn nprobe_for(&self, top_k: usize) -> usize {
        let k = top_k.max(1);
        let desired = self.base_nprobe.max(k * 3);
        desired.min(self.nlist)
    }

    fn build_index(&mut self) {
        let n = self.vectors.len();
        if n < MIN_INDEX_N {
            self.indexed = false;
            return;
        }

        let nlist = (n / 512).clamp(64, 2048);
        let base_nprobe = (nlist / 58).max(20);

        let target_sample = nlist * 32;
        let sample_size = target_sample.min(n);
        let step = if sample_size > 0 { n / sample_size } else { 1 };
        let mut sample: Vec<AlignedVector> = Vec::with_capacity(sample_size);
        for i in 0..sample_size {
            let idx = (i * step).min(n - 1);
            sample.push(self.vectors[idx]);
        }

        let mut centroids: Vec<AlignedVector> = Vec::with_capacity(nlist);
        for i in 0..nlist {
            centroids.push(sample[i]);
        }

        let max_iter = 10;
        for _ in 0..max_iter {
            let mut sums: Vec<AlignedVector> = vec![AlignedVector([0.0f32; DIM]); nlist];
            let mut counts: Vec<u32> = vec![0; nlist];

            for s in &sample {
                let (_, idx) = find_nearest_centroid(&s.0, &centroids);
                let sum = &mut sums[idx];
                for j in 0..DIM {
                    sum.0[j] += s.0[j];
                }
                counts[idx] += 1;
            }

            let mut max_move = 0.0f32;
            for c in 0..nlist {
                let cnt = counts[c];
                if cnt == 0 {
                    continue;
                }
                let inv = 1.0f32 / cnt as f32;
                let old = centroids[c];
                for j in 0..DIM {
                    centroids[c].0[j] = sums[c].0[j] * inv;
                }
                let move_dist = unsafe { l2_sq_128(&old.0, &centroids[c].0) };
                if move_dist > max_move {
                    max_move = move_dist;
                }
            }
            if max_move < 1e-4 {
                break;
            }
        }

        let mut all_assign: Vec<u32> = Vec::with_capacity(n);
        for vec in &self.vectors {
            let (_, idx) = find_nearest_centroid(&vec.0, &centroids);
            all_assign.push(idx as u32);
        }

        let mut counts: Vec<usize> = vec![0; nlist];
        for &a in &all_assign {
            counts[a as usize] += 1;
        }

        let mut offsets: Vec<usize> = Vec::with_capacity(nlist + 1);
        offsets.push(0);
        let mut off = 0usize;
        for c in 0..nlist {
            off += counts[c];
            offsets.push(off);
        }

        let mut next = offsets.clone();
        let mut new_ids = vec![0u64; n];
        let mut new_vectors = vec![AlignedVector([0.0f32; DIM]); n];

        for (i, (&id, vec)) in self.ids.iter().zip(self.vectors.iter()).enumerate() {
            let c = all_assign[i] as usize;
            let pos = next[c];
            new_ids[pos] = id;
            new_vectors[pos] = *vec;
            next[c] += 1;
        }

        let mut ranges = Vec::with_capacity(nlist);
        for c in 0..nlist {
            ranges.push((offsets[c], offsets[c + 1]));
        }

        self.centroids = centroids;
        self.cluster_ranges = ranges;
        self.nlist = nlist;
        self.base_nprobe = base_nprobe;
        self.ids = new_ids;
        self.vectors = new_vectors;
        self.indexed = true;
    }
}

fn find_nearest_centroid(q: &[f32], centroids: &[AlignedVector]) -> (f32, usize) {
    let mut best_idx = 0;
    let mut best_dist = unsafe { l2_sq_128(q, &centroids[0].0) };
    for (i, c) in centroids.iter().enumerate().skip(1) {
        let d = unsafe { l2_sq_128(q, &c.0) };
        if d < best_dist {
            best_dist = d;
            best_idx = i;
        }
    }
    (best_dist, best_idx)
}

struct HeapItem {
    dist: f32,
    id: u64,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist && self.id == other.id
    }
}
impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .partial_cmp(&other.dist)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.id.cmp(&other.id))
    }
}

fn push_candidate(heap: &mut BinaryHeap<HeapItem>, top_k: usize, id: u64, dist: f32) {
    if heap.len() < top_k {
        heap.push(HeapItem { dist, id });
    } else if let Some(top) = heap.peek() {
        if dist < top.dist {
            heap.pop();
            heap.push(HeapItem { dist, id });
        }
    }
}

fn heap_to_results(heap: BinaryHeap<HeapItem>) -> Vec<SearchResult> {
    let mut results: Vec<SearchResult> = heap
        .into_iter()
        .map(|h| SearchResult {
            id: h.id,
            distance: h.dist as f64,
        })
        .collect();
    results.sort_by(|a, b| {
        a.distance
            .partial_cmp(&b.distance)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.id.cmp(&b.id))
    });
    results
}

impl VectorDB {
    pub fn new() -> Self {
        #[cfg(target_arch = "x86_64")]
        if !is_x86_feature_detected!("avx512f") {
            panic!("AVX-512 support is required");
        }
        Self {
            inner: RwLock::new(DBInner::new()),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write().unwrap();
        inner.add_vector(id, &vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut inner = self.inner.write().unwrap();
        inner.ids.reserve(count);
        inner.vectors.reserve(count);
        for (id, vector) in vectors {
            inner.add_vector(id, &vector);
        }
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let top_k = top_k as usize;
        if top_k == 0 || vector.is_empty() {
            return Vec::new();
        }
        let query = AlignedVector::from_slice(vector);

        {
            let inner = self.inner.read().unwrap();
            if inner.indexed || inner.vectors.len() < MIN_INDEX_N {
                return inner.search(&query, top_k);
            }
        }

        {
            let mut inner = self.inner.write().unwrap();
            if !inner.indexed && inner.vectors.len() >= MIN_INDEX_N {
                inner.build_index();
            }
            inner.search(&query, top_k)
        }
    }
}
