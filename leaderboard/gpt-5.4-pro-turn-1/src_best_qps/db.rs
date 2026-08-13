use crate::api::*;
use crate::distance::{
    distance_impl_kind, l2_distance_squared_128, vector_norm_squared_128, AlignedVector,
    DistanceImplKind, DIM,
};
use parking_lot::RwLock;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::{Arc, Once};

const IVF_TOP_CLUSTERS: usize = 128;
const IVF_SUB_CLUSTERS: usize = 64;
const IVF_LEAF_CLUSTERS: usize = IVF_TOP_CLUSTERS * IVF_SUB_CLUSTERS;
const TRAINING_SAMPLE_SIZE: usize = 196_608;
const KMEANS_ITERS: usize = 7;
const IVF_PARENT_PROBE: usize = 40;
const IVF_NPROBE: usize = 96;
const MAX_NPROBE: usize = 128;
const SMALL_TOPK_CAP: usize = 64;
const MIN_IVF_SIZE: usize = 50_000;
const PARALLEL_KMEANS_THRESHOLD: usize = 8_192;

pub struct VectorDB {
    state: RwLock<DBState>,
}

struct DBState {
    raw_ids: Vec<u64>,
    raw_vectors: Vec<AlignedVector>,
    index: Option<Arc<SearchIndex>>,
    dirty: bool,
}

enum SearchIndex {
    Flat(FlatIndex),
    Ivf(IvfIndex),
}

struct FlatIndex {
    ids: Vec<u64>,
    vectors: Vec<AlignedVector>,
    norms: Vec<f32>,
}

struct IvfIndex {
    top_centroids: Vec<AlignedVector>,
    top_norms: Vec<f32>,
    leaf_centroids: Vec<AlignedVector>,
    leaf_norms: Vec<f32>,
    leaf_radii: Vec<f32>,
    offsets: Vec<usize>,
    ids: Vec<u64>,
    vectors: Vec<AlignedVector>,
    norms: Vec<f32>,
}

#[derive(Clone, Copy)]
struct IndexedDistanceU16 {
    index: u16,
    dist_sq: f32,
}

impl IndexedDistanceU16 {
    const EMPTY: Self = Self {
        index: 0,
        dist_sq: f32::INFINITY,
    };
}

#[derive(Clone, Copy)]
struct IndexedDistanceU64 {
    id: u64,
    dist_sq: f32,
}

impl IndexedDistanceU64 {
    const EMPTY: Self = Self {
        id: 0,
        dist_sq: f32::INFINITY,
    };
}

struct FixedMinK<const CAP: usize> {
    target: usize,
    len: usize,
    worst_idx: usize,
    worst_dist_sq: f32,
    entries: [IndexedDistanceU16; CAP],
}

struct SmallTopK<const CAP: usize> {
    target: usize,
    len: usize,
    worst_idx: usize,
    worst_dist_sq: f32,
    entries: [IndexedDistanceU64; CAP],
}

#[derive(Clone, Copy)]
struct HeapEntry {
    id: u64,
    dist_sq: f32,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.dist_sq.to_bits() == other.dist_sq.to_bits()
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist_sq
            .total_cmp(&other.dist_sq)
            .then_with(|| self.id.cmp(&other.id))
    }
}

#[derive(Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            0
        } else {
            (self.next_u64() % upper as u64) as usize
        }
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        const DENOM: f64 = (1u64 << 53) as f64;
        ((self.next_u64() >> 11) as f64) / DENOM
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct QueryRegsAvx512 {
    q0: std::arch::x86_64::__m512,
    q1: std::arch::x86_64::__m512,
    q2: std::arch::x86_64::__m512,
    q3: std::arch::x86_64::__m512,
    q4: std::arch::x86_64::__m512,
    q5: std::arch::x86_64::__m512,
    q6: std::arch::x86_64::__m512,
    q7: std::arch::x86_64::__m512,
}

impl VectorDB {
    pub fn new() -> Self {
        static RAYON_INIT: Once = Once::new();
        RAYON_INIT.call_once(|| {
            let _ = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build_global();
        });

        Self {
            state: RwLock::new(DBState {
                raw_ids: Vec::new(),
                raw_vectors: Vec::new(),
                index: None,
                dirty: false,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let Some(aligned) = AlignedVector::from_slice(&vector) else {
            return;
        };

        let mut state = self.state.write();
        state.raw_ids.push(id);
        state.raw_vectors.push(aligned);
        state.dirty = true;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        if vectors.is_empty() {
            return 0;
        }

        let mut state = self.state.write();
        state.raw_ids.reserve(vectors.len());
        state.raw_vectors.reserve(vectors.len());

        let mut inserted = 0usize;
        for (id, vector) in vectors {
            if let Some(aligned) = AlignedVector::from_slice(&vector) {
                state.raw_ids.push(id);
                state.raw_vectors.push(aligned);
                inserted += 1;
            }
        }

        if inserted > 0 {
            state.dirty = true;
        }

        inserted
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        if top_k == 0 || vector.len() != DIM {
            return Vec::new();
        }

        let Some(query) = AlignedVector::from_slice(vector) else {
            return Vec::new();
        };

        let index = self.get_or_build_index();
        let k = (top_k as usize).min(index.len());
        if k == 0 {
            return Vec::new();
        }

        index.search(&query, k)
    }

    fn get_or_build_index(&self) -> Arc<SearchIndex> {
        {
            let state = self.state.read();
            if !state.dirty {
                if let Some(index) = &state.index {
                    return Arc::clone(index);
                }
            }
        }

        let mut state = self.state.write();
        if state.dirty || state.index.is_none() {
            let index = Arc::new(build_index(&state.raw_ids, &state.raw_vectors));
            state.index = Some(Arc::clone(&index));
            state.dirty = false;
            return index;
        }

        Arc::clone(state.index.as_ref().expect("index must exist"))
    }
}

impl SearchIndex {
    #[inline]
    fn len(&self) -> usize {
        match self {
            SearchIndex::Flat(index) => index.ids.len(),
            SearchIndex::Ivf(index) => index.ids.len(),
        }
    }

    fn search(&self, query: &AlignedVector, top_k: usize) -> Vec<SearchResult> {
        let query_norm_sq = vector_norm_squared_128(query);
        match self {
            SearchIndex::Flat(index) => {
                search_exact(&index.ids, &index.vectors, &index.norms, query, query_norm_sq, top_k)
            }
            SearchIndex::Ivf(index) => index.search(query, query_norm_sq, top_k),
        }
    }
}

impl IvfIndex {
    fn search(&self, query: &AlignedVector, query_norm_sq: f32, top_k: usize) -> Vec<SearchResult> {
        match distance_impl_kind() {
            #[cfg(target_arch = "x86_64")]
            DistanceImplKind::Avx512 => unsafe { self.search_avx512(query, query_norm_sq, top_k) },
            _ => self.search_generic(query, query_norm_sq, top_k),
        }
    }

    fn search_generic(
        &self,
        query: &AlignedVector,
        query_norm_sq: f32,
        top_k: usize,
    ) -> Vec<SearchResult> {
        let mut selected_leaves = select_hierarchical_leaves_generic(self, query, query_norm_sq);
        if selected_leaves.is_empty() {
            return Vec::new();
        }
        order_leaves_by_lower_bound(&mut selected_leaves, &self.leaf_radii);

        if top_k <= SMALL_TOPK_CAP {
            let mut top = SmallTopK::<SMALL_TOPK_CAP>::new(top_k);
            for leaf in selected_leaves.iter() {
                let leaf_idx = leaf.index as usize;
                let lower_bound_sq = leaf_lower_bound_sq(leaf.dist_sq, self.leaf_radii[leaf_idx]);
                if top.is_full() && lower_bound_sq >= top.worst_dist_sq() {
                    break;
                }

                let start = self.offsets[leaf_idx];
                let end = self.offsets[leaf_idx + 1];
                if start == end {
                    continue;
                }
                scan_range_small(
                    query,
                    query_norm_sq,
                    &self.ids[start..end],
                    &self.vectors[start..end],
                    &self.norms[start..end],
                    &mut top,
                );
            }
            top.into_results()
        } else {
            let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(top_k);
            for leaf in selected_leaves.iter() {
                let leaf_idx = leaf.index as usize;
                let lower_bound_sq = leaf_lower_bound_sq(leaf.dist_sq, self.leaf_radii[leaf_idx]);
                if heap.len() >= top_k {
                    if let Some(worst) = heap.peek() {
                        if lower_bound_sq >= worst.dist_sq {
                            break;
                        }
                    }
                }

                let start = self.offsets[leaf_idx];
                let end = self.offsets[leaf_idx + 1];
                if start == end {
                    continue;
                }
                scan_range_heap(
                    query,
                    query_norm_sq,
                    &self.ids[start..end],
                    &self.vectors[start..end],
                    &self.norms[start..end],
                    &mut heap,
                    top_k,
                );
            }
            heap_into_results(heap)
        }
    }

    #[cfg(target_arch = "x86_64")]
    unsafe fn search_avx512(
        &self,
        query: &AlignedVector,
        query_norm_sq: f32,
        top_k: usize,
    ) -> Vec<SearchResult> {
        let regs = load_query_regs_avx512(query);
        let mut selected_leaves = select_hierarchical_leaves_avx512(self, &regs, query_norm_sq);
        if selected_leaves.is_empty() {
            return Vec::new();
        }
        order_leaves_by_lower_bound(&mut selected_leaves, &self.leaf_radii);

        if top_k <= SMALL_TOPK_CAP {
            let mut top = SmallTopK::<SMALL_TOPK_CAP>::new(top_k);
            for leaf in selected_leaves.iter() {
                let leaf_idx = leaf.index as usize;
                let lower_bound_sq = leaf_lower_bound_sq(leaf.dist_sq, self.leaf_radii[leaf_idx]);
                if top.is_full() && lower_bound_sq >= top.worst_dist_sq() {
                    break;
                }

                let start = self.offsets[leaf_idx];
                let end = self.offsets[leaf_idx + 1];
                if start == end {
                    continue;
                }
                scan_range_small_avx512_with_regs(
                    &regs,
                    query_norm_sq,
                    &self.ids[start..end],
                    &self.vectors[start..end],
                    &self.norms[start..end],
                    &mut top,
                );
            }
            top.into_results()
        } else {
            let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(top_k);
            for leaf in selected_leaves.iter() {
                let leaf_idx = leaf.index as usize;
                let lower_bound_sq = leaf_lower_bound_sq(leaf.dist_sq, self.leaf_radii[leaf_idx]);
                if heap.len() >= top_k {
                    if let Some(worst) = heap.peek() {
                        if lower_bound_sq >= worst.dist_sq {
                            break;
                        }
                    }
                }

                let start = self.offsets[leaf_idx];
                let end = self.offsets[leaf_idx + 1];
                if start == end {
                    continue;
                }
                scan_range_heap_avx512_with_regs(
                    &regs,
                    query_norm_sq,
                    &self.ids[start..end],
                    &self.vectors[start..end],
                    &self.norms[start..end],
                    &mut heap,
                    top_k,
                );
            }
            heap_into_results(heap)
        }
    }
}

impl<const CAP: usize> FixedMinK<CAP> {
    #[inline]
    fn new(target: usize) -> Self {
        debug_assert!(target <= CAP);
        Self {
            target,
            len: 0,
            worst_idx: 0,
            worst_dist_sq: f32::INFINITY,
            entries: [IndexedDistanceU16::EMPTY; CAP],
        }
    }

    #[inline(always)]
    fn push(&mut self, index: u16, dist_sq: f32) {
        if self.target == 0 {
            return;
        }

        if self.len < self.target {
            self.entries[self.len] = IndexedDistanceU16 { index, dist_sq };
            self.len += 1;
            if self.len == self.target {
                self.recompute_worst();
            }
            return;
        }

        if dist_sq >= self.worst_dist_sq {
            return;
        }

        self.entries[self.worst_idx] = IndexedDistanceU16 { index, dist_sq };
        self.recompute_worst();
    }

    #[inline]
    fn into_sorted_vec(self) -> Vec<IndexedDistanceU16> {
        let mut out = self.entries[..self.len].to_vec();
        out.sort_unstable_by(|a, b| {
            a.dist_sq
                .total_cmp(&b.dist_sq)
                .then_with(|| a.index.cmp(&b.index))
        });
        out
    }

    #[inline(always)]
    fn recompute_worst(&mut self) {
        let mut worst_idx = 0usize;
        let mut worst_dist_sq = self.entries[0].dist_sq;
        for i in 1..self.len {
            let dist_sq = self.entries[i].dist_sq;
            if dist_sq > worst_dist_sq {
                worst_dist_sq = dist_sq;
                worst_idx = i;
            }
        }
        self.worst_idx = worst_idx;
        self.worst_dist_sq = worst_dist_sq;
    }
}

impl<const CAP: usize> SmallTopK<CAP> {
    #[inline]
    fn new(target: usize) -> Self {
        debug_assert!(target <= CAP);
        Self {
            target,
            len: 0,
            worst_idx: 0,
            worst_dist_sq: f32::INFINITY,
            entries: [IndexedDistanceU64::EMPTY; CAP],
        }
    }

    #[inline(always)]
    fn push(&mut self, id: u64, dist_sq: f32) {
        if self.target == 0 {
            return;
        }

        if self.len < self.target {
            self.entries[self.len] = IndexedDistanceU64 { id, dist_sq };
            self.len += 1;
            if self.len == self.target {
                self.recompute_worst();
            }
            return;
        }

        if dist_sq >= self.worst_dist_sq {
            return;
        }

        self.entries[self.worst_idx] = IndexedDistanceU64 { id, dist_sq };
        self.recompute_worst();
    }

    #[inline(always)]
    fn is_full(&self) -> bool {
        self.len >= self.target
    }

    #[inline(always)]
    fn worst_dist_sq(&self) -> f32 {
        self.worst_dist_sq
    }

    #[inline]
    fn into_results(self) -> Vec<SearchResult> {
        let mut out = self.entries[..self.len].to_vec();
        out.sort_unstable_by(|a, b| {
            a.dist_sq
                .total_cmp(&b.dist_sq)
                .then_with(|| a.id.cmp(&b.id))
        });
        out.into_iter()
            .map(|entry| SearchResult {
                id: entry.id,
                distance: (entry.dist_sq as f64).sqrt(),
            })
            .collect()
    }

    #[inline(always)]
    fn recompute_worst(&mut self) {
        let mut worst_idx = 0usize;
        let mut worst_dist_sq = self.entries[0].dist_sq;
        for i in 1..self.len {
            let dist_sq = self.entries[i].dist_sq;
            if dist_sq > worst_dist_sq {
                worst_dist_sq = dist_sq;
                worst_idx = i;
            }
        }
        self.worst_idx = worst_idx;
        self.worst_dist_sq = worst_dist_sq;
    }
}

fn build_index(raw_ids: &[u64], raw_vectors: &[AlignedVector]) -> SearchIndex {
    if raw_ids.is_empty() || raw_vectors.is_empty() {
        return SearchIndex::Flat(FlatIndex {
            ids: Vec::new(),
            vectors: Vec::new(),
            norms: Vec::new(),
        });
    }

    if raw_vectors.len() < MIN_IVF_SIZE {
        return SearchIndex::Flat(FlatIndex {
            ids: raw_ids.to_vec(),
            vectors: raw_vectors.to_vec(),
            norms: raw_vectors.iter().map(vector_norm_squared_128).collect(),
        });
    }

    SearchIndex::Ivf(build_ivf_index(raw_ids, raw_vectors))
}

fn build_ivf_index(raw_ids: &[u64], raw_vectors: &[AlignedVector]) -> IvfIndex {
    let sample = sample_vectors(raw_vectors, TRAINING_SAMPLE_SIZE);
    let top_centroids = kmeans(
        &sample,
        IVF_TOP_CLUSTERS,
        KMEANS_ITERS,
        0x1234_5678_9ABC_DEF0,
        true,
    );

    let mut sample_buckets = vec![Vec::new(); IVF_TOP_CLUSTERS];
    for vector in sample.iter() {
        let parent = nearest_centroid(vector, &top_centroids);
        sample_buckets[parent].push(vector.clone());
    }

    let sub_centroids_per_parent: Vec<Vec<AlignedVector>> = (0..IVF_TOP_CLUSTERS)
        .into_par_iter()
        .map(|parent| {
            train_subcentroids(
                &sample_buckets[parent],
                &top_centroids[parent],
                0xA5A5_0000_0000_0000u64 ^ parent as u64,
            )
        })
        .collect();

    let assignments: Vec<u16> = raw_vectors
        .par_iter()
        .map(|vector| assign_leaf(vector, &top_centroids, &sub_centroids_per_parent) as u16)
        .collect();

    let mut counts = vec![0usize; IVF_LEAF_CLUSTERS];
    let mut leaf_sums = vec![[0.0f32; DIM]; IVF_LEAF_CLUSTERS];
    for (vector, &leaf_u16) in raw_vectors.iter().zip(assignments.iter()) {
        let leaf = leaf_u16 as usize;
        counts[leaf] += 1;
        let sum = &mut leaf_sums[leaf];
        let values = &vector.0;
        for dim in 0..DIM {
            sum[dim] += values[dim];
        }
    }

    let mut leaf_centroids = Vec::with_capacity(IVF_LEAF_CLUSTERS);
    for parent in 0..IVF_TOP_CLUSTERS {
        for sub in 0..IVF_SUB_CLUSTERS {
            let leaf = parent * IVF_SUB_CLUSTERS + sub;
            if counts[leaf] > 0 {
                let inv = 1.0f32 / counts[leaf] as f32;
                let mut centroid = [0.0f32; DIM];
                for dim in 0..DIM {
                    centroid[dim] = leaf_sums[leaf][dim] * inv;
                }
                leaf_centroids.push(AlignedVector(centroid));
            } else {
                leaf_centroids.push(sub_centroids_per_parent[parent][sub].clone());
            }
        }
    }
    let leaf_norms = leaf_centroids.iter().map(vector_norm_squared_128).collect();
    let top_norms = top_centroids.iter().map(vector_norm_squared_128).collect();

    let mut offsets = vec![0usize; IVF_LEAF_CLUSTERS + 1];
    for leaf in 0..IVF_LEAF_CLUSTERS {
        offsets[leaf + 1] = offsets[leaf] + counts[leaf];
    }

    let mut ordered_ids = vec![0u64; raw_ids.len()];
    let mut ordered_vectors = vec![AlignedVector::zero(); raw_vectors.len()];
    let mut ordered_norms = vec![0.0f32; raw_vectors.len()];
    let mut write_positions = offsets[..IVF_LEAF_CLUSTERS].to_vec();
    let mut radii_sq = vec![0.0f32; IVF_LEAF_CLUSTERS];

    for idx in 0..raw_vectors.len() {
        let leaf = assignments[idx] as usize;
        let pos = write_positions[leaf];
        ordered_ids[pos] = raw_ids[idx];
        ordered_vectors[pos] = raw_vectors[idx].clone();
        ordered_norms[pos] = vector_norm_squared_128(&raw_vectors[idx]);
        write_positions[leaf] += 1;

        let dist_sq = l2_distance_squared_128(&raw_vectors[idx], &leaf_centroids[leaf]);
        if dist_sq > radii_sq[leaf] {
            radii_sq[leaf] = dist_sq;
        }
    }

    let leaf_radii = radii_sq.into_iter().map(f32::sqrt).collect();

    IvfIndex {
        top_centroids,
        top_norms,
        leaf_centroids,
        leaf_norms,
        leaf_radii,
        offsets,
        ids: ordered_ids,
        vectors: ordered_vectors,
        norms: ordered_norms,
    }
}

fn train_subcentroids(
    data: &[AlignedVector],
    fallback_centroid: &AlignedVector,
    seed: u64,
) -> Vec<AlignedVector> {
    if data.is_empty() {
        return vec![fallback_centroid.clone(); IVF_SUB_CLUSTERS];
    }

    let local_k = IVF_SUB_CLUSTERS.min(data.len()).max(1);
    let mut centroids = kmeans(data, local_k, KMEANS_ITERS, seed, false);
    if centroids.len() < IVF_SUB_CLUSTERS {
        centroids.resize_with(IVF_SUB_CLUSTERS, || fallback_centroid.clone());
    }
    centroids
}

fn search_exact(
    ids: &[u64],
    vectors: &[AlignedVector],
    norms: &[f32],
    query: &AlignedVector,
    query_norm_sq: f32,
    top_k: usize,
) -> Vec<SearchResult> {
    if top_k <= SMALL_TOPK_CAP {
        let mut top = SmallTopK::<SMALL_TOPK_CAP>::new(top_k);
        scan_range_small(query, query_norm_sq, ids, vectors, norms, &mut top);
        top.into_results()
    } else {
        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(top_k);
        scan_range_heap(query, query_norm_sq, ids, vectors, norms, &mut heap, top_k);
        heap_into_results(heap)
    }
}

fn select_hierarchical_leaves_generic(
    index: &IvfIndex,
    query: &AlignedVector,
    _query_norm_sq: f32,
) -> Vec<IndexedDistanceU16> {
    let parent_probe = index.top_centroids.len().min(IVF_PARENT_PROBE);
    if parent_probe == 0 {
        return Vec::new();
    }

    let mut best_parents = FixedMinK::<IVF_TOP_CLUSTERS>::new(parent_probe);
    for (parent_idx, centroid) in index.top_centroids.iter().enumerate() {
        let dist_sq = l2_distance_squared_128(query, centroid);
        best_parents.push(parent_idx as u16, dist_sq);
    }
    let selected_parents = best_parents.into_sorted_vec();

    let nprobe = index.leaf_centroids.len().min(IVF_NPROBE).min(MAX_NPROBE);
    if nprobe == 0 {
        return Vec::new();
    }

    let mut best_leaves = FixedMinK::<MAX_NPROBE>::new(nprobe);
    for parent in selected_parents.iter() {
        let base = parent.index as usize * IVF_SUB_CLUSTERS;
        let end = (base + IVF_SUB_CLUSTERS).min(index.leaf_centroids.len());
        for leaf_idx in base..end {
            let dist_sq = l2_distance_squared_128(query, &index.leaf_centroids[leaf_idx]);
            best_leaves.push(leaf_idx as u16, dist_sq);
        }
    }

    best_leaves.into_sorted_vec()
}

#[cfg(target_arch = "x86_64")]
unsafe fn select_hierarchical_leaves_avx512(
    index: &IvfIndex,
    regs: &QueryRegsAvx512,
    query_norm_sq: f32,
) -> Vec<IndexedDistanceU16> {
    let parent_probe = index.top_centroids.len().min(IVF_PARENT_PROBE);
    if parent_probe == 0 {
        return Vec::new();
    }

    let mut best_parents = FixedMinK::<IVF_TOP_CLUSTERS>::new(parent_probe);
    let top_centroids_ptr = index.top_centroids.as_ptr();
    let top_norms_ptr = index.top_norms.as_ptr();
    let mut parent_idx = 0usize;
    while parent_idx < index.top_centroids.len() {
        let centroid = &*top_centroids_ptr.add(parent_idx);
        let dot = dot_product_avx512(regs, centroid.as_ptr());
        let dist_sq = distance_sq_from_dot(query_norm_sq, *top_norms_ptr.add(parent_idx), dot);
        best_parents.push(parent_idx as u16, dist_sq);
        parent_idx += 1;
    }
    let selected_parents = best_parents.into_sorted_vec();

    let nprobe = index.leaf_centroids.len().min(IVF_NPROBE).min(MAX_NPROBE);
    if nprobe == 0 {
        return Vec::new();
    }

    let mut best_leaves = FixedMinK::<MAX_NPROBE>::new(nprobe);
    let leaf_centroids_ptr = index.leaf_centroids.as_ptr();
    let leaf_norms_ptr = index.leaf_norms.as_ptr();
    for parent in selected_parents.iter() {
        let base = parent.index as usize * IVF_SUB_CLUSTERS;
        let end = (base + IVF_SUB_CLUSTERS).min(index.leaf_centroids.len());
        let mut leaf_idx = base;
        while leaf_idx < end {
            let centroid = &*leaf_centroids_ptr.add(leaf_idx);
            let dot = dot_product_avx512(regs, centroid.as_ptr());
            let dist_sq = distance_sq_from_dot(query_norm_sq, *leaf_norms_ptr.add(leaf_idx), dot);
            best_leaves.push(leaf_idx as u16, dist_sq);
            leaf_idx += 1;
        }
    }

    best_leaves.into_sorted_vec()
}

fn order_leaves_by_lower_bound(leaves: &mut [IndexedDistanceU16], leaf_radii: &[f32]) {
    leaves.sort_unstable_by(|a, b| {
        let a_lb = leaf_lower_bound_sq(a.dist_sq, leaf_radii[a.index as usize]);
        let b_lb = leaf_lower_bound_sq(b.dist_sq, leaf_radii[b.index as usize]);
        a_lb.total_cmp(&b_lb)
            .then_with(|| a.dist_sq.total_cmp(&b.dist_sq))
            .then_with(|| a.index.cmp(&b.index))
    });
}

#[inline(always)]
fn leaf_lower_bound_sq(centroid_dist_sq: f32, radius: f32) -> f32 {
    let lower = centroid_dist_sq.sqrt() - radius;
    let lower = if lower > 0.0 { lower } else { 0.0 };
    lower * lower
}

#[inline(always)]
fn distance_sq_from_dot(query_norm_sq: f32, vector_norm_sq: f32, dot: f32) -> f32 {
    let dist_sq = query_norm_sq + vector_norm_sq - 2.0 * dot;
    if dist_sq > 0.0 { dist_sq } else { 0.0 }
}

#[inline(always)]
fn scan_range_small<const CAP: usize>(
    query: &AlignedVector,
    query_norm_sq: f32,
    ids: &[u64],
    vectors: &[AlignedVector],
    norms: &[f32],
    top: &mut SmallTopK<CAP>,
) {
    match distance_impl_kind() {
        #[cfg(target_arch = "x86_64")]
        DistanceImplKind::Avx512 => unsafe {
            let regs = load_query_regs_avx512(query);
            scan_range_small_avx512_with_regs(&regs, query_norm_sq, ids, vectors, norms, top)
        },
        _ => {
            let len = vectors.len();
            let mut i = 0usize;
            while i < len {
                let dist_sq = l2_distance_squared_128(query, &vectors[i]);
                top.push(ids[i], dist_sq);
                i += 1;
            }
        }
    }
}

#[inline(always)]
fn scan_range_heap(
    query: &AlignedVector,
    query_norm_sq: f32,
    ids: &[u64],
    vectors: &[AlignedVector],
    norms: &[f32],
    heap: &mut BinaryHeap<HeapEntry>,
    top_k: usize,
) {
    match distance_impl_kind() {
        #[cfg(target_arch = "x86_64")]
        DistanceImplKind::Avx512 => unsafe {
            let regs = load_query_regs_avx512(query);
            scan_range_heap_avx512_with_regs(&regs, query_norm_sq, ids, vectors, norms, heap, top_k)
        },
        _ => {
            let len = vectors.len();
            let mut i = 0usize;
            while i < len {
                let dist_sq = l2_distance_squared_128(query, &vectors[i]);
                let id = ids[i];
                if heap.len() < top_k {
                    heap.push(HeapEntry { id, dist_sq });
                } else if let Some(worst) = heap.peek() {
                    if dist_sq < worst.dist_sq {
                        heap.pop();
                        heap.push(HeapEntry { id, dist_sq });
                    }
                }
                i += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn load_query_regs_avx512(query: &AlignedVector) -> QueryRegsAvx512 {
    use std::arch::x86_64::*;

    let ptr = query.as_ptr();
    QueryRegsAvx512 {
        q0: _mm512_load_ps(ptr.add(0)),
        q1: _mm512_load_ps(ptr.add(16)),
        q2: _mm512_load_ps(ptr.add(32)),
        q3: _mm512_load_ps(ptr.add(48)),
        q4: _mm512_load_ps(ptr.add(64)),
        q5: _mm512_load_ps(ptr.add(80)),
        q6: _mm512_load_ps(ptr.add(96)),
        q7: _mm512_load_ps(ptr.add(112)),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn dot_product_avx512(regs: &QueryRegsAvx512, vector_ptr: *const f32) -> f32 {
    use std::arch::x86_64::*;

    let mut acc = _mm512_setzero_ps();
    acc = _mm512_fmadd_ps(regs.q0, _mm512_load_ps(vector_ptr.add(0)), acc);
    acc = _mm512_fmadd_ps(regs.q1, _mm512_load_ps(vector_ptr.add(16)), acc);
    acc = _mm512_fmadd_ps(regs.q2, _mm512_load_ps(vector_ptr.add(32)), acc);
    acc = _mm512_fmadd_ps(regs.q3, _mm512_load_ps(vector_ptr.add(48)), acc);
    acc = _mm512_fmadd_ps(regs.q4, _mm512_load_ps(vector_ptr.add(64)), acc);
    acc = _mm512_fmadd_ps(regs.q5, _mm512_load_ps(vector_ptr.add(80)), acc);
    acc = _mm512_fmadd_ps(regs.q6, _mm512_load_ps(vector_ptr.add(96)), acc);
    acc = _mm512_fmadd_ps(regs.q7, _mm512_load_ps(vector_ptr.add(112)), acc);
    _mm512_reduce_add_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn scan_range_small_avx512_with_regs<const CAP: usize>(
    regs: &QueryRegsAvx512,
    query_norm_sq: f32,
    ids: &[u64],
    vectors: &[AlignedVector],
    norms: &[f32],
    top: &mut SmallTopK<CAP>,
) {
    let len = vectors.len();
    let ids_ptr = ids.as_ptr();
    let vec_ptr = vectors.as_ptr();
    let norms_ptr = norms.as_ptr();

    let mut i = 0usize;
    while i < len {
        let vector = &*vec_ptr.add(i);
        let dot = dot_product_avx512(regs, vector.as_ptr());
        let dist_sq = distance_sq_from_dot(query_norm_sq, *norms_ptr.add(i), dot);
        top.push(*ids_ptr.add(i), dist_sq);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn scan_range_heap_avx512_with_regs(
    regs: &QueryRegsAvx512,
    query_norm_sq: f32,
    ids: &[u64],
    vectors: &[AlignedVector],
    norms: &[f32],
    heap: &mut BinaryHeap<HeapEntry>,
    top_k: usize,
) {
    let len = vectors.len();
    let ids_ptr = ids.as_ptr();
    let vec_ptr = vectors.as_ptr();
    let norms_ptr = norms.as_ptr();

    let mut i = 0usize;
    while i < len {
        let vector = &*vec_ptr.add(i);
        let dot = dot_product_avx512(regs, vector.as_ptr());
        let dist_sq = distance_sq_from_dot(query_norm_sq, *norms_ptr.add(i), dot);
        let id = *ids_ptr.add(i);
        if heap.len() < top_k {
            heap.push(HeapEntry { id, dist_sq });
        } else if let Some(worst) = heap.peek() {
            if dist_sq < worst.dist_sq {
                heap.pop();
                heap.push(HeapEntry { id, dist_sq });
            }
        }
        i += 1;
    }
}

fn heap_into_results(heap: BinaryHeap<HeapEntry>) -> Vec<SearchResult> {
    let mut out = heap.into_vec();
    out.sort_unstable_by(|a, b| {
        a.dist_sq
            .total_cmp(&b.dist_sq)
            .then_with(|| a.id.cmp(&b.id))
    });
    out.into_iter()
        .map(|entry| SearchResult {
            id: entry.id,
            distance: (entry.dist_sq as f64).sqrt(),
        })
        .collect()
}

fn sample_vectors(vectors: &[AlignedVector], sample_size: usize) -> Vec<AlignedVector> {
    if vectors.len() <= sample_size {
        return vectors.to_vec();
    }

    let stride = vectors.len() as f64 / sample_size as f64;
    let mut pos = stride * 0.5;
    let mut sample = Vec::with_capacity(sample_size);
    for _ in 0..sample_size {
        let idx = (pos as usize).min(vectors.len() - 1);
        sample.push(vectors[idx].clone());
        pos += stride;
    }
    sample
}

fn kmeans(
    data: &[AlignedVector],
    k: usize,
    iterations: usize,
    seed: u64,
    parallel: bool,
) -> Vec<AlignedVector> {
    if data.is_empty() {
        return vec![AlignedVector::zero(); k.max(1)];
    }

    let actual_k = k.min(data.len()).max(1);
    if data.len() <= actual_k {
        return data.to_vec();
    }

    let mut rng = SplitMix64::new(seed);
    let mut centroids = init_kmeans_pp(data, actual_k, &mut rng);

    for _ in 0..iterations {
        let (sums, counts) = if parallel && data.len() >= PARALLEL_KMEANS_THRESHOLD {
            accumulate_parallel(data, &centroids)
        } else {
            accumulate_sequential(data, &centroids)
        };

        for centroid_idx in 0..actual_k {
            if counts[centroid_idx] == 0 {
                centroids[centroid_idx] = data[rng.next_usize(data.len())].clone();
                continue;
            }

            let inv = 1.0f32 / counts[centroid_idx] as f32;
            let mut next = [0.0f32; DIM];
            for dim in 0..DIM {
                next[dim] = sums[centroid_idx][dim] * inv;
            }
            centroids[centroid_idx] = AlignedVector(next);
        }
    }

    centroids
}

fn init_kmeans_pp(
    data: &[AlignedVector],
    k: usize,
    rng: &mut SplitMix64,
) -> Vec<AlignedVector> {
    let actual_k = k.min(data.len()).max(1);
    let mut centroids = Vec::with_capacity(actual_k);
    centroids.push(data[rng.next_usize(data.len())].clone());

    let mut min_dist_sq = vec![f32::INFINITY; data.len()];
    while centroids.len() < actual_k {
        let last = centroids.last().expect("centroid exists");
        let mut total = 0.0f64;
        for (idx, vector) in data.iter().enumerate() {
            let dist_sq = l2_distance_squared_128(vector, last);
            if dist_sq < min_dist_sq[idx] {
                min_dist_sq[idx] = dist_sq;
            }
            total += min_dist_sq[idx] as f64;
        }

        if total <= f64::EPSILON {
            centroids.push(data[rng.next_usize(data.len())].clone());
            continue;
        }

        let mut target = rng.next_f64() * total;
        let mut chosen = data.len() - 1;
        for (idx, &dist_sq) in min_dist_sq.iter().enumerate() {
            target -= dist_sq as f64;
            if target <= 0.0 {
                chosen = idx;
                break;
            }
        }
        centroids.push(data[chosen].clone());
    }

    centroids
}

fn accumulate_sequential(
    data: &[AlignedVector],
    centroids: &[AlignedVector],
) -> (Vec<[f32; DIM]>, Vec<u32>) {
    let mut sums = vec![[0.0f32; DIM]; centroids.len()];
    let mut counts = vec![0u32; centroids.len()];

    for vector in data.iter() {
        let centroid_idx = nearest_centroid(vector, centroids);
        counts[centroid_idx] += 1;
        let sum = &mut sums[centroid_idx];
        for dim in 0..DIM {
            sum[dim] += vector.0[dim];
        }
    }

    (sums, counts)
}

fn accumulate_parallel(
    data: &[AlignedVector],
    centroids: &[AlignedVector],
) -> (Vec<[f32; DIM]>, Vec<u32>) {
    data.par_chunks(1024)
        .fold(
            || (vec![[0.0f32; DIM]; centroids.len()], vec![0u32; centroids.len()]),
            |mut acc, chunk| {
                for vector in chunk.iter() {
                    let centroid_idx = nearest_centroid(vector, centroids);
                    acc.1[centroid_idx] += 1;
                    let sum = &mut acc.0[centroid_idx];
                    for dim in 0..DIM {
                        sum[dim] += vector.0[dim];
                    }
                }
                acc
            },
        )
        .reduce(
            || (vec![[0.0f32; DIM]; centroids.len()], vec![0u32; centroids.len()]),
            |mut left, right| {
                for centroid_idx in 0..centroids.len() {
                    left.1[centroid_idx] += right.1[centroid_idx];
                    for dim in 0..DIM {
                        left.0[centroid_idx][dim] += right.0[centroid_idx][dim];
                    }
                }
                left
            },
        )
}

#[inline(always)]
fn nearest_centroid(vector: &AlignedVector, centroids: &[AlignedVector]) -> usize {
    let mut best_idx = 0usize;
    let mut best_dist_sq = f32::INFINITY;
    for (idx, centroid) in centroids.iter().enumerate() {
        let dist_sq = l2_distance_squared_128(vector, centroid);
        if dist_sq < best_dist_sq {
            best_dist_sq = dist_sq;
            best_idx = idx;
        }
    }
    best_idx
}

#[inline(always)]
fn assign_leaf(
    vector: &AlignedVector,
    top_centroids: &[AlignedVector],
    sub_centroids_per_parent: &[Vec<AlignedVector>],
) -> usize {
    let parent = nearest_centroid(vector, top_centroids);
    let child = nearest_centroid(vector, &sub_centroids_per_parent[parent]);
    parent * IVF_SUB_CLUSTERS + child
}
