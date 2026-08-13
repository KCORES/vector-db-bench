use crate::api::SearchResult;
use crate::distance::{l2_distance_squared_128_ptr, selected_distance_impl, DistanceImpl};
use parking_lot::RwLock;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::ptr;
use std::sync::Once;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

const DIM: usize = 128;
const SMALL_DATASET_EXACT_THRESHOLD: usize = 100_000;

const L1_CLUSTERS: usize = 128;
const L2_CLUSTERS: usize = 64;
const LEAF_CLUSTERS: usize = L1_CLUSTERS * L2_CLUSTERS;

const SAMPLE_SIZE: usize = 262_144;
const L1_ITERS: usize = 8;
const L2_ITERS: usize = 8;

const PROBE_LEAVES: usize = 128;

const TRAIN_CHUNK_POINTS: usize = 512;
const ASSIGN_CHUNK_POINTS: usize = 8_192;
const RAYON_THREADS: usize = 4;

pub struct VectorDB {
    inner: RwLock<Inner>,
}

struct Inner {
    ids: Vec<u64>,
    vectors: Vec<f32>,
    index: Option<HierarchicalIndex>,
    dirty: bool,
}

struct HierarchicalIndex {
    list_offsets: Vec<usize>,
    leaf_centroids: Vec<f32>,
    leaf_radii: Vec<f32>,
}

struct TopK {
    ids: Vec<u64>,
    distances: Vec<f32>,
    capacity: usize,
    worst_index: usize,
    worst_distance: f32,
}

struct BestLeaves {
    leaves: Vec<usize>,
    distances: Vec<f32>,
    capacity: usize,
    worst_index: usize,
    worst_distance: f32,
}

impl TopK {
    #[inline]
    fn new(capacity: usize) -> Self {
        Self {
            ids: Vec::with_capacity(capacity),
            distances: Vec::with_capacity(capacity),
            capacity,
            worst_index: 0,
            worst_distance: f32::NEG_INFINITY,
        }
    }

    #[inline(always)]
    fn is_full(&self) -> bool {
        self.ids.len() == self.capacity
    }

    #[inline(always)]
    fn consider(&mut self, id: u64, distance: f32) {
        if self.capacity == 0 {
            return;
        }

        if self.ids.len() < self.capacity {
            self.ids.push(id);
            self.distances.push(distance);
            if self.ids.len() == 1 || distance > self.worst_distance {
                self.worst_distance = distance;
                self.worst_index = self.ids.len() - 1;
            }
            return;
        }

        if distance >= self.worst_distance {
            return;
        }

        self.ids[self.worst_index] = id;
        self.distances[self.worst_index] = distance;
        self.recompute_worst();
    }

    #[inline]
    fn into_results(self) -> Vec<SearchResult> {
        let mut pairs: Vec<(u64, f32)> = self.ids.into_iter().zip(self.distances).collect();
        pairs.sort_unstable_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        pairs
            .into_iter()
            .map(|(id, dist_sq)| SearchResult {
                id,
                distance: dist_sq.max(0.0).sqrt() as f64,
            })
            .collect()
    }

    #[inline(always)]
    fn recompute_worst(&mut self) {
        let mut worst_index = 0usize;
        let mut worst_distance = self.distances[0];
        for (idx, &distance) in self.distances.iter().enumerate().skip(1) {
            if distance > worst_distance {
                worst_distance = distance;
                worst_index = idx;
            }
        }
        self.worst_index = worst_index;
        self.worst_distance = worst_distance;
    }
}

impl BestLeaves {
    #[inline]
    fn new(capacity: usize) -> Self {
        Self {
            leaves: Vec::with_capacity(capacity),
            distances: Vec::with_capacity(capacity),
            capacity,
            worst_index: 0,
            worst_distance: f32::NEG_INFINITY,
        }
    }

    #[inline(always)]
    fn consider(&mut self, leaf: usize, distance: f32) {
        if self.capacity == 0 {
            return;
        }

        if self.leaves.len() < self.capacity {
            self.leaves.push(leaf);
            self.distances.push(distance);
            if self.leaves.len() == 1 || distance > self.worst_distance {
                self.worst_distance = distance;
                self.worst_index = self.leaves.len() - 1;
            }
            return;
        }

        if distance >= self.worst_distance {
            return;
        }

        self.leaves[self.worst_index] = leaf;
        self.distances[self.worst_index] = distance;
        self.recompute_worst();
    }

    #[inline]
    fn into_sorted_pairs(self) -> Vec<(usize, f32)> {
        let mut pairs: Vec<(usize, f32)> = self.leaves.into_iter().zip(self.distances).collect();
        pairs.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
        pairs
    }

    #[inline(always)]
    fn recompute_worst(&mut self) {
        let mut worst_index = 0usize;
        let mut worst_distance = self.distances[0];
        for (idx, &distance) in self.distances.iter().enumerate().skip(1) {
            if distance > worst_distance {
                worst_distance = distance;
                worst_index = idx;
            }
        }
        self.worst_index = worst_index;
        self.worst_distance = worst_distance;
    }
}

impl VectorDB {
    pub fn new() -> Self {
        static INIT_RAYON: Once = Once::new();
        INIT_RAYON.call_once(|| {
            let _ = rayon::ThreadPoolBuilder::new()
                .num_threads(RAYON_THREADS)
                .build_global();
        });

        Self {
            inner: RwLock::new(Inner {
                ids: Vec::new(),
                vectors: Vec::new(),
                index: None,
                dirty: false,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        if vector.len() != DIM {
            return;
        }

        let mut inner = self.inner.write();
        inner.ids.push(id);
        inner.vectors.extend_from_slice(&vector);
        inner.index = None;
        inner.dirty = true;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let inserted = vectors.iter().filter(|(_, vector)| vector.len() == DIM).count();
        if inserted == 0 {
            return 0;
        }

        let mut inner = self.inner.write();
        inner.ids.reserve(inserted);
        inner.vectors.reserve(inserted * DIM);

        for (id, vector) in vectors {
            if vector.len() == DIM {
                inner.ids.push(id);
                inner.vectors.extend_from_slice(&vector);
            }
        }

        inner.index = None;
        inner.dirty = true;
        inserted
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        if vector.len() != DIM || top_k == 0 {
            return Vec::new();
        }

        {
            let inner = self.inner.read();
            if !inner.dirty {
                return search_inner(&inner, vector, top_k as usize);
            }
        }

        let mut inner = self.inner.write();
        if inner.dirty {
            build_index(&mut inner);
        }
        search_inner(&inner, vector, top_k as usize)
    }
}

fn search_inner(inner: &Inner, query: &[f32], top_k: usize) -> Vec<SearchResult> {
    let top_k = top_k.min(inner.ids.len());
    if top_k == 0 {
        return Vec::new();
    }

    let kind = selected_distance_impl();

    #[cfg(target_arch = "x86_64")]
    if matches!(kind, DistanceImpl::Avx512) {
        return unsafe { search_inner_avx512(inner, query, top_k) };
    }

    search_inner_generic(inner, query, top_k, kind)
}

fn search_inner_generic(inner: &Inner, query: &[f32], top_k: usize, kind: DistanceImpl) -> Vec<SearchResult> {
    let mut best = TopK::new(top_k);

    match &inner.index {
        Some(index) => {
            let leaves = select_probe_leaves(index, query, kind);
            for (leaf, centroid_distance) in leaves {
                if should_skip_leaf(index, leaf, centroid_distance, &best) {
                    continue;
                }

                let start = index.list_offsets[leaf];
                let end = index.list_offsets[leaf + 1];
                if start < end {
                    scan_range_generic(&inner.ids, &inner.vectors, start, end, query, &mut best, kind);
                }
            }
        }
        None => {
            scan_range_generic(
                &inner.ids,
                &inner.vectors,
                0,
                inner.ids.len(),
                query,
                &mut best,
                kind,
            );
        }
    }

    best.into_results()
}

fn build_index(inner: &mut Inner) {
    let num_points = inner.ids.len();
    if num_points <= SMALL_DATASET_EXACT_THRESHOLD {
        inner.index = None;
        inner.dirty = false;
        return;
    }

    let kind = selected_distance_impl();
    let sample = sample_points(&inner.vectors, num_points, SAMPLE_SIZE.min(num_points));
    let sample_points_count = sample.len() / DIM;

    let l1_centroids = train_kmeans(&sample, sample_points_count, L1_CLUSTERS, L1_ITERS, kind);

    let sample_l1_assignments =
        assign_points_to_centroids(&sample, sample_points_count, &l1_centroids, L1_CLUSTERS, kind);
    let mut l1_counts = vec![0usize; L1_CLUSTERS];
    for &cluster in &sample_l1_assignments {
        l1_counts[cluster] += 1;
    }

    let mut per_l1_samples: Vec<Vec<f32>> = l1_counts
        .iter()
        .map(|&count| Vec::with_capacity(count * DIM))
        .collect();

    for (point_idx, &cluster) in sample_l1_assignments.iter().enumerate() {
        let start = point_idx * DIM;
        per_l1_samples[cluster].extend_from_slice(&sample[start..start + DIM]);
    }

    let l2_blocks: Vec<Vec<f32>> = (0..L1_CLUSTERS)
        .into_par_iter()
        .map(|l1| {
            let points = &per_l1_samples[l1];
            if points.is_empty() {
                let mut repeated = vec![0.0f32; L2_CLUSTERS * DIM];
                let parent = &l1_centroids[l1 * DIM..(l1 + 1) * DIM];
                for centroid in repeated.chunks_exact_mut(DIM) {
                    centroid.copy_from_slice(parent);
                }
                repeated
            } else {
                train_kmeans(points, points.len() / DIM, L2_CLUSTERS, L2_ITERS, kind)
            }
        })
        .collect();

    let mut leaf_centroids = vec![0.0f32; LEAF_CLUSTERS * DIM];
    for (l1, block) in l2_blocks.into_iter().enumerate() {
        let dst_start = l1 * L2_CLUSTERS * DIM;
        leaf_centroids[dst_start..dst_start + L2_CLUSTERS * DIM].copy_from_slice(&block);
    }

    let (assignments, list_offsets, leaf_radii) =
        assign_all_points_to_leaves(&inner.vectors, num_points, &l1_centroids, &leaf_centroids, kind);
    reorder_vectors(inner, &assignments, &list_offsets);

    inner.index = Some(HierarchicalIndex {
        list_offsets,
        leaf_centroids,
        leaf_radii,
    });
    inner.dirty = false;
}

fn sample_points(vectors: &[f32], num_points: usize, sample_points: usize) -> Vec<f32> {
    let sample_points = sample_points.min(num_points);
    if sample_points == num_points {
        return vectors.to_vec();
    }

    let mut sample = Vec::with_capacity(sample_points * DIM);
    for i in 0..sample_points {
        let numerator = (2 * i + 1) as u64 * num_points as u64;
        let denominator = (2 * sample_points) as u64;
        let point_idx = ((numerator / denominator) as usize).min(num_points - 1);
        let start = point_idx * DIM;
        sample.extend_from_slice(&vectors[start..start + DIM]);
    }
    sample
}

fn train_kmeans(
    points: &[f32],
    num_points: usize,
    k: usize,
    iterations: usize,
    kind: DistanceImpl,
) -> Vec<f32> {
    debug_assert_eq!(points.len(), num_points * DIM);

    if num_points == 0 {
        return vec![0.0; k * DIM];
    }

    if num_points <= k {
        let mut centroids = vec![0.0f32; k * DIM];
        for centroid_idx in 0..k {
            let src_idx = centroid_idx % num_points;
            unsafe {
                ptr::copy_nonoverlapping(
                    points.as_ptr().add(src_idx * DIM),
                    centroids.as_mut_ptr().add(centroid_idx * DIM),
                    DIM,
                );
            }
        }
        return centroids;
    }

    let mut centroids = initialize_centroids(points, num_points, k, kind);

    for _ in 0..iterations {
        let zero = || (vec![0.0f32; k * DIM], vec![0usize; k]);
        let (sums, counts) = points
            .par_chunks(TRAIN_CHUNK_POINTS * DIM)
            .map(|chunk| {
                let mut local_sums = vec![0.0f32; k * DIM];
                let mut local_counts = vec![0usize; k];

                for point in chunk.chunks_exact(DIM) {
                    let (best_cluster, _) = nearest_centroid_ptr(point.as_ptr(), centroids.as_ptr(), k, kind);
                    local_counts[best_cluster] += 1;
                    let dst = &mut local_sums[best_cluster * DIM..(best_cluster + 1) * DIM];
                    for d in 0..DIM {
                        dst[d] += point[d];
                    }
                }

                (local_sums, local_counts)
            })
            .reduce(zero, |mut left, right| {
                for (a, b) in left.0.iter_mut().zip(right.0) {
                    *a += b;
                }
                for (a, b) in left.1.iter_mut().zip(right.1) {
                    *a += b;
                }
                left
            });

        for cluster in 0..k {
            let dst = &mut centroids[cluster * DIM..(cluster + 1) * DIM];
            if counts[cluster] == 0 {
                let src_idx = ((cluster * num_points) / k).min(num_points - 1);
                unsafe {
                    ptr::copy_nonoverlapping(points.as_ptr().add(src_idx * DIM), dst.as_mut_ptr(), DIM);
                }
                continue;
            }

            let inv = 1.0f32 / counts[cluster] as f32;
            for d in 0..DIM {
                dst[d] = sums[cluster * DIM + d] * inv;
            }
        }
    }

    centroids
}

fn initialize_centroids(points: &[f32], num_points: usize, k: usize, kind: DistanceImpl) -> Vec<f32> {
    let mut centroids = vec![0.0f32; k * DIM];
    let mut best_distances = vec![f32::INFINITY; num_points];
    let mut chosen_idx = num_points / 2;

    for centroid_idx in 0..k {
        unsafe {
            ptr::copy_nonoverlapping(
                points.as_ptr().add(chosen_idx * DIM),
                centroids.as_mut_ptr().add(centroid_idx * DIM),
                DIM,
            );
        }

        let centroid_ptr = unsafe { centroids.as_ptr().add(centroid_idx * DIM) };
        let mut farthest_idx = 0usize;
        let mut farthest_distance = f32::NEG_INFINITY;

        for point_idx in 0..num_points {
            let point_ptr = unsafe { points.as_ptr().add(point_idx * DIM) };
            let distance = unsafe { l2_distance_squared_128_ptr(kind, point_ptr, centroid_ptr) };
            if distance < best_distances[point_idx] {
                best_distances[point_idx] = distance;
            }
            if best_distances[point_idx] > farthest_distance {
                farthest_distance = best_distances[point_idx];
                farthest_idx = point_idx;
            }
        }

        chosen_idx = farthest_idx;
    }

    centroids
}

fn assign_points_to_centroids(
    points: &[f32],
    num_points: usize,
    centroids: &[f32],
    k: usize,
    kind: DistanceImpl,
) -> Vec<usize> {
    let mut assignments = vec![0usize; num_points];
    for point_idx in 0..num_points {
        let point_ptr = unsafe { points.as_ptr().add(point_idx * DIM) };
        assignments[point_idx] = nearest_centroid_ptr(point_ptr, centroids.as_ptr(), k, kind).0;
    }
    assignments
}

fn assign_all_points_to_leaves(
    vectors: &[f32],
    num_points: usize,
    l1_centroids: &[f32],
    leaf_centroids: &[f32],
    kind: DistanceImpl,
) -> (Vec<u16>, Vec<usize>, Vec<f32>) {
    let mut assignments = vec![0u16; num_points];
    let (counts, leaf_radii) = assignments
        .par_chunks_mut(ASSIGN_CHUNK_POINTS)
        .enumerate()
        .map(|(chunk_idx, chunk)| {
            let mut local_counts = vec![0usize; LEAF_CLUSTERS];
            let mut local_radii = vec![0.0f32; LEAF_CLUSTERS];
            let start_idx = chunk_idx * ASSIGN_CHUNK_POINTS;

            for (offset, slot) in chunk.iter_mut().enumerate() {
                let point_idx = start_idx + offset;
                let point_ptr = unsafe { vectors.as_ptr().add(point_idx * DIM) };
                let (l1, _) = nearest_centroid_ptr(point_ptr, l1_centroids.as_ptr(), L1_CLUSTERS, kind);
                let l2_ptr = unsafe { leaf_centroids.as_ptr().add(l1 * L2_CLUSTERS * DIM) };
                let (l2, residual_sq) = nearest_centroid_ptr(point_ptr, l2_ptr, L2_CLUSTERS, kind);
                let leaf = l1 * L2_CLUSTERS + l2;
                *slot = leaf as u16;
                local_counts[leaf] += 1;
                let residual = residual_sq.max(0.0).sqrt();
                if residual > local_radii[leaf] {
                    local_radii[leaf] = residual;
                }
            }

            (local_counts, local_radii)
        })
        .reduce(
            || (vec![0usize; LEAF_CLUSTERS], vec![0.0f32; LEAF_CLUSTERS]),
            |mut left, right| {
                for (a, b) in left.0.iter_mut().zip(right.0) {
                    *a += b;
                }
                for (a, b) in left.1.iter_mut().zip(right.1) {
                    if b > *a {
                        *a = b;
                    }
                }
                left
            },
        );

    let mut offsets = vec![0usize; LEAF_CLUSTERS + 1];
    for leaf in 0..LEAF_CLUSTERS {
        offsets[leaf + 1] = offsets[leaf] + counts[leaf];
    }

    (assignments, offsets, leaf_radii)
}

fn reorder_vectors(inner: &mut Inner, assignments: &[u16], offsets: &[usize]) {
    let num_points = inner.ids.len();
    let mut next_positions = offsets[..LEAF_CLUSTERS].to_vec();
    let mut reordered_ids = vec![0u64; num_points];
    let mut reordered_vectors = vec![0.0f32; num_points * DIM];

    for (point_idx, &leaf) in assignments.iter().enumerate() {
        let leaf = leaf as usize;
        let dst_idx = next_positions[leaf];
        next_positions[leaf] += 1;

        reordered_ids[dst_idx] = inner.ids[point_idx];
        unsafe {
            ptr::copy_nonoverlapping(
                inner.vectors.as_ptr().add(point_idx * DIM),
                reordered_vectors.as_mut_ptr().add(dst_idx * DIM),
                DIM,
            );
        }
    }

    inner.ids = reordered_ids;
    inner.vectors = reordered_vectors;
}

fn select_probe_leaves(index: &HierarchicalIndex, query: &[f32], kind: DistanceImpl) -> Vec<(usize, f32)> {
    select_best_centroids(
        query.as_ptr(),
        index.leaf_centroids.as_ptr(),
        LEAF_CLUSTERS,
        PROBE_LEAVES,
        kind,
    )
}

#[inline(always)]
fn should_skip_leaf(index: &HierarchicalIndex, leaf: usize, centroid_distance_sq: f32, best: &TopK) -> bool {
    if !best.is_full() {
        return false;
    }

    let lower_bound = (centroid_distance_sq.max(0.0).sqrt() - index.leaf_radii[leaf]).max(0.0);
    lower_bound * lower_bound >= best.worst_distance
}

fn select_best_centroids(
    point_ptr: *const f32,
    centroids_ptr: *const f32,
    total: usize,
    take: usize,
    kind: DistanceImpl,
) -> Vec<(usize, f32)> {
    let mut best = BestLeaves::new(take.min(total));

    for idx in 0..total {
        let centroid_ptr = unsafe { centroids_ptr.add(idx * DIM) };
        let distance = unsafe { l2_distance_squared_128_ptr(kind, point_ptr, centroid_ptr) };
        best.consider(idx, distance);
    }

    best.into_sorted_pairs()
}

#[inline(always)]
fn nearest_centroid_ptr(
    point_ptr: *const f32,
    centroids_ptr: *const f32,
    count: usize,
    kind: DistanceImpl,
) -> (usize, f32) {
    let mut best_idx = 0usize;
    let mut best_distance = f32::INFINITY;

    for idx in 0..count {
        let centroid_ptr = unsafe { centroids_ptr.add(idx * DIM) };
        let distance = unsafe { l2_distance_squared_128_ptr(kind, point_ptr, centroid_ptr) };
        if distance < best_distance {
            best_distance = distance;
            best_idx = idx;
        }
    }

    (best_idx, best_distance)
}

fn scan_range_generic(
    ids: &[u64],
    vectors: &[f32],
    start: usize,
    end: usize,
    query: &[f32],
    best: &mut TopK,
    kind: DistanceImpl,
) {
    let query_ptr = query.as_ptr();
    let mut vector_ptr = unsafe { vectors.as_ptr().add(start * DIM) };

    for &id in &ids[start..end] {
        let distance = unsafe { l2_distance_squared_128_ptr(kind, query_ptr, vector_ptr) };
        best.consider(id, distance);
        vector_ptr = unsafe { vector_ptr.add(DIM) };
    }
}

#[cfg(target_arch = "x86_64")]
struct QueryRegs512 {
    q0: __m512,
    q1: __m512,
    q2: __m512,
    q3: __m512,
    q4: __m512,
    q5: __m512,
    q6: __m512,
    q7: __m512,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn search_inner_avx512(inner: &Inner, query: &[f32], top_k: usize) -> Vec<SearchResult> {
    let mut best = TopK::new(top_k);
    let query_regs = load_query_regs_avx512(query.as_ptr());

    match &inner.index {
        Some(index) => {
            let leaves = select_probe_leaves_avx512(index, &query_regs);
            for (leaf, centroid_distance) in leaves {
                if should_skip_leaf(index, leaf, centroid_distance, &best) {
                    continue;
                }

                let start = index.list_offsets[leaf];
                let end = index.list_offsets[leaf + 1];
                if start < end {
                    scan_range_avx512(&inner.ids, &inner.vectors, start, end, &query_regs, &mut best);
                }
            }
        }
        None => {
            scan_range_avx512(
                &inner.ids,
                &inner.vectors,
                0,
                inner.ids.len(),
                &query_regs,
                &mut best,
            );
        }
    }

    best.into_results()
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn load_query_regs_avx512(query_ptr: *const f32) -> QueryRegs512 {
    QueryRegs512 {
        q0: _mm512_loadu_ps(query_ptr.add(0)),
        q1: _mm512_loadu_ps(query_ptr.add(16)),
        q2: _mm512_loadu_ps(query_ptr.add(32)),
        q3: _mm512_loadu_ps(query_ptr.add(48)),
        q4: _mm512_loadu_ps(query_ptr.add(64)),
        q5: _mm512_loadu_ps(query_ptr.add(80)),
        q6: _mm512_loadu_ps(query_ptr.add(96)),
        q7: _mm512_loadu_ps(query_ptr.add(112)),
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn distance_to_query_avx512(query: &QueryRegs512, ptr: *const f32) -> f32 {
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();

    macro_rules! accum16 {
        ($offset:expr, $q:expr, $acc:ident) => {{
            let v = _mm512_loadu_ps(ptr.add($offset));
            let diff = _mm512_sub_ps(v, $q);
            $acc = _mm512_fmadd_ps(diff, diff, $acc);
        }};
    }

    accum16!(0, query.q0, acc0);
    accum16!(16, query.q1, acc1);
    accum16!(32, query.q2, acc0);
    accum16!(48, query.q3, acc1);
    accum16!(64, query.q4, acc0);
    accum16!(80, query.q5, acc1);
    accum16!(96, query.q6, acc0);
    accum16!(112, query.q7, acc1);

    _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)).max(0.0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn select_probe_leaves_avx512(index: &HierarchicalIndex, query: &QueryRegs512) -> Vec<(usize, f32)> {
    select_best_centroids_avx512(index.leaf_centroids.as_ptr(), LEAF_CLUSTERS, PROBE_LEAVES, query)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn select_best_centroids_avx512(
    centroids_ptr: *const f32,
    total: usize,
    take: usize,
    query: &QueryRegs512,
) -> Vec<(usize, f32)> {
    let mut best = BestLeaves::new(take.min(total));
    let mut centroid_ptr = centroids_ptr;

    for idx in 0..total {
        let distance = distance_to_query_avx512(query, centroid_ptr);
        best.consider(idx, distance);
        centroid_ptr = centroid_ptr.add(DIM);
    }

    best.into_sorted_pairs()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scan_range_avx512(
    ids: &[u64],
    vectors: &[f32],
    start: usize,
    end: usize,
    query: &QueryRegs512,
    best: &mut TopK,
) {
    let mut vector_ptr = vectors.as_ptr().add(start * DIM);

    for &id in &ids[start..end] {
        let distance = distance_to_query_avx512(query, vector_ptr);
        best.consider(id, distance);
        vector_ptr = vector_ptr.add(DIM);
    }
}
