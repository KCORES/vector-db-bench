use crate::api::*;
use crate::distance;
use parking_lot::{Mutex, RwLock};
use rayon::prelude::*;
use rayon::ThreadPoolBuilder;
use std::cmp::Ordering;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Once};

const DIM: usize = 128;
const SMALL_EXACT_THRESHOLD: usize = 50_000;

const SAMPLE_SIZE: usize = 65_536;
const COARSE_K: usize = 512;
const SUB_K: usize = 32;
const NUM_LISTS: usize = COARSE_K * SUB_K;
const COARSE_PROBE: usize = 16;
const LIST_PROBE: usize = 192;
const COARSE_ITERS: usize = 8;
const SUB_ITERS: usize = 6;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct AlignedVector([f32; DIM]);

impl AlignedVector {
    #[inline]
    fn from_slice(slice: &[f32]) -> Option<Self> {
        if slice.len() != DIM {
            return None;
        }

        let mut data = [0.0f32; DIM];
        data.copy_from_slice(slice);
        Some(Self(data))
    }

    #[inline]
    fn zeroed() -> Self {
        Self([0.0; DIM])
    }

    #[inline(always)]
    fn as_ptr(&self) -> *const f32 {
        self.0.as_ptr()
    }
}

#[derive(Default)]
struct RawStorage {
    ids: Vec<u64>,
    vectors: Vec<AlignedVector>,
}

impl RawStorage {
    #[inline]
    fn len(&self) -> usize {
        self.ids.len()
    }
}

struct Index {
    offsets: Vec<usize>,
    ids: Vec<u64>,
    vectors: Vec<AlignedVector>,
    residuals: Vec<f32>,
    coarse_centroids: Vec<AlignedVector>,
    sub_centroids: Vec<AlignedVector>,
    list_radii: Vec<f32>,
}

pub struct VectorDB {
    raw: RwLock<RawStorage>,
    index: RwLock<Option<Arc<Index>>>,
    build_lock: Mutex<()>,
    dirty: AtomicBool,
    count: AtomicUsize,
}

impl VectorDB {
    pub fn new() -> Self {
        static RAYON_INIT: Once = Once::new();
        RAYON_INIT.call_once(|| {
            let _ = ThreadPoolBuilder::new().num_threads(4).build_global();
        });

        Self {
            raw: RwLock::new(RawStorage::default()),
            index: RwLock::new(None),
            build_lock: Mutex::new(()),
            dirty: AtomicBool::new(false),
            count: AtomicUsize::new(0),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let Some(vector) = AlignedVector::from_slice(&vector) else {
            return;
        };

        {
            let mut raw = self.raw.write();
            raw.ids.push(id);
            raw.vectors.push(vector);
        }

        self.count.fetch_add(1, AtomicOrdering::Release);
        self.dirty.store(true, AtomicOrdering::Release);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        if vectors.is_empty() {
            return 0;
        }

        let mut ids = Vec::with_capacity(vectors.len());
        let mut packed = Vec::with_capacity(vectors.len());

        for (id, vector) in vectors {
            if let Some(vector) = AlignedVector::from_slice(&vector) {
                ids.push(id);
                packed.push(vector);
            }
        }

        let inserted = ids.len();
        if inserted == 0 {
            return 0;
        }

        {
            let mut raw = self.raw.write();
            raw.ids.reserve(inserted);
            raw.vectors.reserve(inserted);
            raw.ids.extend(ids);
            raw.vectors.extend(packed);
        }

        self.count.fetch_add(inserted, AtomicOrdering::Release);
        self.dirty.store(true, AtomicOrdering::Release);
        inserted
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        if top_k == 0 {
            return Vec::new();
        }

        let Some(query) = AlignedVector::from_slice(vector) else {
            return Vec::new();
        };

        let total = self.count.load(AtomicOrdering::Acquire);
        if total == 0 {
            return Vec::new();
        }

        let top_k = top_k as usize;

        if total <= SMALL_EXACT_THRESHOLD {
            let raw = self.raw.read();
            return exact_search(&raw.ids, &raw.vectors, &query, top_k);
        }

        if self.dirty.load(AtomicOrdering::Acquire) {
            self.ensure_index();
        }

        let index = { self.index.read().as_ref().cloned() };
        if let Some(index) = index {
            indexed_search(&index, &query, top_k)
        } else {
            let raw = self.raw.read();
            exact_search(&raw.ids, &raw.vectors, &query, top_k)
        }
    }

    fn ensure_index(&self) {
        if !self.dirty.load(AtomicOrdering::Acquire) && self.index.read().is_some() {
            return;
        }

        let total = self.count.load(AtomicOrdering::Acquire);
        if total == 0 || total <= SMALL_EXACT_THRESHOLD {
            return;
        }

        let _guard = self.build_lock.lock();

        if !self.dirty.load(AtomicOrdering::Acquire) && self.index.read().is_some() {
            return;
        }

        let raw = self.raw.read();
        let index = build_index(&raw);
        drop(raw);

        *self.index.write() = Some(Arc::new(index));
        self.dirty.store(false, AtomicOrdering::Release);
    }
}

#[derive(Clone, Copy)]
struct Candidate {
    id: u64,
    distance2: f32,
}

struct TopKBuffer {
    entries: Vec<Candidate>,
    capacity: usize,
    worst_idx: usize,
}

impl TopKBuffer {
    #[inline]
    fn new(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
            capacity,
            worst_idx: 0,
        }
    }

    #[inline]
    fn is_full(&self) -> bool {
        self.capacity > 0 && self.entries.len() == self.capacity
    }

    #[inline]
    fn worst_distance2(&self) -> f32 {
        if self.is_full() {
            self.entries[self.worst_idx].distance2
        } else {
            f32::INFINITY
        }
    }

    #[inline]
    fn consider(&mut self, id: u64, distance2: f32) {
        if self.capacity == 0 {
            return;
        }

        if self.entries.len() < self.capacity {
            self.entries.push(Candidate { id, distance2 });
            if self.entries.len() == self.capacity {
                self.recompute_worst();
            }
            return;
        }

        let worst = self.entries[self.worst_idx];
        if distance2 < worst.distance2 || (distance2 == worst.distance2 && id < worst.id) {
            self.entries[self.worst_idx] = Candidate { id, distance2 };
            self.recompute_worst();
        }
    }

    #[inline]
    fn recompute_worst(&mut self) {
        if self.entries.is_empty() {
            self.worst_idx = 0;
            return;
        }

        let mut worst_idx = 0usize;
        let mut worst = self.entries[0];

        for (idx, &entry) in self.entries.iter().enumerate().skip(1) {
            if entry.distance2 > worst.distance2
                || (entry.distance2 == worst.distance2 && entry.id > worst.id)
            {
                worst = entry;
                worst_idx = idx;
            }
        }

        self.worst_idx = worst_idx;
    }

    fn into_results(mut self) -> Vec<SearchResult> {
        self.entries.sort_by(|a, b| {
            a.distance2
                .partial_cmp(&b.distance2)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.id.cmp(&b.id))
        });

        self.entries
            .into_iter()
            .map(|entry| SearchResult {
                id: entry.id,
                distance: (entry.distance2.max(0.0) as f64).sqrt(),
            })
            .collect()
    }
}

#[derive(Clone, Copy, Default)]
struct ProbeList {
    list_id: u16,
    centroid_distance: f32,
    centroid_distance2: f32,
    lower_bound2: f32,
}

#[inline(always)]
fn bounded_distance(query_ptr: *const f32, vector_ptr: *const f32, cutoff: f32) -> f32 {
    if cutoff.is_finite() {
        distance::l2_distance_squared_128_cutoff(query_ptr, vector_ptr, cutoff)
    } else {
        distance::l2_distance_squared_128(query_ptr, vector_ptr)
    }
}

#[inline(always)]
fn lower_bound2_from_radius(centroid_distance: f32, radius: f32) -> f32 {
    let lower = (centroid_distance - radius).max(0.0);
    lower * lower
}

#[inline]
fn exact_search(
    ids: &[u64],
    vectors: &[AlignedVector],
    query: &AlignedVector,
    top_k: usize,
) -> Vec<SearchResult> {
    let mut top = TopKBuffer::new(top_k.min(ids.len()));
    let query_ptr = query.as_ptr();

    for (&id, vector) in ids.iter().zip(vectors.iter()) {
        let distance2 = bounded_distance(query_ptr, vector.as_ptr(), top.worst_distance2());
        top.consider(id, distance2);
    }

    top.into_results()
}

#[inline]
fn indexed_search(index: &Index, query: &AlignedVector, top_k: usize) -> Vec<SearchResult> {
    if index.ids.is_empty() {
        return Vec::new();
    }

    let query_ptr = query.as_ptr();

    let mut coarse_distances = [f32::INFINITY; COARSE_PROBE];
    let mut coarse_ids = [0u16; COARSE_PROBE];
    let mut coarse_len = 0usize;

    for (coarse_id, centroid) in index.coarse_centroids.iter().enumerate() {
        let dist2 = distance::l2_distance_squared_128(query_ptr, centroid.as_ptr());
        insert_sorted_probe::<COARSE_PROBE>(
            &mut coarse_distances,
            &mut coarse_ids,
            &mut coarse_len,
            dist2,
            coarse_id as u16,
        );
    }

    let mut list_distances = [f32::INFINITY; LIST_PROBE];
    let mut list_ids = [0u16; LIST_PROBE];
    let mut list_len = 0usize;

    for &coarse_id in coarse_ids[..coarse_len].iter() {
        let base = coarse_id as usize * SUB_K;
        for sub in 0..SUB_K {
            let list_id = base + sub;
            if index.offsets[list_id] == index.offsets[list_id + 1] {
                continue;
            }

            let dist2 = distance::l2_distance_squared_128(query_ptr, index.sub_centroids[list_id].as_ptr());
            insert_sorted_probe::<LIST_PROBE>(
                &mut list_distances,
                &mut list_ids,
                &mut list_len,
                dist2,
                list_id as u16,
            );
        }
    }

    let mut probes = [ProbeList::default(); LIST_PROBE];
    for i in 0..list_len {
        let list_id = list_ids[i] as usize;
        let centroid_distance2 = list_distances[i];
        let centroid_distance = centroid_distance2.max(0.0).sqrt();
        probes[i] = ProbeList {
            list_id: list_ids[i],
            centroid_distance,
            centroid_distance2,
            lower_bound2: lower_bound2_from_radius(centroid_distance, index.list_radii[list_id]),
        };
    }

    probes[..list_len].sort_unstable_by(|a, b| {
        a.lower_bound2
            .partial_cmp(&b.lower_bound2)
            .unwrap_or(Ordering::Equal)
            .then_with(|| {
                a.centroid_distance2
                    .partial_cmp(&b.centroid_distance2)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| a.list_id.cmp(&b.list_id))
    });

    let mut top = TopKBuffer::new(top_k.min(index.ids.len()));

    for probe in probes[..list_len].iter() {
        let cutoff = top.worst_distance2();
        if cutoff.is_finite() && probe.lower_bound2 >= cutoff {
            break;
        }

        let list_id = probe.list_id as usize;
        let list_start = index.offsets[list_id];
        let list_end = index.offsets[list_id + 1];
        let mut scan_start = list_start;
        let mut scan_end = list_end;

        if cutoff.is_finite() {
            let margin = cutoff.sqrt();
            let min_residual = (probe.centroid_distance - margin).max(0.0);
            let max_residual = probe.centroid_distance + margin;
            let residual_slice = &index.residuals[list_start..list_end];
            scan_start = list_start + lower_bound_f32(residual_slice, min_residual);
            scan_end = list_start + upper_bound_f32(residual_slice, max_residual);
            if scan_start >= scan_end {
                continue;
            }
        }

        for pos in scan_start..scan_end {
            let distance2 = bounded_distance(query_ptr, index.vectors[pos].as_ptr(), top.worst_distance2());
            top.consider(index.ids[pos], distance2);
        }
    }

    top.into_results()
}

#[inline]
fn insert_sorted_probe<const K: usize>(
    distances: &mut [f32; K],
    indices: &mut [u16; K],
    len: &mut usize,
    distance2: f32,
    index: u16,
) {
    if *len < K {
        let mut pos = *len;
        while pos > 0
            && (distance2 < distances[pos - 1]
                || (distance2 == distances[pos - 1] && index < indices[pos - 1]))
        {
            distances[pos] = distances[pos - 1];
            indices[pos] = indices[pos - 1];
            pos -= 1;
        }
        distances[pos] = distance2;
        indices[pos] = index;
        *len += 1;
        return;
    }

    if distance2 > distances[K - 1] || (distance2 == distances[K - 1] && index >= indices[K - 1]) {
        return;
    }

    let mut pos = K - 1;
    while pos > 0
        && (distance2 < distances[pos - 1]
            || (distance2 == distances[pos - 1] && index < indices[pos - 1]))
    {
        distances[pos] = distances[pos - 1];
        indices[pos] = indices[pos - 1];
        pos -= 1;
    }
    distances[pos] = distance2;
    indices[pos] = index;
}

fn build_index(raw: &RawStorage) -> Index {
    let n = raw.len();
    if n == 0 {
        return Index {
            offsets: vec![0; NUM_LISTS + 1],
            ids: Vec::new(),
            vectors: Vec::new(),
            residuals: Vec::new(),
            coarse_centroids: Vec::new(),
            sub_centroids: Vec::new(),
            list_radii: vec![0.0; NUM_LISTS],
        };
    }

    let sample = sample_vectors(&raw.vectors);
    let coarse_centroids = train_kmeans(&sample, COARSE_K, COARSE_ITERS, 0x9E37_79B9_7F4A_7C15);

    let mut coarse_groups = vec![Vec::<AlignedVector>::new(); COARSE_K];
    for vector in &sample {
        let coarse = nearest_centroid(vector, &coarse_centroids);
        coarse_groups[coarse].push(*vector);
    }

    let mut sub_centroids = Vec::with_capacity(NUM_LISTS);
    for coarse_idx in 0..COARSE_K {
        let group = &coarse_groups[coarse_idx];
        if group.is_empty() {
            for _ in 0..SUB_K {
                sub_centroids.push(coarse_centroids[coarse_idx]);
            }
            continue;
        }

        let mut trained = train_kmeans(
            group,
            SUB_K,
            SUB_ITERS,
            0xD1B5_4A32_D192_ED03 ^ coarse_idx as u64,
        );
        if trained.len() < SUB_K {
            trained.resize(SUB_K, group[0]);
        }
        sub_centroids.extend(trained);
    }

    let assignments: Vec<u16> = raw
        .vectors
        .par_iter()
        .map(|vector| assign_vector_to_list(vector, &coarse_centroids, &sub_centroids) as u16)
        .collect();

    let mut counts = vec![0usize; NUM_LISTS];
    let mut coarse_counts = vec![0usize; COARSE_K];
    let mut sub_sums = vec![AlignedVector::zeroed(); NUM_LISTS];
    let mut coarse_sums = vec![AlignedVector::zeroed(); COARSE_K];

    for (&list_id, vector) in assignments.iter().zip(raw.vectors.iter()) {
        let list_id = list_id as usize;
        let coarse_id = list_id / SUB_K;
        counts[list_id] += 1;
        coarse_counts[coarse_id] += 1;
        add_to_sum(&mut sub_sums[list_id], vector);
        add_to_sum(&mut coarse_sums[coarse_id], vector);
    }

    let mut refined_sub_centroids = sub_centroids.clone();
    for list_id in 0..NUM_LISTS {
        if counts[list_id] > 0 {
            let inv = 1.0 / counts[list_id] as f32;
            scale_in_place(&mut sub_sums[list_id], inv);
            refined_sub_centroids[list_id] = sub_sums[list_id];
        }
    }

    let mut refined_coarse_centroids = coarse_centroids.clone();
    for coarse_id in 0..COARSE_K {
        if coarse_counts[coarse_id] > 0 {
            let inv = 1.0 / coarse_counts[coarse_id] as f32;
            scale_in_place(&mut coarse_sums[coarse_id], inv);
            refined_coarse_centroids[coarse_id] = coarse_sums[coarse_id];
        }
    }

    let mut list_radii_sq = vec![0.0f32; NUM_LISTS];
    for (&list_id, vector) in assignments.iter().zip(raw.vectors.iter()) {
        let list_id = list_id as usize;
        let dist2 =
            distance::l2_distance_squared_128(vector.as_ptr(), refined_sub_centroids[list_id].as_ptr());
        if dist2 > list_radii_sq[list_id] {
            list_radii_sq[list_id] = dist2;
        }
    }
    let list_radii: Vec<f32> = list_radii_sq
        .into_iter()
        .map(|dist2| dist2.max(0.0).sqrt())
        .collect();

    let mut offsets = vec![0usize; NUM_LISTS + 1];
    for list_id in 0..NUM_LISTS {
        offsets[list_id + 1] = offsets[list_id] + counts[list_id];
    }

    let mut cursor = offsets[..NUM_LISTS].to_vec();
    let mut ids = vec![0u64; n];
    let mut vectors = vec![AlignedVector::zeroed(); n];
    let mut residuals = vec![0.0f32; n];

    for ((&id, vector), &list_id) in raw.ids.iter().zip(raw.vectors.iter()).zip(assignments.iter()) {
        let list_id = list_id as usize;
        let pos = cursor[list_id];
        ids[pos] = id;
        vectors[pos] = *vector;
        residuals[pos] = distance::l2_distance_squared_128(vector.as_ptr(), refined_sub_centroids[list_id].as_ptr())
            .max(0.0)
            .sqrt();
        cursor[list_id] += 1;
    }

    for list_id in 0..NUM_LISTS {
        let start = offsets[list_id];
        let end = offsets[list_id + 1];
        let len = end - start;
        if len <= 1 {
            continue;
        }

        let mut order: Vec<usize> = (0..len).collect();
        order.sort_unstable_by(|&lhs, &rhs| {
            residuals[start + lhs]
                .partial_cmp(&residuals[start + rhs])
                .unwrap_or(Ordering::Equal)
                .then_with(|| ids[start + lhs].cmp(&ids[start + rhs]))
        });

        let mut sorted_ids = Vec::with_capacity(len);
        let mut sorted_vectors = Vec::with_capacity(len);
        let mut sorted_residuals = Vec::with_capacity(len);

        for idx in order {
            sorted_ids.push(ids[start + idx]);
            sorted_vectors.push(vectors[start + idx]);
            sorted_residuals.push(residuals[start + idx]);
        }

        ids[start..end].copy_from_slice(&sorted_ids);
        vectors[start..end].copy_from_slice(&sorted_vectors);
        residuals[start..end].copy_from_slice(&sorted_residuals);
    }

    Index {
        offsets,
        ids,
        vectors,
        residuals,
        coarse_centroids: refined_coarse_centroids,
        sub_centroids: refined_sub_centroids,
        list_radii,
    }
}

#[inline]
fn assign_vector_to_list(
    vector: &AlignedVector,
    coarse_centroids: &[AlignedVector],
    sub_centroids: &[AlignedVector],
) -> usize {
    let coarse = nearest_centroid(vector, coarse_centroids);
    let base = coarse * SUB_K;
    let sub = nearest_centroid(vector, &sub_centroids[base..base + SUB_K]);
    base + sub
}

fn sample_vectors(vectors: &[AlignedVector]) -> Vec<AlignedVector> {
    if vectors.len() <= SAMPLE_SIZE {
        return vectors.to_vec();
    }

    let mut sample = Vec::with_capacity(SAMPLE_SIZE);
    let step = vectors.len() as f64 / SAMPLE_SIZE as f64;
    let mut state = 0xA076_1D64_78BD_642F_u64 ^ vectors.len() as u64;

    for i in 0..SAMPLE_SIZE {
        let start = (i as f64 * step) as usize;
        let mut end = ((i as f64 + 1.0) * step) as usize;
        if end <= start {
            end = (start + 1).min(vectors.len());
        }
        if end > vectors.len() {
            end = vectors.len();
        }

        let width = (end - start).max(1);
        let offset = next_u64(&mut state) as usize % width;
        sample.push(vectors[start + offset]);
    }

    sample
}

fn train_kmeans(
    points: &[AlignedVector],
    requested_k: usize,
    iterations: usize,
    seed: u64,
) -> Vec<AlignedVector> {
    if points.is_empty() || requested_k == 0 {
        return Vec::new();
    }

    let actual_k = requested_k.min(points.len());
    let mut centroids = init_kmeans_plus_plus(points, actual_k, seed);
    let mut counts = vec![0usize; actual_k];
    let mut sums = vec![AlignedVector::zeroed(); actual_k];
    let mut state = seed ^ 0x517C_C1B7_2722_0A95;

    for _ in 0..iterations {
        counts.fill(0);
        sums.fill(AlignedVector::zeroed());

        for point in points {
            let cluster = nearest_centroid(point, &centroids);
            counts[cluster] += 1;
            add_to_sum(&mut sums[cluster], point);
        }

        for cluster in 0..actual_k {
            if counts[cluster] == 0 {
                centroids[cluster] = points[next_u64(&mut state) as usize % points.len()];
                continue;
            }

            let inv = 1.0 / counts[cluster] as f32;
            scale_in_place(&mut sums[cluster], inv);
            centroids[cluster] = sums[cluster];
        }
    }

    if actual_k < requested_k {
        centroids.resize(requested_k, centroids[0]);
    }

    centroids
}

fn init_kmeans_plus_plus(points: &[AlignedVector], k: usize, seed: u64) -> Vec<AlignedVector> {
    let mut centroids = Vec::with_capacity(k);
    let mut state = seed ^ 0xE703_7ED1_A0B4_28DB;

    let first = next_u64(&mut state) as usize % points.len();
    centroids.push(points[first]);

    if k == 1 {
        return centroids;
    }

    let mut nearest_distances = vec![0.0f32; points.len()];
    let first_ptr = centroids[0].as_ptr();
    for (idx, point) in points.iter().enumerate() {
        nearest_distances[idx] = distance::l2_distance_squared_128(point.as_ptr(), first_ptr);
    }

    while centroids.len() < k {
        let total_weight: f64 = nearest_distances.iter().map(|&v| v as f64).sum();
        let next_index = if total_weight <= f64::EPSILON {
            next_u64(&mut state) as usize % points.len()
        } else {
            choose_weighted_index(&nearest_distances, total_weight, &mut state)
        };

        let centroid = points[next_index];
        let centroid_ptr = centroid.as_ptr();
        for (idx, point) in points.iter().enumerate() {
            let dist2 = distance::l2_distance_squared_128(point.as_ptr(), centroid_ptr);
            if dist2 < nearest_distances[idx] {
                nearest_distances[idx] = dist2;
            }
        }

        centroids.push(centroid);
    }

    centroids
}

#[inline]
fn choose_weighted_index(weights: &[f32], total_weight: f64, state: &mut u64) -> usize {
    let threshold = next_f64(state) * total_weight;
    let mut cumulative = 0.0f64;

    for (idx, &weight) in weights.iter().enumerate() {
        cumulative += weight as f64;
        if cumulative >= threshold {
            return idx;
        }
    }

    weights.len().saturating_sub(1)
}

#[inline(always)]
fn nearest_centroid(vector: &AlignedVector, centroids: &[AlignedVector]) -> usize {
    let vector_ptr = vector.as_ptr();
    let mut best_idx = 0usize;
    let mut best_dist = f32::INFINITY;

    for (idx, centroid) in centroids.iter().enumerate() {
        let dist2 = distance::l2_distance_squared_128(vector_ptr, centroid.as_ptr());
        if dist2 < best_dist {
            best_dist = dist2;
            best_idx = idx;
        }
    }

    best_idx
}

#[inline(always)]
fn lower_bound_f32(values: &[f32], target: f32) -> usize {
    let mut left = 0usize;
    let mut right = values.len();
    while left < right {
        let mid = (left + right) >> 1;
        if values[mid] < target {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    left
}

#[inline(always)]
fn upper_bound_f32(values: &[f32], target: f32) -> usize {
    let mut left = 0usize;
    let mut right = values.len();
    while left < right {
        let mid = (left + right) >> 1;
        if values[mid] <= target {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    left
}

#[inline(always)]
fn add_to_sum(sum: &mut AlignedVector, vector: &AlignedVector) {
    for dim in 0..DIM {
        sum.0[dim] += vector.0[dim];
    }
}

#[inline(always)]
fn scale_in_place(vector: &mut AlignedVector, factor: f32) {
    for dim in 0..DIM {
        vector.0[dim] *= factor;
    }
}

#[inline(always)]
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline(always)]
fn next_f64(state: &mut u64) -> f64 {
    const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
    ((next_u64(state) >> 11) as f64) * SCALE
}
