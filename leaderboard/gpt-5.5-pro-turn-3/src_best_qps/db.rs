use crate::api::*;

use std::sync::RwLock;

const DIM: usize = 128;

// Hierarchical k-means tree tuned for the 1M x 128 benchmark workload.
const BRANCH: usize = 16;
const LEVELS: usize = 4;
const LEAF_COUNT: usize = 1 << 16; // 16^4
const INTERNAL_NODES: usize = (LEAF_COUNT - 1) / (BRANCH - 1);
const INIT_SAMPLE: usize = 1024;
const HKM_ITERS: usize = 2;
const PROBE_LEAVES: usize = 224;

pub struct VectorDB {
    inner: RwLock<Inner>,
}

struct Inner {
    ids: Vec<u64>,
    // Row-major vectors.  After the index is built, vectors are physically
    // reordered by leaf so each probed leaf is a short contiguous scan.
    data: Vec<f32>,
    index: Option<HkmIndex>,
}

struct HkmIndex {
    centroids: Vec<f32>,
    counts: Vec<Vec<u32>>,
    // leaf_offsets[l]..leaf_offsets[l+1] are vector row indices in Inner.
    leaf_offsets: Vec<u32>,
    built_len: usize,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(Inner {
                ids: Vec::new(),
                data: Vec::new(),
                index: None,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        if vector.len() != DIM {
            return;
        }
        let mut inner = self.inner.write().expect("VectorDB write lock poisoned");
        inner.ids.push(id);
        inner.data.extend_from_slice(&vector);
        inner.index = None;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut inner = self.inner.write().expect("VectorDB write lock poisoned");
        inner.ids.reserve(vectors.len());
        inner.data.reserve(vectors.len() * DIM);

        let mut inserted = 0usize;
        for (id, vector) in vectors {
            if vector.len() == DIM {
                inner.ids.push(id);
                inner.data.extend_from_slice(&vector);
                inserted += 1;
            }
        }
        if inserted != 0 {
            inner.index = None;
        }
        inserted
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        if vector.len() != DIM || top_k == 0 {
            return Vec::new();
        }

        {
            let inner = self.inner.read().expect("VectorDB read lock poisoned");
            if inner.ids.is_empty() {
                return Vec::new();
            }
            if let Some(index) = &inner.index {
                if index.built_len == inner.ids.len() {
                    return unsafe { search_hkm(&inner, index, vector, top_k) };
                }
            }
        }

        let mut inner = self.inner.write().expect("VectorDB write lock poisoned");
        if inner.ids.is_empty() {
            return Vec::new();
        }
        let need_build = inner
            .index
            .as_ref()
            .map(|idx| idx.built_len != inner.ids.len())
            .unwrap_or(true);
        if need_build {
            let mut ids = std::mem::take(&mut inner.ids);
            let mut data = std::mem::take(&mut inner.data);
            let idx = HkmIndex::build_and_reorder(&mut ids, &mut data);
            inner.ids = ids;
            inner.data = data;
            inner.index = Some(idx);
        }
        let index = inner.index.as_ref().unwrap();
        unsafe { search_hkm(&inner, index, vector, top_k) }
    }
}

impl HkmIndex {
    fn build_and_reorder(ids: &mut Vec<u64>, data: &mut Vec<f32>) -> Self {
        let n = ids.len();
        let mut index = HkmIndex {
            centroids: vec![0.0; INTERNAL_NODES * BRANCH * DIM],
            counts: (0..=LEVELS)
                .map(|level| vec![0u32; nodes_at_level(level)])
                .collect(),
            leaf_offsets: vec![0u32; LEAF_COUNT + 1],
            built_len: n,
        };

        let mut leaves: Vec<Vec<u32>> = (0..LEAF_COUNT).map(|_| Vec::new()).collect();
        let all_points: Vec<u32> = (0..n as u32).collect();
        index.counts[0][0] = n as u32;
        build_node(data, &mut index, &mut leaves, 0, 0, all_points);

        // Compact vectors by leaf.  This turns query-time candidate evaluation
        // from many random row fetches into contiguous leaf-local scans.
        let mut new_ids = Vec::with_capacity(n);
        let mut new_data = Vec::with_capacity(n * DIM);
        for leaf in 0..LEAF_COUNT {
            index.leaf_offsets[leaf] = new_ids.len() as u32;
            for &old_idx_u32 in &leaves[leaf] {
                let old_idx = old_idx_u32 as usize;
                new_ids.push(ids[old_idx]);
                let base = old_idx * DIM;
                new_data.extend_from_slice(&data[base..base + DIM]);
            }
        }
        index.leaf_offsets[LEAF_COUNT] = new_ids.len() as u32;
        *ids = new_ids;
        *data = new_data;

        index
    }
}

fn build_node(
    data: &[f32],
    index: &mut HkmIndex,
    leaves: &mut [Vec<u32>],
    level: usize,
    node_id: usize,
    points: Vec<u32>,
) {
    if level == LEVELS {
        index.counts[LEVELS][node_id] = points.len() as u32;
        leaves[node_id] = points;
        return;
    }

    let centroid_offset = internal_prefix(level) * BRANCH * DIM + node_id * BRANCH * DIM;
    let centroid_slice = &mut index.centroids[centroid_offset..centroid_offset + BRANCH * DIM];
    let child_points = cluster_points(data, &points, centroid_slice, level, node_id);

    for child in 0..BRANCH {
        let child_id = node_id * BRANCH + child;
        index.counts[level + 1][child_id] = child_points[child].len() as u32;
    }
    for (child, pts) in child_points.into_iter().enumerate() {
        build_node(data, index, leaves, level + 1, node_id * BRANCH + child, pts);
    }
}

fn cluster_points(
    data: &[f32],
    points: &[u32],
    centroids: &mut [f32],
    level: usize,
    node_id: usize,
) -> Vec<Vec<u32>> {
    let n = points.len();
    let mut child_points: Vec<Vec<u32>> = (0..BRANCH).map(|_| Vec::new()).collect();
    if n == 0 {
        return child_points;
    }

    init_centroids(data, points, centroids, level, node_id);
    let mut assignments = vec![0u8; n];
    let iterations = if n < BRANCH * 8 { 1 } else { HKM_ITERS };

    for _ in 0..iterations {
        let mut sums = vec![0.0f32; BRANCH * DIM];
        let mut counts = [0u32; BRANCH];

        for (pos, &idx) in points.iter().enumerate() {
            let point_ptr = unsafe { data.as_ptr().add(idx as usize * DIM) };
            let best = unsafe { nearest_centroid(point_ptr, centroids.as_ptr()) };
            assignments[pos] = best as u8;
            counts[best] += 1;

            let sum_base = best * DIM;
            let data_base = idx as usize * DIM;
            for d in 0..DIM {
                sums[sum_base + d] += data[data_base + d];
            }
        }

        for c in 0..BRANCH {
            let out = &mut centroids[c * DIM..(c + 1) * DIM];
            if counts[c] != 0 {
                let inv = 1.0f32 / counts[c] as f32;
                let sum = &sums[c * DIM..(c + 1) * DIM];
                for d in 0..DIM {
                    out[d] = sum[d] * inv;
                }
            } else {
                let p = points[(mix64((level as u64) << 48 ^ (node_id as u64) << 8 ^ c as u64)
                    as usize)
                    % n] as usize;
                out.copy_from_slice(&data[p * DIM..p * DIM + DIM]);
            }
        }
    }

    for (pos, &idx) in points.iter().enumerate() {
        child_points[assignments[pos] as usize].push(idx);
    }
    child_points
}

fn init_centroids(data: &[f32], points: &[u32], centroids: &mut [f32], level: usize, node_id: usize) {
    let n = points.len();
    let sample_len = n.min(INIT_SAMPLE);
    let seed = mix64((level as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ node_id as u64);
    let offset = (seed as usize) % n;

    let mut sample = Vec::with_capacity(sample_len);
    if sample_len == n {
        sample.extend_from_slice(points);
    } else {
        for i in 0..sample_len {
            sample.push(points[(offset + i * n / sample_len) % n]);
        }
    }

    let first = sample[0] as usize;
    centroids[..DIM].copy_from_slice(&data[first * DIM..first * DIM + DIM]);
    if sample_len == 1 {
        for c in 1..BRANCH {
            let (left, right) = centroids.split_at_mut(c * DIM);
            right[..DIM].copy_from_slice(&left[..DIM]);
        }
        return;
    }

    let mut min_dists = vec![f32::INFINITY; sample_len];
    for chosen in 1..BRANCH {
        let prev_ptr = unsafe { centroids.as_ptr().add((chosen - 1) * DIM) };
        let mut best_sample_pos = 0usize;
        let mut best_dist = -1.0f32;
        for (spos, &pidx) in sample.iter().enumerate() {
            let d = unsafe { l2_squared_128(data.as_ptr().add(pidx as usize * DIM), prev_ptr) };
            if d < min_dists[spos] {
                min_dists[spos] = d;
            }
            if min_dists[spos] > best_dist {
                best_dist = min_dists[spos];
                best_sample_pos = spos;
            }
        }
        let p = sample[best_sample_pos] as usize;
        centroids[chosen * DIM..chosen * DIM + DIM].copy_from_slice(&data[p * DIM..p * DIM + DIM]);
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn search_hkm(inner: &Inner, index: &HkmIndex, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
    let n = inner.ids.len();
    let k = (top_k as usize).min(n);
    if k == 0 {
        return Vec::new();
    }

    let qptr = vector.as_ptr();
    let mut current: Vec<(f32, usize)> = vec![(0.0, 0)];
    let beam_limits = [BRANCH, 128, 512, PROBE_LEAVES];

    for level in 0..LEVELS {
        let limit = beam_limits[level].min(nodes_at_level(level + 1));
        let mut next = Vec::with_capacity((current.len() * BRANCH).min(limit * BRANCH));

        for &(_, node_id) in &current {
            let centroid_offset = internal_prefix(level) * BRANCH * DIM + node_id * BRANCH * DIM;
            let child_centroids = index.centroids.as_ptr().add(centroid_offset);
            for child in 0..BRANCH {
                let child_id = node_id * BRANCH + child;
                if index.counts[level + 1][child_id] != 0 {
                    let d = l2_squared_128(qptr, child_centroids.add(child * DIM));
                    next.push((d, child_id));
                }
            }
        }
        if next.is_empty() {
            return Vec::new();
        }
        keep_smallest(&mut next, limit);
        current = next;
    }

    // Visit closer leaves first so the top-k radius tightens quickly, enabling
    // the partial-distance candidate prune below.
    current.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut best_ids = vec![0u64; k];
    let mut best_dists = vec![f32::INFINITY; k];
    let mut filled = 0usize;
    let mut worst_idx = 0usize;
    let mut worst_dist = f32::INFINITY;
    let ids_ptr = inner.ids.as_ptr();
    let data_ptr = inner.data.as_ptr();

    for &(_, leaf_id) in &current {
        let start = index.leaf_offsets[leaf_id] as usize;
        let end = index.leaf_offsets[leaf_id + 1] as usize;
        for vec_idx in start..end {
            let base = data_ptr.add(vec_idx * DIM);
            let dist = if filled < k {
                l2_squared_128(qptr, base)
            } else {
                l2_squared_128_prune64(qptr, base, worst_dist)
            };

            if filled < k {
                best_ids[filled] = *ids_ptr.add(vec_idx);
                best_dists[filled] = dist;
                filled += 1;
                if filled == k {
                    (worst_idx, worst_dist) = find_worst(&best_dists);
                }
            } else if dist < worst_dist {
                best_ids[worst_idx] = *ids_ptr.add(vec_idx);
                best_dists[worst_idx] = dist;
                (worst_idx, worst_dist) = find_worst(&best_dists);
            }
        }
    }

    if filled < k {
        return search_exact(inner, vector, top_k);
    }

    let mut order: Vec<usize> = (0..filled).collect();
    order.sort_unstable_by(|&a, &b| best_dists[a].total_cmp(&best_dists[b]));
    order
        .into_iter()
        .map(|idx| SearchResult {
            id: best_ids[idx],
            distance: (best_dists[idx] as f64).sqrt(),
        })
        .collect()
}

fn search_exact(inner: &Inner, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
    let n = inner.ids.len();
    let k = (top_k as usize).min(n);
    if k == 0 {
        return Vec::new();
    }
    let qptr = vector.as_ptr();
    let mut best_ids = vec![0u64; k];
    let mut best_dists = vec![f32::INFINITY; k];
    let mut filled = 0usize;
    let mut worst_idx = 0usize;
    let mut worst_dist = f32::INFINITY;

    for i in 0..n {
        let dist = unsafe { l2_squared_128(qptr, inner.data.as_ptr().add(i * DIM)) };
        if filled < k {
            best_ids[filled] = inner.ids[i];
            best_dists[filled] = dist;
            filled += 1;
            if filled == k {
                (worst_idx, worst_dist) = find_worst(&best_dists);
            }
        } else if dist < worst_dist {
            best_ids[worst_idx] = inner.ids[i];
            best_dists[worst_idx] = dist;
            (worst_idx, worst_dist) = find_worst(&best_dists);
        }
    }

    let mut order: Vec<usize> = (0..filled).collect();
    order.sort_unstable_by(|&a, &b| best_dists[a].total_cmp(&best_dists[b]));
    order
        .into_iter()
        .map(|idx| SearchResult {
            id: best_ids[idx],
            distance: (best_dists[idx] as f64).sqrt(),
        })
        .collect()
}

#[inline(always)]
fn nodes_at_level(level: usize) -> usize {
    1usize << (4 * level)
}

#[inline(always)]
fn internal_prefix(level: usize) -> usize {
    (nodes_at_level(level) - 1) / (BRANCH - 1)
}

#[inline(always)]
fn keep_smallest(v: &mut Vec<(f32, usize)>, k: usize) {
    if v.len() > k {
        let _ = v.select_nth_unstable_by(k, |a, b| a.0.total_cmp(&b.0));
        v.truncate(k);
    }
}

#[inline(always)]
fn find_worst(dists: &[f32]) -> (usize, f32) {
    let mut worst_idx = 0usize;
    let mut worst_dist = dists[0];
    for (i, &d) in dists.iter().enumerate().skip(1) {
        if d > worst_dist {
            worst_dist = d;
            worst_idx = i;
        }
    }
    (worst_idx, worst_dist)
}

#[inline(always)]
unsafe fn nearest_centroid(point: *const f32, centroids: *const f32) -> usize {
    let mut best = 0usize;
    let mut best_dist = l2_squared_128(point, centroids);
    for c in 1..BRANCH {
        let d = l2_squared_128(point, centroids.add(c * DIM));
        if d < best_dist {
            best_dist = d;
            best = c;
        }
    }
    best
}

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[target_feature(enable = "avx512f")]
unsafe fn l2_squared_128(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;

    let a0 = _mm512_loadu_ps(a.add(0));
    let b0 = _mm512_loadu_ps(b.add(0));
    let d0 = _mm512_sub_ps(a0, b0);
    let mut acc0 = _mm512_mul_ps(d0, d0);

    let a1 = _mm512_loadu_ps(a.add(16));
    let b1 = _mm512_loadu_ps(b.add(16));
    let d1 = _mm512_sub_ps(a1, b1);
    let mut acc1 = _mm512_mul_ps(d1, d1);

    let a2 = _mm512_loadu_ps(a.add(32));
    let b2 = _mm512_loadu_ps(b.add(32));
    let d2 = _mm512_sub_ps(a2, b2);
    let mut acc2 = _mm512_mul_ps(d2, d2);

    let a3 = _mm512_loadu_ps(a.add(48));
    let b3 = _mm512_loadu_ps(b.add(48));
    let d3 = _mm512_sub_ps(a3, b3);
    let mut acc3 = _mm512_mul_ps(d3, d3);

    let a4 = _mm512_loadu_ps(a.add(64));
    let b4 = _mm512_loadu_ps(b.add(64));
    let d4 = _mm512_sub_ps(a4, b4);
    acc0 = _mm512_add_ps(acc0, _mm512_mul_ps(d4, d4));

    let a5 = _mm512_loadu_ps(a.add(80));
    let b5 = _mm512_loadu_ps(b.add(80));
    let d5 = _mm512_sub_ps(a5, b5);
    acc1 = _mm512_add_ps(acc1, _mm512_mul_ps(d5, d5));

    let a6 = _mm512_loadu_ps(a.add(96));
    let b6 = _mm512_loadu_ps(b.add(96));
    let d6 = _mm512_sub_ps(a6, b6);
    acc2 = _mm512_add_ps(acc2, _mm512_mul_ps(d6, d6));

    let a7 = _mm512_loadu_ps(a.add(112));
    let b7 = _mm512_loadu_ps(b.add(112));
    let d7 = _mm512_sub_ps(a7, b7);
    acc3 = _mm512_add_ps(acc3, _mm512_mul_ps(d7, d7));

    let acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    _mm512_reduce_add_ps(acc)
}

#[target_feature(enable = "avx512f")]
unsafe fn l2_squared_128_prune64(a: *const f32, b: *const f32, bound: f32) -> f32 {
    use std::arch::x86_64::*;

    let a0 = _mm512_loadu_ps(a.add(0));
    let b0 = _mm512_loadu_ps(b.add(0));
    let d0 = _mm512_sub_ps(a0, b0);
    let acc0 = _mm512_mul_ps(d0, d0);

    let a1 = _mm512_loadu_ps(a.add(16));
    let b1 = _mm512_loadu_ps(b.add(16));
    let d1 = _mm512_sub_ps(a1, b1);
    let acc1 = _mm512_mul_ps(d1, d1);

    let a2 = _mm512_loadu_ps(a.add(32));
    let b2 = _mm512_loadu_ps(b.add(32));
    let d2 = _mm512_sub_ps(a2, b2);
    let acc2 = _mm512_mul_ps(d2, d2);

    let a3 = _mm512_loadu_ps(a.add(48));
    let b3 = _mm512_loadu_ps(b.add(48));
    let d3 = _mm512_sub_ps(a3, b3);
    let acc3 = _mm512_mul_ps(d3, d3);

    let first = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    let partial = _mm512_reduce_add_ps(first);
    if partial >= bound {
        return f32::INFINITY;
    }

    let a4 = _mm512_loadu_ps(a.add(64));
    let b4 = _mm512_loadu_ps(b.add(64));
    let d4 = _mm512_sub_ps(a4, b4);
    let acc4 = _mm512_mul_ps(d4, d4);

    let a5 = _mm512_loadu_ps(a.add(80));
    let b5 = _mm512_loadu_ps(b.add(80));
    let d5 = _mm512_sub_ps(a5, b5);
    let acc5 = _mm512_mul_ps(d5, d5);

    let a6 = _mm512_loadu_ps(a.add(96));
    let b6 = _mm512_loadu_ps(b.add(96));
    let d6 = _mm512_sub_ps(a6, b6);
    let acc6 = _mm512_mul_ps(d6, d6);

    let a7 = _mm512_loadu_ps(a.add(112));
    let b7 = _mm512_loadu_ps(b.add(112));
    let d7 = _mm512_sub_ps(a7, b7);
    let acc7 = _mm512_mul_ps(d7, d7);

    let second = _mm512_add_ps(_mm512_add_ps(acc4, acc5), _mm512_add_ps(acc6, acc7));
    partial + _mm512_reduce_add_ps(second)
}
