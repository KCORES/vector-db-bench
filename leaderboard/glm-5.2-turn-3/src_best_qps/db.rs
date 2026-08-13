use crate::api::*;
use crate::distance;
use parking_lot::RwLock;
use std::cmp::Ordering;

const DIM: usize = 128;
const NLIST: usize = 512;
const NPROBE: usize = 16;

struct IVFIndex {
    centroids: Vec<f32>,
    sorted_data: Vec<f32>,
    sorted_ids: Vec<u64>,
    cluster_offsets: Vec<usize>,
    nlist: usize,
}

struct Inner {
    data: Vec<f32>,
    ids: Vec<u64>,
    index: Option<IVFIndex>,
    indexed_count: usize,
}

pub struct VectorDB {
    inner: RwLock<Inner>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(Inner {
                data: Vec::with_capacity(1_000_000 * DIM),
                ids: Vec::with_capacity(1_000_000),
                index: None,
                indexed_count: 0,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write();
        inner.data.extend_from_slice(&vector);
        inner.ids.push(id);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut inner = self.inner.write();
        inner.data.reserve(count * DIM);
        inner.ids.reserve(count);
        for (id, vector) in vectors {
            inner.data.extend_from_slice(&vector);
            inner.ids.push(id);
        }
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let needs_build = {
            let inner = self.inner.read();
            inner.index.is_none() || inner.indexed_count != inner.ids.len()
        };
        if needs_build {
            let mut inner = self.inner.write();
            if inner.index.is_none() || inner.indexed_count != inner.ids.len() {
                build_index(&mut inner);
            }
        }

        let inner = self.inner.read();
        let n = inner.ids.len();
        if n == 0 {
            return Vec::new();
        }
        let k = (top_k as usize).min(n);

        if let Some(ref index) = inner.index {
            search_ivf(index, query, k)
        } else {
            search_brute_force(&inner.data, &inner.ids, query, k)
        }
    }
}

// ── Index building ──────────────────────────────────────────────────

fn build_index(inner: &mut Inner) {
    let n = inner.ids.len();
    if n == 0 {
        return;
    }
    let dim = DIM;
    let nlist = NLIST.min(n);

    // Step 1: Select initial centroids (evenly spaced samples)
    let mut centroids = vec![0.0f32; nlist * dim];
    let step = if nlist > 1 { n / nlist } else { 1 };
    for c in 0..nlist {
        let idx = (c * step).min(n - 1);
        centroids[c * dim..(c + 1) * dim]
            .copy_from_slice(&inner.data[idx * dim..(idx + 1) * dim]);
    }

    // Step 2: Assign vectors to nearest centroid
    let mut assignments = vec![0usize; n];
    assign_vectors(&mut assignments, &inner.data, &centroids, nlist);

    // Step 3: Recompute centroids as cluster means
    recompute_centroids(&mut centroids, &inner.data, &assignments, nlist, dim);

    // Step 4: Reassign with updated centroids
    assign_vectors(&mut assignments, &inner.data, &centroids, nlist);

    // Step 5: Sort data by cluster for cache-friendly scanning
    let mut cluster_counts = vec![0usize; nlist];
    for &c in &assignments {
        cluster_counts[c] += 1;
    }
    let mut cluster_offsets = vec![0usize; nlist + 1];
    for c in 0..nlist {
        cluster_offsets[c + 1] = cluster_offsets[c] + cluster_counts[c];
    }

    let mut sorted_data = vec![0.0f32; n * dim];
    let mut sorted_ids = vec![0u64; n];
    let mut write_pos = cluster_offsets.clone();
    for i in 0..n {
        let c = assignments[i];
        let pos = write_pos[c];
        sorted_data[pos * dim..(pos + 1) * dim]
            .copy_from_slice(&inner.data[i * dim..(i + 1) * dim]);
        sorted_ids[pos] = inner.ids[i];
        write_pos[c] += 1;
    }

    inner.index = Some(IVFIndex {
        centroids,
        sorted_data,
        sorted_ids,
        cluster_offsets,
        nlist,
    });
    inner.indexed_count = n;
}

fn assign_vectors(assignments: &mut [usize], data: &[f32], centroids: &[f32], nlist: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            unsafe { assign_vectors_avx512(assignments, data, centroids, nlist) };
            return;
        }
    }
    let dist_fn = distance::get_dist_sq_fn();
    assign_vectors_scalar(assignments, data, centroids, nlist, dist_fn);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn assign_vectors_avx512(
    assignments: &mut [usize],
    data: &[f32],
    centroids: &[f32],
    nlist: usize,
) {
    let dim = DIM;
    let n = assignments.len();
    for i in 0..n {
        let v = &data[i * dim..(i + 1) * dim];
        let mut best_dist = f32::MAX;
        let mut best_c = 0;
        for c in 0..nlist {
            let cent = &centroids[c * dim..(c + 1) * dim];
            let dist = distance::dist_sq_avx512(v, cent);
            if dist < best_dist {
                best_dist = dist;
                best_c = c;
            }
        }
        assignments[i] = best_c;
    }
}

fn assign_vectors_scalar(
    assignments: &mut [usize],
    data: &[f32],
    centroids: &[f32],
    nlist: usize,
    dist_fn: unsafe fn(&[f32], &[f32]) -> f32,
) {
    let dim = DIM;
    let n = assignments.len();
    for i in 0..n {
        let v = &data[i * dim..(i + 1) * dim];
        let mut best_dist = f32::MAX;
        let mut best_c = 0;
        for c in 0..nlist {
            let cent = &centroids[c * dim..(c + 1) * dim];
            let dist = unsafe { dist_fn(v, cent) };
            if dist < best_dist {
                best_dist = dist;
                best_c = c;
            }
        }
        assignments[i] = best_c;
    }
}

fn recompute_centroids(
    centroids: &mut [f32],
    data: &[f32],
    assignments: &[usize],
    nlist: usize,
    dim: usize,
) {
    let n = assignments.len();
    let mut sums = vec![0.0f32; nlist * dim];
    let mut counts = vec![0u32; nlist];
    for i in 0..n {
        let c = assignments[i];
        let v = &data[i * dim..(i + 1) * dim];
        let s = &mut sums[c * dim..(c + 1) * dim];
        for j in 0..dim {
            s[j] += v[j];
        }
        counts[c] += 1;
    }
    for c in 0..nlist {
        if counts[c] > 0 {
            let inv = 1.0 / counts[c] as f32;
            for j in 0..dim {
                centroids[c * dim + j] = sums[c * dim + j] * inv;
            }
        }
    }
}

// ── Search ──────────────────────────────────────────────────────────

fn search_ivf(index: &IVFIndex, query: &[f32], k: usize) -> Vec<SearchResult> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return unsafe { search_ivf_avx512(index, query, k) };
        }
    }
    search_ivf_scalar(index, query, k)
}

/// AVX-512 IVF search with inlined distance computation and bounded top-k.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn search_ivf_avx512(index: &IVFIndex, query: &[f32], k: usize) -> Vec<SearchResult> {
    let dim = DIM;
    let nprobe = NPROBE.min(index.nlist);

    // Find nprobe nearest centroids (stack-allocated)
    let mut cent_dists = [(0.0f32, 0usize); NLIST];
    for c in 0..index.nlist {
        let cent = &index.centroids[c * dim..(c + 1) * dim];
        cent_dists[c] = (distance::dist_sq_avx512(query, cent), c);
    }
    cent_dists[..index.nlist].select_nth_unstable_by(nprobe, |a, b| {
        a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal)
    });

    // Bounded top-k: maintain a sorted array of the k smallest distances
    let mut top: Vec<(f32, usize)> = Vec::with_capacity(k);
    let mut sorted = false;

    for ci in 0..nprobe {
        let c = cent_dists[ci].1;
        let start = index.cluster_offsets[c];
        let end = index.cluster_offsets[c + 1];
        for pos in start..end {
            let v = &index.sorted_data[pos * dim..(pos + 1) * dim];
            let dist = distance::dist_sq_avx512(query, v);

            if top.len() < k {
                top.push((dist, pos));
                if top.len() == k {
                    top.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
                    sorted = true;
                }
            } else if dist < top[k - 1].0 {
                let mut lo = 0;
                let mut hi = k;
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if top[mid].0 < dist {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                for j in (lo + 1..k).rev() {
                    top[j] = top[j - 1];
                }
                top[lo] = (dist, pos);
            }
        }
    }

    if !sorted {
        top.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    }

    top.into_iter()
        .map(|(d, pos)| SearchResult {
            id: index.sorted_ids[pos],
            distance: (d.max(0.0) as f64).sqrt(),
        })
        .collect()
}

fn search_ivf_scalar(index: &IVFIndex, query: &[f32], k: usize) -> Vec<SearchResult> {
    let dim = DIM;
    let dist_fn = distance::get_dist_sq_fn();
    let nprobe = NPROBE.min(index.nlist);

    let mut cent_dists: Vec<(f32, usize)> = Vec::with_capacity(index.nlist);
    for c in 0..index.nlist {
        let cent = &index.centroids[c * dim..(c + 1) * dim];
        let dist = unsafe { dist_fn(query, cent) };
        cent_dists.push((dist, c));
    }
    cent_dists.select_nth_unstable_by(nprobe, |a, b| {
        a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal)
    });

    let mut dists: Vec<(f32, usize)> = Vec::new();
    for (_, c) in cent_dists[..nprobe].iter() {
        let c = *c;
        let start = index.cluster_offsets[c];
        let end = index.cluster_offsets[c + 1];
        for pos in start..end {
            let v = &index.sorted_data[pos * dim..(pos + 1) * dim];
            let dist = unsafe { dist_fn(query, v) };
            dists.push((dist, pos));
        }
    }

    if k < dists.len() {
        dists.select_nth_unstable_by(k, |a, b| {
            a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal)
        });
    }
    let end = k.min(dists.len());
    dists[..end].sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));

    dists[..end]
        .iter()
        .map(|(d, pos)| SearchResult {
            id: index.sorted_ids[*pos],
            distance: (d.max(0.0) as f64).sqrt(),
        })
        .collect()
}

fn search_brute_force(
    data: &[f32],
    ids: &[u64],
    query: &[f32],
    k: usize,
) -> Vec<SearchResult> {
    let dim = DIM;
    let n = ids.len();
    let dist_fn = distance::get_dist_sq_fn();

    let mut dists: Vec<(f32, usize)> = (0..n)
        .map(|i| {
            let start = i * dim;
            let v = &data[start..start + dim];
            let dist = unsafe { dist_fn(query, v) };
            (dist, i)
        })
        .collect();

    if k < dists.len() {
        dists.select_nth_unstable_by(k, |a, b| {
            a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal)
        });
    }
    let end = k.min(dists.len());
    dists[..end].sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));

    dists[..end]
        .iter()
        .map(|(d, i)| SearchResult {
            id: ids[*i],
            distance: (d.max(0.0) as f64).sqrt(),
        })
        .collect()
}
