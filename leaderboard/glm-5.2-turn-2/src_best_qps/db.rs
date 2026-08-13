use crate::api::*;
use crate::distance;
use rayon::prelude::*;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

const NLIST: usize = 2048;
const NPROBE: usize = 32;
const RERANK_FACTOR: usize = 3;
const KMEANS_ITERS: usize = 10;
const KMEANS_SAMPLE_SIZE: usize = 100_000;

// Thread-local reusable buffer — avoids per-query allocation + page faults.
// Safe because search() is synchronous (no reentrancy on same thread).
thread_local! {
    static CAND_BUF: UnsafeCell<Vec<(i32, usize)>> =
        UnsafeCell::new(Vec::with_capacity(65536));
}

// ---------------------------------------------------------------------------
// Data structures
// ---------------------------------------------------------------------------

struct DBData {
    data: Vec<f32>,
    ids: Vec<u64>,
}

struct IVFIndex {
    data_q: Vec<u8>,
    data_f32: Vec<f32>,
    ids: Vec<u64>,
    centroids: Vec<f32>,
    offsets: Vec<usize>,
    dim: usize,
    nlist: usize,
    qmin: f32,
    qscale: f32,
    version: u64,
}

pub struct VectorDB {
    raw: RwLock<DBData>,
    index: RwLock<Option<IVFIndex>>,
    version: AtomicU64,
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

impl VectorDB {
    pub fn new() -> Self {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build_global();
        Self {
            raw: RwLock::new(DBData {
                data: Vec::new(),
                ids: Vec::new(),
            }),
            index: RwLock::new(None),
            version: AtomicU64::new(0),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut d = self.raw.write().unwrap();
        d.data.extend_from_slice(&vector);
        d.ids.push(id);
        self.version.fetch_add(1, Ordering::Release);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        if vectors.is_empty() {
            return 0;
        }
        let mut d = self.raw.write().unwrap();
        let count = vectors.len();
        let dim = if d.data.is_empty() {
            vectors[0].1.len()
        } else {
            d.data.len() / d.ids.len()
        };
        d.data.reserve(count * dim);
        d.ids.reserve(count);
        for (id, vec) in vectors {
            d.data.extend_from_slice(&vec);
            d.ids.push(id);
        }
        self.version.fetch_add(1, Ordering::Release);
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let k = top_k as usize;
        if k == 0 {
            return Vec::new();
        }

        let current_version = self.version.load(Ordering::Acquire);

        {
            let guard = self.index.read().unwrap();
            if let Some(ref idx) = *guard {
                if idx.version == current_version {
                    return search_ivf(idx, query, k);
                }
            }
        }

        {
            let mut guard = self.index.write().unwrap();
            if let Some(ref idx) = *guard {
                if idx.version == current_version {
                    return search_ivf(idx, query, k);
                }
            }
            let raw = self.raw.read().unwrap();
            let n = raw.ids.len();
            if n == 0 {
                return Vec::new();
            }
            let dim = raw.data.len() / n;
            let new_idx = build_ivf_index(&raw.data, &raw.ids, dim, n, current_version);
            let result = search_ivf(&new_idx, query, k);
            *guard = Some(new_idx);
            result
        }
    }
}

// ---------------------------------------------------------------------------
// IVF index construction
// ---------------------------------------------------------------------------

fn build_ivf_index(data: &[f32], ids: &[u64], dim: usize, n: usize, version: u64) -> IVFIndex {
    let nlist = NLIST.min(n);

    let sample_size = n.min(KMEANS_SAMPLE_SIZE);
    let sample_stride = (n / sample_size).max(1);
    let sample_indices: Vec<usize> = (0..sample_size).map(|i| i * sample_stride).collect();
    let centroids = kmeans(data, dim, &sample_indices, nlist);

    let chunk_size = 4096usize;
    let mut assignments = vec![0usize; n];
    assignments
        .par_chunks_mut(chunk_size)
        .enumerate()
        .for_each(|(chunk_idx, chunk)| {
            let base = chunk_idx * chunk_size;
            for (j, slot) in chunk.iter_mut().enumerate() {
                let i = base + j;
                if i < n {
                    let v = unsafe { data.get_unchecked(i * dim..(i + 1) * dim) };
                    *slot = distance::find_nearest_centroid(v, &centroids, nlist, dim);
                }
            }
        });

    let mut counts = vec![0usize; nlist];
    for &c in &assignments {
        counts[c] += 1;
    }
    let mut offsets = vec![0usize; nlist + 1];
    for c in 0..nlist {
        offsets[c + 1] = offsets[c] + counts[c];
    }

    let mut gmin = f32::INFINITY;
    let mut gmax = f32::NEG_INFINITY;
    for &v in data {
        if v < gmin {
            gmin = v;
        }
        if v > gmax {
            gmax = v;
        }
    }
    let qrange = (gmax - gmin).max(1e-6);
    let qscale = 255.0 / qrange;

    let total = offsets[nlist];
    let mut cluster_f32 = vec![0f32; total * dim];
    let mut cluster_q = vec![0u8; total * dim];
    let mut cluster_ids = vec![0u64; total];
    let mut write_pos = offsets.clone();

    for i in 0..n {
        let c = assignments[i];
        let pos = write_pos[c];
        let src = &data[i * dim..(i + 1) * dim];
        let dst_f = &mut cluster_f32[pos * dim..(pos + 1) * dim];
        let dst_q = &mut cluster_q[pos * dim..(pos + 1) * dim];
        for d in 0..dim {
            dst_f[d] = src[d];
            dst_q[d] = (((src[d] - gmin) * qscale).round().clamp(0.0, 255.0)) as u8;
        }
        cluster_ids[pos] = ids[i];
        write_pos[c] += 1;
    }

    IVFIndex {
        data_q: cluster_q,
        data_f32: cluster_f32,
        ids: cluster_ids,
        centroids,
        offsets,
        dim,
        nlist,
        qmin: gmin,
        qscale,
        version,
    }
}

fn kmeans(data: &[f32], dim: usize, sample_indices: &[usize], nlist: usize) -> Vec<f32> {
    let nsamp = sample_indices.len();
    let mut centroids = vec![0f32; nlist * dim];
    let init_stride = (nsamp / nlist).max(1);
    for c in 0..nlist {
        let data_idx = sample_indices[(c * init_stride) % nsamp];
        centroids[c * dim..(c + 1) * dim]
            .copy_from_slice(&data[data_idx * dim..(data_idx + 1) * dim]);
    }

    for _ in 0..KMEANS_ITERS {
        let assignments: Vec<usize> = sample_indices
            .par_iter()
            .map(|&data_idx| {
                let v = unsafe { data.get_unchecked(data_idx * dim..(data_idx + 1) * dim) };
                distance::find_nearest_centroid(v, &centroids, nlist, dim)
            })
            .collect();

        let mut sums = vec![0f32; nlist * dim];
        let mut counts = vec![0u32; nlist];
        for (s, &data_idx) in sample_indices.iter().enumerate() {
            let c = assignments[s];
            let v = &data[data_idx * dim..(data_idx + 1) * dim];
            for d in 0..dim {
                sums[c * dim + d] += v[d];
            }
            counts[c] += 1;
        }
        for c in 0..nlist {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                for d in 0..dim {
                    centroids[c * dim + d] = sums[c * dim + d] * inv;
                }
            }
        }
    }
    centroids
}

// ---------------------------------------------------------------------------
// IVF search
// ---------------------------------------------------------------------------

fn search_ivf(idx: &IVFIndex, query: &[f32], k: usize) -> Vec<SearchResult> {
    let dim = idx.dim;
    let nlist = idx.nlist;

    // Quantize query to uint8
    let mut query_q = [0u8; 256];
    for d in 0..dim {
        query_q[d] = (((query[d] - idx.qmin) * idx.qscale).round().clamp(0.0, 255.0)) as u8;
    }

    // Find NPROBE nearest centroids
    let probe_clusters =
        distance::find_nearest_centroids(query, &idx.centroids, nlist, dim, NPROBE);

    // Use thread-local buffer (no allocation, no page faults after first use)
    let candidates: &mut Vec<(i32, usize)> = CAND_BUF.with(|buf| unsafe { &mut *buf.get() });
    candidates.clear();

    // Scan probed clusters with uint8 SIMD
    for &c in &probe_clusters {
        let start = idx.offsets[c];
        let end = idx.offsets[c + 1];
        distance::scan_u8(&query_q[..dim], &idx.data_q, start, end, dim, candidates);
    }

    // Select top-(k * rerank) by approximate uint8 distance
    let rerank_k = k * RERANK_FACTOR;
    if candidates.len() > rerank_k {
        candidates.select_nth_unstable_by(rerank_k, |a, b| a.0.cmp(&b.0));
        candidates.truncate(rerank_k);
    }

    // Re-rank with exact f32 distances
    let mut ranked: Vec<(f32, usize)> = candidates
        .iter()
        .map(|&(_, pos)| {
            let v = unsafe { idx.data_f32.get_unchecked(pos * dim..(pos + 1) * dim) };
            (distance::l2_dist_sq(query, v), pos)
        })
        .collect();

    if ranked.len() > k {
        ranked.select_nth_unstable_by(k, |a, b| a.0.total_cmp(&b.0));
        ranked.truncate(k);
    }
    ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    ranked
        .iter()
        .map(|&(dist_sq, pos)| SearchResult {
            id: idx.ids[pos],
            distance: dist_sq.sqrt() as f64,
        })
        .collect()
}
