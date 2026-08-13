use crate::api::*;
use crate::distance::{l2_sq_simd, nearest_centroid, qscan, scan, scan_pos, TopK};
use rayon::prelude::*;
use std::sync::RwLock;

const DIM: usize = 128;
const K_CLUSTERS: usize = 2048;
const NPROBE: usize = 56;
const CANDIDATES: usize = 512;
const BUILD_THRESHOLD: usize = 20_000;
const REBUILD_TAIL: usize = 100_000;
const KMEANS_SAMPLE: usize = 32_000;
const KMEANS_ITERS: usize = 2;

pub struct VectorDB {
    inner: RwLock<DbInner>,
}

struct DbInner {
    dim: usize,
    vectors: Vec<f32>,
    ids: Vec<u64>,
    indexed: usize,
    index: Option<Index>,
}

/// IVF index: vectors physically reordered so each cluster occupies a
/// contiguous range of memory (`offsets` give the boundaries). Scanning a
/// cluster is a sequential memory walk, ideal for SIMD + prefetch.
/// Quantized (u8) copies of the vectors are used for fast candidate
/// generation; exact f32 data is used for final re-ranking.
struct Index {
    k: usize,
    centroids: Vec<f32>,
    vectors: Vec<f32>,
    ids: Vec<u64>,
    offsets: Vec<u32>,
    qvecs: Vec<u8>,
    qmin: Vec<f32>,
    qscale: Vec<f32>,
    qsqrtw: Vec<f32>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: RwLock::new(DbInner {
                dim: DIM,
                vectors: Vec::new(),
                ids: Vec::new(),
                indexed: 0,
                index: None,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write().unwrap();
        inner.push(id, &vector);
        inner.maybe_rebuild();
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut inner = self.inner.write().unwrap();
        let mut count = 0usize;
        for (id, v) in vectors {
            inner.push(id, &v);
            count += 1;
        }
        inner.maybe_rebuild();
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        // Build (or refresh) the index lazily on first search so it covers ALL
        // vectors inserted during the load phase.
        let need_build = {
            let inner = self.inner.read().unwrap();
            inner.index.is_none() || (inner.ids.len() - inner.indexed >= REBUILD_TAIL)
        };
        if need_build {
            let mut inner = self.inner.write().unwrap();
            let n = inner.ids.len();
            if inner.index.is_none() || (n - inner.indexed >= REBUILD_TAIL) {
                inner.build_index();
            }
        }

        let inner = self.inner.read().unwrap();
        let n = inner.ids.len();
        let k = (top_k as usize).min(n);
        if k == 0 {
            return Vec::new();
        }

        let q: Vec<f32> = coerce(query, inner.dim);
        let dim = inner.dim;

        if k <= 64 {
            let mut tk = TopK::new(k);
            match &inner.index {
                None => {
                    scan(&q, &inner.vectors, &inner.ids, 0, n, &mut tk);
                }
                Some(idx) => {
                    // Find the NPROBE closest centroids.
                    let mut ct = TopK::new(NPROBE.min(idx.k));
                    scan_pos(&q, &idx.centroids, &mut ct);
                    let probes = ct.into_sorted();

                    // Candidate generation over quantized vectors.
                    let total: usize = probes
                        .iter()
                        .map(|&(_, c)| {
                            let c = c as usize;
                            (idx.offsets[c + 1] - idx.offsets[c]) as usize
                        })
                        .sum();
                    let mut cands: Vec<(f32, u64)> = Vec::with_capacity(total);
                    let mut a_scratch = vec![0f32; dim];
                    for (_, c) in probes {
                        let c = c as usize;
                        let s = idx.offsets[c] as usize;
                        let e = idx.offsets[c + 1] as usize;
                        if s < e {
                            let (mn, sc) = (
                                &idx.qmin[c * dim..(c + 1) * dim],
                                &idx.qscale[c * dim..(c + 1) * dim],
                            );
                            for d in 0..dim {
                                a_scratch[d] = (q[d] - mn[d]) * sc[d];
                            }
                            qscan(
                                &a_scratch,
                                &idx.qsqrtw[c * dim..(c + 1) * dim],
                                &idx.qvecs[s * dim..e * dim],
                                s,
                                &mut cands,
                            );
                        }
                    }

                    // Keep the CANDIDATES closest by quantized distance, then
                    // re-rank exactly with f32 data.
                    let keep = CANDIDATES.min(cands.len());
                    if keep > 0 {
                        cands.select_nth_unstable_by(keep - 1, |x, y| x.0.total_cmp(&y.0));
                        cands.truncate(keep);
                        for &(_, pos) in cands.iter() {
                            let pos = pos as usize;
                            let d = l2_sq_simd(&q, &idx.vectors[pos * dim..(pos + 1) * dim]);
                            tk.insert(d, idx.ids[pos]);
                        }
                    }

                    // Vectors inserted after the index was built.
                    if inner.indexed < n {
                        scan(&q, &inner.vectors, &inner.ids, inner.indexed, n, &mut tk);
                    }
                }
            }
            tk.into_sorted()
                .into_iter()
                .map(|(d, id)| SearchResult {
                    id,
                    distance: (d as f64).sqrt(),
                })
                .collect()
        } else {
            // Rare: top_k > 64. Collect everything and sort.
            let mut all: Vec<(f32, u64)> = Vec::with_capacity(n);
            match &inner.index {
                None => {
                    for i in 0..n {
                        let d = l2_sq_simd(&q, &inner.vectors[i * dim..(i + 1) * dim]);
                        all.push((d, inner.ids[i]));
                    }
                }
                Some(idx) => {
                    for c in 0..idx.k {
                        let s = idx.offsets[c] as usize;
                        let e = idx.offsets[c + 1] as usize;
                        for i in s..e {
                            let d = l2_sq_simd(&q, &idx.vectors[i * dim..(i + 1) * dim]);
                            all.push((d, idx.ids[i]));
                        }
                    }
                    for i in inner.indexed..n {
                        let d = l2_sq_simd(&q, &inner.vectors[i * dim..(i + 1) * dim]);
                        all.push((d, inner.ids[i]));
                    }
                }
            }
            all.sort_by(|a, b| a.0.total_cmp(&b.0));
            all.truncate(k);
            all.into_iter()
                .map(|(d, id)| SearchResult {
                    id,
                    distance: (d as f64).sqrt(),
                })
                .collect()
        }
    }
}

impl DbInner {
    fn push(&mut self, id: u64, v: &[f32]) {
        if v.len() == self.dim {
            self.vectors.extend_from_slice(v);
        } else {
            let mut vv = vec![0f32; self.dim];
            let m = v.len().min(self.dim);
            vv[..m].copy_from_slice(&v[..m]);
            self.vectors.extend_from_slice(&vv);
        }
        self.ids.push(id);
    }

    /// Rebuild only if an index exists and the tail has grown too large.
    fn maybe_rebuild(&mut self) {
        if self.index.is_some() {
            let n = self.ids.len();
            if n - self.indexed >= REBUILD_TAIL {
                self.build_index();
            }
        }
    }

    fn build_index(&mut self) {
        let n = self.ids.len();
        let dim = self.dim;
        let k = K_CLUSTERS.min(n);
        if k < 2 || n == 0 {
            return;
        }
        let centroids = kmeans(&self.vectors, n, dim, k);

        let (vectors, ids) = (&self.vectors, &self.ids);
        let assign: Vec<u32> = (0..n)
            .into_par_iter()
            .map(|i| nearest_centroid(&vectors[i * dim..(i + 1) * dim], &centroids, k))
            .collect();

        // Counting sort: cluster-major order.
        let mut counts = vec![0u32; k];
        for &a in assign.iter() {
            counts[a as usize] += 1;
        }
        let mut offsets = vec![0u32; k + 1];
        for c in 0..k {
            offsets[c + 1] = offsets[c] + counts[c];
        }
        let mut pos = offsets.clone();
        let mut order = vec![0u32; n];
        for i in 0..n {
            let c = assign[i] as usize;
            order[pos[c] as usize] = i as u32;
            pos[c] += 1;
        }

        // Physically reorder vectors & ids (parallel).
        let mut rv = vec![0f32; n * dim];
        rv.par_chunks_mut(dim)
            .enumerate()
            .for_each(|(p, out)| {
                let vi = order[p] as usize;
                out.copy_from_slice(&self.vectors[vi * dim..(vi + 1) * dim]);
            });
        let ri: Vec<u64> = order.par_iter().map(|&vi| self.ids[vi as usize]).collect();

        // Per-cluster scalar quantization (u8, per-dim min/max).
        let mut qvecs = vec![0u8; n * dim];
        let mut qmin = vec![0f32; k * dim];
        let mut qscale = vec![0f32; k * dim];
        let mut qsqrtw = vec![0f32; k * dim];
        for c in 0..k {
            let s = offsets[c] as usize;
            let e = offsets[c + 1] as usize;
            if s >= e {
                continue;
            }
            for d in 0..dim {
                let mut mn = f32::INFINITY;
                let mut mx = f32::NEG_INFINITY;
                for p in s..e {
                    let v = rv[p * dim + d];
                    if v < mn {
                        mn = v;
                    }
                    if v > mx {
                        mx = v;
                    }
                }
                let sc = if mx > mn { 255.0 / (mx - mn) } else { 0.0 };
                qmin[c * dim + d] = mn;
                qscale[c * dim + d] = sc;
                qsqrtw[c * dim + d] = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            }
            for p in s..e {
                for d in 0..dim {
                    let v = rv[p * dim + d];
                    let u = ((v - qmin[c * dim + d]) * qscale[c * dim + d]).round() as i32;
                    qvecs[p * dim + d] = u.clamp(0, 255) as u8;
                }
            }
        }

        self.indexed = n;
        self.index = Some(Index {
            k,
            centroids,
            vectors: rv,
            ids: ri,
            offsets,
            qvecs,
            qmin,
            qscale,
            qsqrtw,
        });
    }
}

fn kmeans(data: &[f32], n: usize, dim: usize, k: usize) -> Vec<f32> {
    // Initialize with evenly spaced data points (deterministic).
    let mut centroids: Vec<f32> = Vec::with_capacity(k * dim);
    for c in 0..k {
        let i = ((c as u64 * n as u64 / k as u64) as usize).min(n - 1);
        centroids.extend_from_slice(&data[i * dim..(i + 1) * dim]);
    }

    let m = n.min(KMEANS_SAMPLE);
    for _ in 0..KMEANS_ITERS {
        // Assignment on a subsample (parallel).
        let assign: Vec<u32> = (0..m)
            .into_par_iter()
            .map(|j| {
                let i = j * n / m;
                nearest_centroid(&data[i * dim..(i + 1) * dim], &centroids, k)
            })
            .collect();

        // Update centroids.
        let mut sums = vec![0f32; k * dim];
        let mut cnts = vec![0u64; k];
        for (j, &c) in assign.iter().enumerate() {
            let i = j * n / m;
            let c = c as usize;
            cnts[c] += 1;
            let s = &mut sums[c * dim..(c + 1) * dim];
            let v = &data[i * dim..(i + 1) * dim];
            for t in 0..dim {
                s[t] += v[t];
            }
        }
        for c in 0..k {
            if cnts[c] > 0 {
                let inv = 1.0f32 / cnts[c] as f32;
                let dst = &mut centroids[c * dim..(c + 1) * dim];
                let src = &sums[c * dim..(c + 1) * dim];
                for t in 0..dim {
                    dst[t] = src[t] * inv;
                }
            }
        }
    }
    centroids
}

fn coerce(v: &[f32], dim: usize) -> Vec<f32> {
    if v.len() == dim {
        v.to_vec()
    } else {
        let mut out = vec![0f32; dim];
        let m = v.len().min(dim);
        out[..m].copy_from_slice(&v[..m]);
        out
    }
}
