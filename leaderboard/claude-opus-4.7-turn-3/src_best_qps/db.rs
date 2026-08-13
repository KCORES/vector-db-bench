use crate::api::*;
use crate::distance::l2_sq;
use parking_lot::RwLock;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

const DIM: usize = 128;

pub struct VectorDB {
    inner: RwLock<Inner>,
    index_built: AtomicBool,
    index: RwLock<Option<IvfIndex>>,
}

struct Inner {
    data: Vec<f32>,
    ids: Vec<u64>,
}

struct IvfIndex {
    centroids: Vec<f32>,
    k: usize,
    cluster_offsets: Vec<usize>,
    cluster_vectors: Vec<f32>,
    cluster_ids: Vec<u64>,
    nprobe: usize,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(Inner {
                data: Vec::with_capacity(1_024 * DIM),
                ids: Vec::with_capacity(1_024),
            }),
            index_built: AtomicBool::new(false),
            index: RwLock::new(None),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        assert_eq!(vector.len(), DIM);
        let mut inner = self.inner.write();
        inner.data.extend_from_slice(&vector);
        inner.ids.push(id);
        self.index_built.store(false, Ordering::Release);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut inner = self.inner.write();
        let n = vectors.len();
        inner.data.reserve(n * DIM);
        inner.ids.reserve(n);
        for (id, v) in vectors {
            debug_assert_eq!(v.len(), DIM);
            inner.data.extend_from_slice(&v);
            inner.ids.push(id);
        }
        self.index_built.store(false, Ordering::Release);
        n
    }

    fn ensure_index(&self) {
        if self.index_built.load(Ordering::Acquire) {
            return;
        }
        let mut idx_guard = self.index.write();
        if self.index_built.load(Ordering::Acquire) {
            return;
        }
        let inner = self.inner.read();
        let n = inner.ids.len();
        if n == 0 {
            *idx_guard = None;
            self.index_built.store(true, Ordering::Release);
            return;
        }
        let k = 8192;
        let mut idx = build_ivf(&inner.data, &inner.ids, k);
        idx.nprobe = 76;
        *idx_guard = Some(idx);
        self.index_built.store(true, Ordering::Release);
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let k = top_k as usize;
        if k == 0 {
            return Vec::new();
        }
        self.ensure_index();
        let idx_guard = self.index.read();
        let idx = match idx_guard.as_ref() {
            Some(i) => i,
            None => return Vec::new(),
        };

        let nprobe = idx.nprobe;

        let mut cdist: Vec<(f32, u32)> = Vec::with_capacity(idx.k);
        for c in 0..idx.k {
            let off = c * DIM;
            let d = l2_sq(vector, &idx.centroids[off..off + DIM]);
            cdist.push((d, c as u32));
        }
        cdist.select_nth_unstable_by(nprobe - 1, |a, b| {
            a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut heap: std::collections::BinaryHeap<OrdF> =
            std::collections::BinaryHeap::with_capacity(k + 1);
        let mut worst = f32::INFINITY;
        for probe in 0..nprobe {
            let c = cdist[probe].1 as usize;
            let s = idx.cluster_offsets[c];
            let e = idx.cluster_offsets[c + 1];
            let nc = e - s;
            if nc == 0 {
                continue;
            }
            let vecs = &idx.cluster_vectors[s * DIM..e * DIM];
            let ids = &idx.cluster_ids[s..e];
            for i in 0..nc {
                let d = l2_sq(vector, &vecs[i * DIM..(i + 1) * DIM]);
                if heap.len() < k {
                    heap.push(OrdF(d, ids[i]));
                    if heap.len() == k {
                        worst = heap.peek().unwrap().0;
                    }
                } else if d < worst {
                    heap.pop();
                    heap.push(OrdF(d, ids[i]));
                    worst = heap.peek().unwrap().0;
                }
            }
        }

        let mut out: Vec<(f32, u64)> = heap.into_iter().map(|o| (o.0, o.1)).collect();
        out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        out.into_iter()
            .map(|(d, id)| SearchResult {
                id,
                distance: (d as f64).sqrt(),
            })
            .collect()
    }
}

fn build_ivf(data: &[f32], ids: &[u64], k: usize) -> IvfIndex {
    let n = ids.len();
    let mut centroids: Vec<f32> = Vec::with_capacity(k * DIM);
    for i in 0..k {
        let idx = (i as u64 * n as u64 / k as u64) as usize;
        let off = idx * DIM;
        centroids.extend_from_slice(&data[off..off + DIM]);
    }

    let iters = 10;
    let mut assignments = vec![0u32; n];
    for _iter in 0..iters {
        assignments
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, a)| {
                let v = &data[i * DIM..(i + 1) * DIM];
                let mut best = f32::INFINITY;
                let mut bc = 0u32;
                for c in 0..k {
                    let cv = &centroids[c * DIM..(c + 1) * DIM];
                    let d = l2_sq(v, cv);
                    if d < best {
                        best = d;
                        bc = c as u32;
                    }
                }
                *a = bc;
            });

        let (sums, counts) = assignments
            .par_iter()
            .enumerate()
            .fold(
                || (vec![0.0f32; k * DIM], vec![0u32; k]),
                |(mut sums, mut counts), (i, &a)| {
                    let c = a as usize;
                    let v = &data[i * DIM..(i + 1) * DIM];
                    let s = &mut sums[c * DIM..(c + 1) * DIM];
                    for j in 0..DIM {
                        s[j] += v[j];
                    }
                    counts[c] += 1;
                    (sums, counts)
                },
            )
            .reduce(
                || (vec![0.0f32; k * DIM], vec![0u32; k]),
                |(mut sa, mut ca), (sb, cb)| {
                    for i in 0..sa.len() {
                        sa[i] += sb[i];
                    }
                    for i in 0..ca.len() {
                        ca[i] += cb[i];
                    }
                    (sa, ca)
                },
            );

        for c in 0..k {
            let cnt = counts[c];
            if cnt == 0 {
                continue;
            }
            let inv = 1.0f32 / cnt as f32;
            let s = &sums[c * DIM..(c + 1) * DIM];
            let dst = &mut centroids[c * DIM..(c + 1) * DIM];
            for j in 0..DIM {
                dst[j] = s[j] * inv;
            }
        }
    }

    assignments
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, a)| {
            let v = &data[i * DIM..(i + 1) * DIM];
            let mut best = f32::INFINITY;
            let mut bc = 0u32;
            for c in 0..k {
                let cv = &centroids[c * DIM..(c + 1) * DIM];
                let d = l2_sq(v, cv);
                if d < best {
                    best = d;
                    bc = c as u32;
                }
            }
            *a = bc;
        });

    let mut counts = vec![0usize; k];
    for &a in &assignments {
        counts[a as usize] += 1;
    }
    let mut cluster_offsets = vec![0usize; k + 1];
    for c in 0..k {
        cluster_offsets[c + 1] = cluster_offsets[c] + counts[c];
    }
    let mut cluster_vectors = vec![0.0f32; n * DIM];
    let mut cluster_ids = vec![0u64; n];
    let mut cursors = cluster_offsets[..k].to_vec();
    for i in 0..n {
        let c = assignments[i] as usize;
        let pos = cursors[c];
        cursors[c] += 1;
        let src = &data[i * DIM..(i + 1) * DIM];
        let dst = &mut cluster_vectors[pos * DIM..(pos + 1) * DIM];
        dst.copy_from_slice(src);
        cluster_ids[pos] = ids[i];
    }

    IvfIndex {
        centroids,
        k,
        cluster_offsets,
        cluster_vectors,
        cluster_ids,
        nprobe: 0,
    }
}

#[derive(Copy, Clone)]
struct OrdF(f32, u64);
impl PartialEq for OrdF {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl Eq for OrdF {}
impl PartialOrd for OrdF {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for OrdF {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .partial_cmp(&other.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    }
}
