use crate::api::*;
use crate::distance::{l2_sq, scan_u4, CODE_BYTES, DIM};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::RwLock;

const K1: usize = 64; // coarse clusters
const K2: usize = 64; // sub clusters per coarse
const T_COARSE: usize = 16; // coarse clusters explored at query time
const NPROBE: usize = 58; // lists scanned per query
const NCAND: usize = 120; // rerank candidate count (min)
const SENTINEL: f32 = 1.0e18;

struct Index {
    k1: usize,
    k2: usize,
    coarse: Vec<f32>,       // k1 * DIM
    subcent_codes: Vec<u8>, // k1 * k2 * CODE_BYTES quantized sub-centroids
    codes: Vec<Vec<u8>>,
    data: Vec<Vec<f32>>,
    ids: Vec<Vec<u64>>,
    q_min: Vec<f32>,
    q_scale: Vec<f32>,
}

pub struct VectorDB {
    pending: RwLock<Vec<(u64, Vec<f32>)>>,
    index: RwLock<Option<Index>>,
}

#[derive(PartialEq)]
struct HeapItem {
    dist: f32,
    key: u64,
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist.total_cmp(&other.dist)
    }
}

#[inline]
fn prefetch_vec(v: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let p = v.as_ptr() as *const i8;
        for off in (0..DIM * 4).step_by(64) {
            std::arch::x86_64::_mm_prefetch(p.add(off), std::arch::x86_64::_MM_HINT_T0);
        }
    }
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            pending: RwLock::new(Vec::new()),
            index: RwLock::new(None),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        self.pending.write().unwrap().push((id, vector));
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let n = vectors.len();
        self.pending.write().unwrap().extend(vectors);
        n
    }

    fn ensure_index(&self) {
        {
            let pend = self.pending.read().unwrap();
            if pend.is_empty() {
                return;
            }
        }
        let mut idx_guard = self.index.write().unwrap();
        let mut pend = self.pending.write().unwrap();
        if pend.is_empty() {
            return;
        }
        let mut ids: Vec<u64> = Vec::new();
        let mut data: Vec<f32> = Vec::new();
        if let Some(old) = idx_guard.take() {
            for (cd, ci) in old.data.into_iter().zip(old.ids.into_iter()) {
                data.extend_from_slice(&cd);
                ids.extend_from_slice(&ci);
            }
        }
        for (id, v) in pend.drain(..) {
            ids.push(id);
            let mut vv = v;
            vv.resize(DIM, 0.0);
            data.extend_from_slice(&vv);
        }
        let n = ids.len();
        let k1 = K1.min((n / 256).max(1));
        let k2 = K2.min((n / k1).max(1));

        // ---- Train coarse centroids on a sample ----
        let mut rng: u64 = 0x9E3779B97F4A7C15;
        let sample_n = n.min(131072);
        let sample: Vec<u32> = if sample_n >= n {
            (0..n as u32).collect()
        } else {
            (0..sample_n)
                .map(|_| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    (rng % n as u64) as u32
                })
                .collect()
        };
        let coarse = kmeans(&data, &sample, k1, 10, &mut rng);

        // ---- Assign all points to coarse clusters ----
        let coarse_assign: Vec<u32> = (0..n)
            .into_par_iter()
            .map(|i| nearest(&data[i * DIM..(i + 1) * DIM], &coarse, k1) as u32)
            .collect();
        let mut coarse_pts: Vec<Vec<u32>> = vec![Vec::new(); k1];
        for i in 0..n {
            coarse_pts[coarse_assign[i] as usize].push(i as u32);
        }

        // ---- Per-dim quantization params ----
        let mut q_min = vec![f32::INFINITY; DIM];
        let mut q_max = vec![f32::NEG_INFINITY; DIM];
        for i in 0..n {
            let v = &data[i * DIM..(i + 1) * DIM];
            for d in 0..DIM {
                if v[d] < q_min[d] {
                    q_min[d] = v[d];
                }
                if v[d] > q_max[d] {
                    q_max[d] = v[d];
                }
            }
        }
        let mut q_scale = vec![0f32; DIM];
        for d in 0..DIM {
            let range = q_max[d] - q_min[d];
            q_scale[d] = if range > 0.0 { range / 15.0 } else { 1.0 };
        }

        // ---- Per-coarse: train sub-centroids, assign, build lists ----
        struct CoarseOut {
            subcent: Vec<f32>, // k2 * DIM, padded with SENTINEL for empty
            codes: Vec<Vec<u8>>,
            data: Vec<Vec<f32>>,
            ids: Vec<Vec<u64>>,
        }
        let outs: Vec<CoarseOut> = coarse_pts
            .par_iter()
            .enumerate()
            .map(|(c1, pts)| {
                let mut sc = vec![SENTINEL; k2 * DIM];
                let mut lcodes: Vec<Vec<u8>> = vec![Vec::new(); k2];
                let mut ldata: Vec<Vec<f32>> = vec![Vec::new(); k2];
                let mut lids: Vec<Vec<u64>> = vec![Vec::new(); k2];
                if pts.is_empty() {
                    return CoarseOut {
                        subcent: sc,
                        codes: lcodes,
                        data: ldata,
                        ids: lids,
                    };
                }
                let k2c = k2.min(pts.len());
                let mut lrng: u64 = 0xD1B54A32D192ED03 ^ (c1 as u64 + 1);
                let tr: Vec<u32> = if pts.len() <= 8192 {
                    pts.clone()
                } else {
                    (0..8192)
                        .map(|_| {
                            lrng ^= lrng << 13;
                            lrng ^= lrng >> 7;
                            lrng ^= lrng << 17;
                            pts[(lrng % pts.len() as u64) as usize]
                        })
                        .collect()
                };
                let cent = kmeans_serial(&data, &tr, k2c, 6, &mut lrng);
                sc[..k2c * DIM].copy_from_slice(&cent);
                for &p in pts.iter() {
                    let p = p as usize;
                    let v = &data[p * DIM..(p + 1) * DIM];
                    let c2 = nearest(v, &cent, k2c);
                    ldata[c2].extend_from_slice(v);
                    for i2 in 0..CODE_BYTES {
                        let lo = quant(v[i2], q_min[i2], q_scale[i2]);
                        let hi = quant(v[i2 + 64], q_min[i2 + 64], q_scale[i2 + 64]);
                        lcodes[c2].push(lo | (hi << 4));
                    }
                    lids[c2].push(ids[p]);
                }
                CoarseOut {
                    subcent: sc,
                    codes: lcodes,
                    data: ldata,
                    ids: lids,
                }
            })
            .collect();

        // Quantize sub-centroids (empty lists get code 0; skipped via ids.len()==0).
        let mut subcent_codes = Vec::with_capacity(k1 * k2 * CODE_BYTES);
        let mut codes = Vec::with_capacity(k1 * k2);
        let mut ldata = Vec::with_capacity(k1 * k2);
        let mut lids = Vec::with_capacity(k1 * k2);
        for o in outs {
            for c2 in 0..k2 {
                let cent = &o.subcent[c2 * DIM..(c2 + 1) * DIM];
                if cent[0] >= SENTINEL {
                    subcent_codes.extend(std::iter::repeat(0u8).take(CODE_BYTES));
                } else {
                    for i2 in 0..CODE_BYTES {
                        let lo = quant(cent[i2], q_min[i2], q_scale[i2]);
                        let hi = quant(cent[i2 + 64], q_min[i2 + 64], q_scale[i2 + 64]);
                        subcent_codes.push(lo | (hi << 4));
                    }
                }
            }
            codes.extend(o.codes);
            ldata.extend(o.data);
            lids.extend(o.ids);
        }

        *idx_guard = Some(Index {
            k1,
            k2,
            coarse,
            subcent_codes,
            codes,
            data: ldata,
            ids: lids,
            q_min,
            q_scale,
        });
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        self.ensure_index();
        let k = top_k as usize;
        let idx_guard = self.index.read().unwrap();
        let idx = match idx_guard.as_ref() {
            Some(i) => i,
            None => return Vec::new(),
        };
        let mut q = [0f32; DIM];
        let l = vector.len().min(DIM);
        q[..l].copy_from_slice(&vector[..l]);
        let q = &q[..];

        let mut r = [0f32; DIM];
        for d in 0..DIM {
            r[d] = q[d] - idx.q_min[d];
        }

        // ---- Rank coarse clusters ----
        let k1 = idx.k1;
        let k2 = idx.k2;
        let mut cds: Vec<(f32, u32)> = (0..k1)
            .map(|c| (l2_sq(q, &idx.coarse[c * DIM..(c + 1) * DIM]), c as u32))
            .collect();
        let t = T_COARSE.min(k1);
        if t < k1 {
            cds.select_nth_unstable_by(t - 1, |a, b| a.0.total_cmp(&b.0));
        }

        // ---- Rank sub-lists within top coarse using quantized centroids ----
        let mut lds: Vec<(f32, u32)> = Vec::with_capacity(t * k2);
        let mut cdists = vec![0f32; k2];
        for &(_, c1) in cds[..t].iter() {
            let base = c1 as usize * k2;
            let codes = &idx.subcent_codes[base * CODE_BYTES..(base + k2) * CODE_BYTES];
            scan_u4(codes, k2, &idx.q_scale, &r, &mut cdists);
            for c2 in 0..k2 {
                let list = base + c2;
                if !idx.ids[list].is_empty() {
                    lds.push((cdists[c2], list as u32));
                }
            }
        }
        let nprobe = NPROBE.min(lds.len());
        if nprobe == 0 {
            return Vec::new();
        }
        if nprobe < lds.len() {
            lds.select_nth_unstable_by(nprobe - 1, |a, b| a.0.total_cmp(&b.0));
        }

        // ---- Scan probed lists with SQ4 codes ----
        let ncand = (k * 8).max(NCAND);
        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(ncand + 1);
        let mut dists: Vec<f32> = Vec::new();
        for &(_, list) in lds[..nprobe].iter() {
            let list = list as usize;
            let m = idx.ids[list].len();
            if m == 0 {
                continue;
            }
            if dists.len() < m {
                dists.resize(m, 0.0);
            }
            scan_u4(&idx.codes[list], m, &idx.q_scale, &r, &mut dists);
            let key_base = (list as u64) << 32;
            if heap.len() + m <= ncand {
                for j in 0..m {
                    heap.push(HeapItem {
                        dist: dists[j],
                        key: key_base | j as u64,
                    });
                }
            } else {
                let mut worst = if heap.len() >= ncand {
                    heap.peek().unwrap().dist
                } else {
                    f32::INFINITY
                };
                for j in 0..m {
                    let d = dists[j];
                    if d < worst || heap.len() < ncand {
                        heap.push(HeapItem {
                            dist: d,
                            key: key_base | j as u64,
                        });
                        if heap.len() > ncand {
                            heap.pop();
                        }
                        if heap.len() >= ncand {
                            worst = heap.peek().unwrap().dist;
                        }
                    }
                }
            }
        }

        // ---- Rerank with exact distances (pipelined prefetch) ----
        let items = heap.into_vec();
        let nc = items.len();
        const PF: usize = 4;
        // Prefetch first few candidates.
        for it in items.iter().take(PF) {
            let list = (it.key >> 32) as usize;
            let j = (it.key & 0xFFFF_FFFF) as usize;
            prefetch_vec(&idx.data[list][j * DIM..(j + 1) * DIM]);
        }
        let mut exact: Vec<(f32, u64)> = Vec::with_capacity(nc);
        for i in 0..nc {
            if i + PF < nc {
                let it = &items[i + PF];
                let list = (it.key >> 32) as usize;
                let j = (it.key & 0xFFFF_FFFF) as usize;
                prefetch_vec(&idx.data[list][j * DIM..(j + 1) * DIM]);
            }
            let it = &items[i];
            let list = (it.key >> 32) as usize;
            let j = (it.key & 0xFFFF_FFFF) as usize;
            let v = &idx.data[list][j * DIM..(j + 1) * DIM];
            exact.push((l2_sq(q, v), idx.ids[list][j]));
        }
        let kk = k.min(exact.len());
        if kk > 0 && kk < exact.len() {
            exact.select_nth_unstable_by(kk - 1, |a, b| a.0.total_cmp(&b.0));
            exact.truncate(kk);
        }
        exact.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        exact
            .into_iter()
            .map(|(d, id)| SearchResult {
                id,
                distance: (d as f64).sqrt(),
            })
            .collect()
    }
}

#[inline]
fn quant(v: f32, mn: f32, sc: f32) -> u8 {
    let code = ((v - mn) / sc).round();
    if code < 0.0 {
        0
    } else if code > 15.0 {
        15
    } else {
        code as u8
    }
}

#[inline]
fn nearest(v: &[f32], centroids: &[f32], k: usize) -> usize {
    let mut best = 0usize;
    let mut best_d = f32::INFINITY;
    for c in 0..k {
        let d = l2_sq(v, &centroids[c * DIM..(c + 1) * DIM]);
        if d < best_d {
            best_d = d;
            best = c;
        }
    }
    best
}

fn kmeans(data: &[f32], pts: &[u32], k: usize, iters: usize, rng: &mut u64) -> Vec<f32> {
    let mut centroids = vec![0f32; k * DIM];
    let np = pts.len();
    for c in 0..k {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        let p = pts[(*rng % np as u64) as usize] as usize;
        centroids[c * DIM..(c + 1) * DIM].copy_from_slice(&data[p * DIM..(p + 1) * DIM]);
    }
    for _ in 0..iters {
        let (sums, counts) = pts
            .par_chunks(4096)
            .map(|chunk| {
                let mut sums = vec![0f32; k * DIM];
                let mut counts = vec![0u32; k];
                for &p in chunk {
                    let v = &data[p as usize * DIM..(p as usize + 1) * DIM];
                    let c = nearest(v, &centroids, k);
                    counts[c] += 1;
                    let s = &mut sums[c * DIM..(c + 1) * DIM];
                    for i in 0..DIM {
                        s[i] += v[i];
                    }
                }
                (sums, counts)
            })
            .reduce(
                || (vec![0f32; k * DIM], vec![0u32; k]),
                |(mut s1, mut c1), (s2, c2)| {
                    for i in 0..s1.len() {
                        s1[i] += s2[i];
                    }
                    for i in 0..c1.len() {
                        c1[i] += c2[i];
                    }
                    (s1, c1)
                },
            );
        update_centroids(&mut centroids, &sums, &counts, k, data, pts, rng);
    }
    centroids
}

fn kmeans_serial(data: &[f32], pts: &[u32], k: usize, iters: usize, rng: &mut u64) -> Vec<f32> {
    let mut centroids = vec![0f32; k * DIM];
    let np = pts.len();
    for c in 0..k {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        let p = pts[(*rng % np as u64) as usize] as usize;
        centroids[c * DIM..(c + 1) * DIM].copy_from_slice(&data[p * DIM..(p + 1) * DIM]);
    }
    let mut sums = vec![0f32; k * DIM];
    let mut counts = vec![0u32; k];
    for _ in 0..iters {
        sums.iter_mut().for_each(|x| *x = 0.0);
        counts.iter_mut().for_each(|x| *x = 0);
        for &p in pts {
            let v = &data[p as usize * DIM..(p as usize + 1) * DIM];
            let c = nearest(v, &centroids, k);
            counts[c] += 1;
            let s = &mut sums[c * DIM..(c + 1) * DIM];
            for i in 0..DIM {
                s[i] += v[i];
            }
        }
        update_centroids(&mut centroids, &sums, &counts, k, data, pts, rng);
    }
    centroids
}

fn update_centroids(
    centroids: &mut [f32],
    sums: &[f32],
    counts: &[u32],
    k: usize,
    data: &[f32],
    pts: &[u32],
    rng: &mut u64,
) {
    for c in 0..k {
        if counts[c] > 0 {
            let inv = 1.0f32 / counts[c] as f32;
            for i in 0..DIM {
                centroids[c * DIM + i] = sums[c * DIM + i] * inv;
            }
        } else {
            *rng ^= *rng << 13;
            *rng ^= *rng >> 7;
            *rng ^= *rng << 17;
            let p = pts[(*rng % pts.len() as u64) as usize] as usize;
            centroids[c * DIM..(c + 1) * DIM].copy_from_slice(&data[p * DIM..(p + 1) * DIM]);
        }
    }
}
