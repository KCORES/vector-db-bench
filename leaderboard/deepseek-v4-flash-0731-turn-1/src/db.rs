use crate::api::*;
use crate::distance::{l2_sq, l2_sq_fast};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::RwLock;

const DIM: usize = 128;
const M: usize = 16; // number of PQ subvectors
const SUBDIM: usize = DIM / M; // 8
const KS: usize = 256; // centroids per subvector
const NPROBE_CAND: usize = 4096; // candidates sent to exact refinement
const K_COARSE: usize = 1024; // coarse (IVF) cluster count
const NPROBE: usize = 32; // coarse clusters probed per query
const INDEX_THRESHOLD: usize = 20_000; // build index when n >= this
const SAMPLE: usize = 32_768; // PQ k-means training sample per subvector
const KMEANS_ITERS: usize = 12;
const SAMPLE_COARSE: usize = 16_384; // coarse k-means training sample
const KMEANS_COARSE_ITERS: usize = 12;
const BUILD_THREADS: usize = 4;

#[derive(PartialEq)]
struct HeapItem {
    dist: f32,
    idx: u32,
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist.total_cmp(&other.dist).then(self.idx.cmp(&other.idx))
    }
}

/// Combined IVF + PQ index.
/// codes is cluster-major: vectors of a cluster are contiguous in `codes`,
/// so ADC scans are sequential and prefetch-friendly.
struct PqIndex {
    centroids: Vec<f32>,       // [M * KS * SUBDIM]
    codes: Vec<u8>,            // [n * M], ordered by cluster
    coarse: Vec<f32>,          // [K_COARSE * DIM]
    cluster_offsets: Vec<u32>, // [K_COARSE + 1]
    cluster_ids: Vec<u32>,     // [n], original vector index per position
    n: usize,
}

pub struct VectorDB {
    ids: RwLock<Vec<u64>>,
    data: RwLock<Vec<f32>>, // vector-major flat: [n * DIM]
    index: RwLock<Option<PqIndex>>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            ids: RwLock::new(Vec::new()),
            data: RwLock::new(Vec::new()),
            index: RwLock::new(None),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut ids = self.ids.write().unwrap();
        let mut data = self.data.write().unwrap();
        ids.push(id);
        data.extend_from_slice(&vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        if count == 0 {
            return 0;
        }
        let mut ids = self.ids.write().unwrap();
        let mut data = self.data.write().unwrap();
        ids.reserve(count);
        data.reserve(count * DIM);
        for (id, v) in vectors {
            ids.push(id);
            data.extend_from_slice(&v);
        }
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let k = (top_k.max(1) as usize).min(65536);
        let ids = self.ids.read().unwrap();
        let data = self.data.read().unwrap();
        let n = ids.len();
        if n == 0 {
            return Vec::new();
        }

        // Lazy index build (double-checked).
        let need_build = {
            let idx = self.index.read().unwrap();
            match idx.as_ref() {
                Some(pq) => pq.n != n,
                None => n >= INDEX_THRESHOLD,
            }
        };
        if need_build {
            let mut w = self.index.write().unwrap();
            if w.as_ref().map_or(true, |pq| pq.n != n) {
                if n >= INDEX_THRESHOLD {
                    *w = Some(build_index(data.as_slice(), n));
                } else {
                    *w = None;
                }
            }
        }

        let idx = self.index.read().unwrap();
        match idx.as_ref() {
            Some(pq) if pq.n == n => search_with_index(vector, k, ids.as_slice(), data.as_slice(), pq),
            _ => brute_force_search(vector, k, ids.as_slice(), data.as_slice()),
        }
    }
}

fn brute_force_search(query: &[f32], k: usize, ids: &[u64], data: &[f32]) -> Vec<SearchResult> {
    let n = ids.len();
    let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(k + 1);
    for i in 0..n {
        let d = l2_sq(&data[i * DIM..(i + 1) * DIM], query);
        if heap.len() < k {
            heap.push(HeapItem { dist: d, idx: i as u32 });
        } else if d < heap.peek().unwrap().dist {
            heap.pop();
            heap.push(HeapItem { dist: d, idx: i as u32 });
        }
    }
    let mut items: Vec<(f32, u64)> = heap
        .into_iter()
        .map(|h| (h.dist, ids[h.idx as usize]))
        .collect();
    items.sort_by(|a, b| a.0.total_cmp(&b.0));
    items.truncate(k);
    items
        .into_iter()
        .map(|(d, id)| SearchResult {
            id,
            distance: (d as f64).sqrt(),
        })
        .collect()
}

fn search_with_index(
    query: &[f32],
    k: usize,
    ids: &[u64],
    data: &[f32],
    pq: &PqIndex,
) -> Vec<SearchResult> {
    let cand_n = NPROBE_CAND.max(k);

    // Build ADC distance table: table[j*KS + c] = partial squared distance
    // between query subvector j and centroid (j, c).
    let mut table = vec![0f32; M * KS];
    for j in 0..M {
        let qj = &query[j * SUBDIM..(j + 1) * SUBDIM];
        for c in 0..KS {
            let base = (j * KS + c) * SUBDIM;
            let mut s = 0f32;
            for t in 0..SUBDIM {
                let d = qj[t] - pq.centroids[base + t];
                s += d * d;
            }
            table[j * KS + c] = s;
        }
    }

    // Coarse cluster selection: distance to all coarse centroids, keep NPROBE.
    let nprobe = NPROBE.min(K_COARSE);
    let mut ch: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(nprobe + 1);
    for c in 0..K_COARSE {
        let d = l2_sq_fast(query, &pq.coarse[c * DIM..(c + 1) * DIM]);
        if ch.len() < nprobe {
            ch.push(HeapItem { dist: d, idx: c as u32 });
        } else if d < ch.peek().unwrap().dist {
            ch.pop();
            ch.push(HeapItem { dist: d, idx: c as u32 });
        }
    }
    let probed: Vec<u32> = ch.into_iter().map(|h| h.idx).collect();

    // ADC re-rank over probed clusters (sequential code reads), keep top cand_n.
    let cands = adc_scan_clusters(
        &pq.codes,
        &table,
        &probed,
        &pq.cluster_offsets,
        &pq.cluster_ids,
        cand_n,
    );

    // Exact refinement of candidates.
    let mut items: Vec<(f32, u64)> = cands
        .into_iter()
        .map(|ci| {
            let i = ci as usize;
            let d = l2_sq_fast(&data[i * DIM..(i + 1) * DIM], query);
            (d, ids[i])
        })
        .collect();
    items.sort_by(|a, b| a.0.total_cmp(&b.0));
    items.truncate(k);
    items
        .into_iter()
        .map(|(d, id)| SearchResult {
            id,
            distance: (d as f64).sqrt(),
        })
        .collect()
}

/// ADC scan over probed clusters. `codes` is cluster-major, so reads are
/// sequential within each cluster. Returns top `cand_n` original indices.
fn adc_scan_clusters(
    codes: &[u8],
    table: &[f32],
    clusters: &[u32],
    offsets: &[u32],
    cluster_ids: &[u32],
    cand_n: usize,
) -> Vec<u32> {
    let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(cand_n + 1);
    let cptr = codes.as_ptr();
    let tptr = table.as_ptr();
    unsafe {
        for &c in clusters {
            let s = offsets[c as usize] as usize;
            let e = offsets[c as usize + 1] as usize;
            for p in s..e {
                let cb = p * M;
                let mut s0 = 0f32;
                let mut s1 = 0f32;
                let mut s2 = 0f32;
                let mut s3 = 0f32;
                let mut s4 = 0f32;
                let mut s5 = 0f32;
                let mut s6 = 0f32;
                let mut s7 = 0f32;
                let mut j = 0usize;
                while j + 8 <= M {
                    s0 += *tptr.add((j + 0) * KS + *cptr.add(cb + j + 0) as usize);
                    s1 += *tptr.add((j + 1) * KS + *cptr.add(cb + j + 1) as usize);
                    s2 += *tptr.add((j + 2) * KS + *cptr.add(cb + j + 2) as usize);
                    s3 += *tptr.add((j + 3) * KS + *cptr.add(cb + j + 3) as usize);
                    s4 += *tptr.add((j + 4) * KS + *cptr.add(cb + j + 4) as usize);
                    s5 += *tptr.add((j + 5) * KS + *cptr.add(cb + j + 5) as usize);
                    s6 += *tptr.add((j + 6) * KS + *cptr.add(cb + j + 6) as usize);
                    s7 += *tptr.add((j + 7) * KS + *cptr.add(cb + j + 7) as usize);
                    j += 8;
                }
                let d = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
                let vi = cluster_ids[p];
                if heap.len() < cand_n {
                    heap.push(HeapItem { dist: d, idx: vi });
                } else if d < heap.peek().unwrap().dist {
                    heap.pop();
                    heap.push(HeapItem { dist: d, idx: vi });
                }
            }
        }
    }
    heap.into_iter().map(|h| h.idx).collect()
}

fn build_index(data: &[f32], n: usize) -> PqIndex {
    // Subvector-major copy for cache-friendly training/encoding:
    // sv[(j*n + i)*SUBDIM + t] = data[i*DIM + j*SUBDIM + t]
    let mut sv = vec![0f32; n * DIM];
    for i in 0..n {
        let src = i * DIM;
        for j in 0..M {
            let dst = (j * n + i) * SUBDIM;
            sv[dst..dst + SUBDIM].copy_from_slice(&data[src + j * SUBDIM..src + (j + 1) * SUBDIM]);
        }
    }

    // Train PQ centroids per subvector (parallel).
    let mut centroids = vec![0f32; M * KS * SUBDIM];
    {
        let sv = sv.as_slice();
        let per = (M + BUILD_THREADS - 1) / BUILD_THREADS;
        let mut rem = centroids.as_mut_slice();
        std::thread::scope(|s| {
            for t in 0..BUILD_THREADS {
                let j0 = t * per;
                let j1 = (j0 + per).min(M);
                if j0 >= j1 {
                    continue;
                }
                let len = (j1 - j0) * KS * SUBDIM;
                let (out, rest) = std::mem::take(&mut rem).split_at_mut(len);
                rem = rest;
                s.spawn(move || {
                    for j in j0..j1 {
                        let mut sample = vec![0f32; SAMPLE * SUBDIM];
                        let stride = n / SAMPLE;
                        for si in 0..SAMPLE {
                            let src = (j * n + si * stride) * SUBDIM;
                            sample[si * SUBDIM..(si + 1) * SUBDIM]
                                .copy_from_slice(&sv[src..src + SUBDIM]);
                        }
                        let c = kmeans(&sample, SAMPLE, SUBDIM, KS, KMEANS_ITERS);
                        let base = (j - j0) * KS * SUBDIM;
                        out[base..base + KS * SUBDIM].copy_from_slice(&c);
                    }
                });
            }
        });
    }

    // Encode all vectors (parallel over vector chunks), per-vector codes.
    let mut codes = vec![0u8; n * M];
    {
        let sv = sv.as_slice();
        let cents = centroids.as_slice();
        let chunk = (n + BUILD_THREADS - 1) / BUILD_THREADS;
        let mut rem = codes.as_mut_slice();
        std::thread::scope(|s| {
            for t in 0..BUILD_THREADS {
                let i0 = t * chunk;
                let i1 = (i0 + chunk).min(n);
                if i0 >= i1 {
                    continue;
                }
                let len = (i1 - i0) * M;
                let (out, rest) = std::mem::take(&mut rem).split_at_mut(len);
                rem = rest;
                s.spawn(move || {
                    for i in i0..i1 {
                        for j in 0..M {
                            let src = (j * n + i) * SUBDIM;
                            let cbase = j * KS * SUBDIM;
                            out[(i - i0) * M + j] = nearest_centroid(
                                &sv[src..src + SUBDIM],
                                &cents[cbase..cbase + KS * SUBDIM],
                                KS,
                                SUBDIM,
                            );
                        }
                    }
                });
            }
        });
    }

    // Train coarse (IVF) centroids on a full-dimension sample.
    let coarse = {
        let mut sample = vec![0f32; SAMPLE_COARSE * DIM];
        let stride = n / SAMPLE_COARSE;
        for si in 0..SAMPLE_COARSE {
            let src = si * stride * DIM;
            sample[si * DIM..(si + 1) * DIM].copy_from_slice(&data[src..src + DIM]);
        }
        kmeans_full(&sample, SAMPLE_COARSE, DIM, K_COARSE, KMEANS_COARSE_ITERS)
    };

    // Assign all vectors to coarse clusters (parallel).
    let assign = assign_clusters(data, n, &coarse);

    // Build cluster offsets + ids (counting sort).
    let mut counts = vec![0u32; K_COARSE];
    for &a in &assign {
        counts[a as usize] += 1;
    }
    let mut offsets = vec![0u32; K_COARSE + 1];
    let mut acc = 0u32;
    for c in 0..K_COARSE {
        offsets[c] = acc;
        acc += counts[c];
    }
    offsets[K_COARSE] = acc;
    let mut cluster_ids = vec![0u32; n];
    let mut cur = offsets[..K_COARSE].to_vec();
    for i in 0..n {
        let c = assign[i] as usize;
        cluster_ids[cur[c] as usize] = i as u32;
        cur[c] += 1;
    }

    // Permute codes into cluster-major order so scans are sequential.
    let mut codes_cm = vec![0u8; n * M];
    for c in 0..K_COARSE {
        let s = offsets[c] as usize;
        let e = offsets[c + 1] as usize;
        for p in s..e {
            let i = cluster_ids[p] as usize;
            codes_cm[p * M..(p + 1) * M].copy_from_slice(&codes[i * M..(i + 1) * M]);
        }
    }

    PqIndex {
        centroids,
        codes: codes_cm,
        coarse,
        cluster_offsets: offsets,
        cluster_ids,
        n,
    }
}

fn assign_clusters(data: &[f32], n: usize, coarse: &[f32]) -> Vec<u32> {
    let k = K_COARSE;
    let mut assign = vec![0u32; n];
    let coarse = coarse;
    let mut rem = assign.as_mut_slice();
    std::thread::scope(|s| {
        let chunk = (n + BUILD_THREADS - 1) / BUILD_THREADS;
        for t in 0..BUILD_THREADS {
            let i0 = t * chunk;
            let i1 = (i0 + chunk).min(n);
            if i0 >= i1 {
                continue;
            }
            let len = i1 - i0;
            let (out, rest) = std::mem::take(&mut rem).split_at_mut(len);
            rem = rest;
            let (coarse, data) = (coarse, data);
            s.spawn(move || {
                for i in i0..i1 {
                    let v = &data[i * DIM..(i + 1) * DIM];
                    let mut best = 0usize;
                    let mut bd = f32::INFINITY;
                    for c in 0..k {
                        let d = l2_sq_fast(v, &coarse[c * DIM..(c + 1) * DIM]);
                        if d < bd {
                            bd = d;
                            best = c;
                        }
                    }
                    out[i - i0] = best as u32;
                }
            });
        }
    });
    assign
}

fn kmeans_full(samples: &[f32], num: usize, dim: usize, k: usize, iters: usize) -> Vec<f32> {
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15u64 ^ (num as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let rand_idx = |rng: &mut u64| -> usize {
        *rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*rng >> 33) % num as u64) as usize
    };

    let mut centroids = vec![0f32; k * dim];
    for c in 0..k {
        let idx = rand_idx(&mut rng);
        centroids[c * dim..(c + 1) * dim].copy_from_slice(&samples[idx * dim..(idx + 1) * dim]);
    }

    for _ in 0..iters {
        let mut sums = vec![0f64; k * dim];
        let mut counts = vec![0u64; k];
        let cents = centroids.as_slice();
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            let chunk = (num + BUILD_THREADS - 1) / BUILD_THREADS;
            for t in 0..BUILD_THREADS {
                let i0 = t * chunk;
                let i1 = (i0 + chunk).min(num);
                if i0 >= i1 {
                    continue;
                }
                let (samples, cents) = (samples, cents);
                handles.push(s.spawn(move || {
                    let mut ls = vec![0f64; k * dim];
                    let mut lc = vec![0u64; k];
                    for i in i0..i1 {
                        let v = &samples[i * dim..(i + 1) * dim];
                        let mut best = 0usize;
                        let mut bd = f32::INFINITY;
                        for c in 0..k {
                            let d = l2_sq_fast(v, &cents[c * dim..(c + 1) * dim]);
                            if d < bd {
                                bd = d;
                                best = c;
                            }
                        }
                        lc[best] += 1;
                        for t2 in 0..dim {
                            ls[best * dim + t2] += v[t2] as f64;
                        }
                    }
                    (ls, lc)
                }));
            }
            for h in handles {
                let (ls, lc) = h.join().unwrap();
                for c in 0..k {
                    counts[c] += lc[c];
                    for t2 in 0..dim {
                        sums[c * dim + t2] += ls[c * dim + t2];
                    }
                }
            }
        });
        for c in 0..k {
            if counts[c] > 0 {
                for t2 in 0..dim {
                    centroids[c * dim + t2] = (sums[c * dim + t2] / counts[c] as f64) as f32;
                }
            } else {
                let idx = rand_idx(&mut rng);
                centroids[c * dim..(c + 1) * dim].copy_from_slice(&samples[idx * dim..(idx + 1) * dim]);
            }
        }
    }
    centroids
}

#[inline]
fn nearest_centroid(v: &[f32], cents: &[f32], k: usize, sd: usize) -> u8 {
    let mut best = 0u8;
    let mut bd = f32::INFINITY;
    for c in 0..k {
        let base = c * sd;
        let mut s = 0f32;
        for t in 0..sd {
            let d = v[t] - cents[base + t];
            s += d * d;
        }
        if s < bd {
            bd = s;
            best = c as u8;
        }
    }
    best
}

fn kmeans(samples: &[f32], num: usize, sd: usize, k: usize, iters: usize) -> Vec<f32> {
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15u64 ^ (num as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let rand_idx = |rng: &mut u64| -> usize {
        *rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*rng >> 33) % num as u64) as usize
    };

    let mut centroids = vec![0f32; k * sd];
    for c in 0..k {
        let idx = rand_idx(&mut rng);
        centroids[c * sd..(c + 1) * sd].copy_from_slice(&samples[idx * sd..(idx + 1) * sd]);
    }

    let mut assign = vec![0u32; num];
    for _ in 0..iters {
        let mut sums = vec![0f64; k * sd];
        let mut counts = vec![0u64; k];
        for s in 0..num {
            let v = &samples[s * sd..(s + 1) * sd];
            let mut best = 0usize;
            let mut bd = f32::INFINITY;
            for c in 0..k {
                let base = c * sd;
                let mut d = 0f32;
                for t in 0..sd {
                    let dd = v[t] - centroids[base + t];
                    d += dd * dd;
                }
                if d < bd {
                    bd = d;
                    best = c;
                }
            }
            assign[s] = best as u32;
            counts[best] += 1;
            for t in 0..sd {
                sums[best * sd + t] += v[t] as f64;
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                for t in 0..sd {
                    centroids[c * sd + t] = (sums[c * sd + t] / counts[c] as f64) as f32;
                }
            } else {
                let idx = rand_idx(&mut rng);
                centroids[c * sd..(c + 1) * sd].copy_from_slice(&samples[idx * sd..(idx + 1) * sd]);
            }
        }
    }
    centroids
}
