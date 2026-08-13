use crate::api::*;
use crate::distance::l2_distance;
use std::sync::RwLock;
use rayon::prelude::*;

pub const DIM: usize = 128;

struct IvfIndex {
    nlist: usize,
    nprobe: usize,
    centroids: Vec<f32>, // nlist * DIM
    ids: Vec<u64>,
    data: Vec<f32>,      // total_vecs * DIM, cluster-contiguous
    offsets: Vec<usize>, // nlist+1 (vector index boundaries)
}

struct Inner {
    pending_ids: Vec<u64>,
    pending_data: Vec<f32>,
    index: Option<IvfIndex>,
    dirty: bool,
}

pub struct VectorDB {
    inner: RwLock<Inner>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: RwLock::new(Inner {
                pending_ids: Vec::new(),
                pending_data: Vec::new(),
                index: None,
                dirty: false,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write().unwrap();
        inner.pending_ids.push(id);
        inner.pending_data.extend_from_slice(&vector);
        inner.dirty = true;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut inner = self.inner.write().unwrap();
        inner.pending_ids.reserve(count);
        inner.pending_data.reserve(count * DIM);
        for (id, vec) in vectors {
            inner.pending_ids.push(id);
            inner.pending_data.extend_from_slice(&vec);
        }
        inner.dirty = true;
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let top_k = top_k as usize;

        let needs_build = {
            let inner = self.inner.read().unwrap();
            inner.dirty || inner.index.is_none()
        };
        if needs_build {
            let mut inner = self.inner.write().unwrap();
            if inner.dirty || inner.index.is_none() {
                let idx = build_index(&inner.pending_data, &inner.pending_ids);
                inner.index = Some(idx);
                inner.dirty = false;
            }
        }

        let inner = self.inner.read().unwrap();
        let idx = inner.index.as_ref().unwrap();
        let n = idx.ids.len();
        if n == 0 || top_k == 0 {
            return Vec::new();
        }

        let nlist = idx.nlist;
        let nprobe = idx.nprobe;

        // Find closest nprobe centroids
        let mut cent_dists: Vec<(f32, u32)> = Vec::with_capacity(nlist);
        for c in 0..nlist {
            let start = c * DIM;
            let cent = &idx.centroids[start..start + DIM];
            cent_dists.push((l2_distance(cent, vector), c as u32));
        }
        if nprobe < nlist {
            cent_dists.select_nth_unstable_by(nprobe - 1, |a, b| {
                a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
            });
            cent_dists.truncate(nprobe);
        }

        let data = &idx.data;
        let ids = &idx.ids;
        let offsets = &idx.offsets;

        // Parallel search across clusters (nprobe should be >= num threads for good balance)
        let partials: Vec<Vec<(f32, u64)>> = cent_dists
            .par_iter()
            .map(|(_, c)| {
                let c = *c as usize;
                let vstart = offsets[c];
                let vend = offsets[c + 1];
                // Use optimized scanning
                scan_cluster(data, ids, vector, vstart, vend, top_k)
            })
            .collect();

        let mut merged: Vec<(f32, u64)> = Vec::with_capacity(top_k);
        for p in partials {
            for (d, id) in p {
                if merged.len() < top_k {
                    merged.push((d, id));
                    if merged.len() == top_k {
                        make_max_heap(&mut merged);
                    }
                } else if d < merged[0].0 {
                    merged[0] = (d, id);
                    sift_down(&mut merged, 0);
                }
            }
        }

        merged.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        merged
            .into_iter()
            .map(|(d, id)| SearchResult {
                id,
                distance: d as f64,
            })
            .collect()
    }
}

#[inline(always)]
fn scan_cluster(
    data: &[f32],
    ids: &[u64],
    query: &[f32],
    vstart: usize,
    vend: usize,
    top_k: usize,
) -> Vec<(f32, u64)> {
    let mut best: Vec<(f32, u64)> = Vec::with_capacity(top_k);
    let qp = query.as_ptr();
    let dp = data.as_ptr();
    let ip = ids.as_ptr();

    let start_off = vstart * DIM;
    let end_off = vend * DIM;
    let mut off = start_off;

    // Threshold once heap is full
    while off < end_off {
        unsafe {
            // Prefetch next vectors
            if off + DIM * 2 < end_off {
                #[cfg(target_arch = "x86_64")]
                {
                    use std::arch::x86_64::_mm_prefetch;
                    _mm_prefetch(dp.add(off + DIM) as *const i8, 3); // _MM_HINT_T0
                    _mm_prefetch(dp.add(off + DIM * 2) as *const i8, 2); // _MM_HINT_T1
                }
            }

            let d = l2_distance_ptr(dp.add(off), qp, DIM);
            let vi = off / DIM;
            let id = *ip.add(vi);

            if best.len() < top_k {
                best.push((d, id));
                if best.len() == top_k {
                    make_max_heap(&mut best);
                }
            } else if d < best[0].0 {
                best[0] = (d, id);
                sift_down(&mut best, 0);
            }
        }
        off += DIM;
    }

    best
}

#[inline(always)]
unsafe fn l2_distance_ptr(a: *const f32, b: *const f32, n: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return crate::distance::l2_distance_avx512(std::slice::from_raw_parts(a, n), std::slice::from_raw_parts(b, n));
        }
    }
    let mut sum = 0.0f32;
    for i in 0..n {
        let d = *a.add(i) - *b.add(i);
        sum += d * d;
    }
    sum
}

fn build_index(raw_data: &[f32], raw_ids: &[u64]) -> IvfIndex {
    let n = raw_ids.len();
    if n == 0 {
        return IvfIndex {
            nlist: 1,
            nprobe: 1,
            centroids: vec![0.0f32; DIM],
            ids: Vec::new(),
            data: Vec::new(),
            offsets: vec![0, 0],
        };
    }

    let mut nlist = (n / 500).max(1);
    if nlist > n { nlist = n; }
    if nlist > 4096 { nlist = 4096; }

    let centroids = kmeans(raw_data, n, nlist, 10);

    let assigns: Vec<u32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let start = i * DIM;
            let v = &raw_data[start..start + DIM];
            let mut best_c = 0u32;
            let mut best_d = f32::MAX;
            for c in 0..nlist {
                let cs = c * DIM;
                let cv = &centroids[cs..cs + DIM];
                let d = l2_distance(cv, v);
                if d < best_d {
                    best_d = d;
                    best_c = c as u32;
                }
            }
            best_c
        })
        .collect();

    let mut counts = vec![0usize; nlist];
    for &c in &assigns {
        counts[c as usize] += 1;
    }
    let mut offsets = vec![0usize; nlist + 1];
    for c in 0..nlist {
        offsets[c + 1] = offsets[c] + counts[c];
    }

    let mut new_data = vec![0.0f32; n * DIM];
    let mut new_ids = vec![0u64; n];
    let mut pos = offsets.clone();
    for i in 0..n {
        let c = assigns[i] as usize;
        let dst = pos[c];
        pos[c] += 1;
        let src_start = i * DIM;
        let dst_start = dst * DIM;
        new_data[dst_start..dst_start + DIM].copy_from_slice(&raw_data[src_start..src_start + DIM]);
        new_ids[dst] = raw_ids[i];
    }

    let target_scan = (n / 40).max(20_000);
    let avg_per_cluster = n / nlist;
    let nprobe = (target_scan / avg_per_cluster.max(1)).max(16).min(128);

    IvfIndex {
        nlist,
        nprobe,
        centroids,
        ids: new_ids,
        data: new_data,
        offsets,
    }
}

fn kmeans(data: &[f32], n: usize, k: usize, iters: usize) -> Vec<f32> {
    let k = k.min(n);
    let mut centroids: Vec<f32> = vec![0.0f32; k * DIM];

    centroids[0..DIM].copy_from_slice(&data[0..DIM]);
    let mut min_d2: Vec<f32> = vec![f32::MAX; n];

    for c_idx in 1..k {
        let last_c_start = (c_idx - 1) * DIM;
        let last_c = &centroids[last_c_start..last_c_start + DIM];
        min_d2
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, md)| {
                let start = i * DIM;
                let v = &data[start..start + DIM];
                let d = l2_distance(v, last_c);
                if d < *md {
                    *md = d;
                }
            });
        let mut best_i = 0;
        let mut best_d = -1.0f32;
        for i in 0..n {
            if min_d2[i] > best_d {
                best_d = min_d2[i];
                best_i = i;
            }
        }
        let src = best_i * DIM;
        centroids[c_idx * DIM..(c_idx + 1) * DIM].copy_from_slice(&data[src..src + DIM]);
    }

    let mut assignments: Vec<u32> = vec![0u32; n];

    for _iter in 0..iters {
        assignments
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, a)| {
                let start = i * DIM;
                let v = &data[start..start + DIM];
                let mut best_c = 0u32;
                let mut best_d = f32::MAX;
                for c in 0..k {
                    let cs = c * DIM;
                    let cv = &centroids[cs..cs + DIM];
                    let d = l2_distance(cv, v);
                    if d < best_d {
                        best_d = d;
                        best_c = c as u32;
                    }
                }
                *a = best_c;
            });

        let new_centroids: Vec<Vec<f32>> = (0..k)
            .into_par_iter()
            .map(|c| {
                let mut s = vec![0.0f64; DIM];
                let mut cnt = 0u64;
                for i in 0..n {
                    if assignments[i] as usize == c {
                        let start = i * DIM;
                        for d in 0..DIM {
                            s[d] += data[start + d] as f64;
                        }
                        cnt += 1;
                    }
                }
                let mut out = vec![0.0f32; DIM];
                if cnt > 0 {
                    for d in 0..DIM {
                        out[d] = (s[d] / cnt as f64) as f32;
                    }
                } else {
                    out.copy_from_slice(&centroids[c * DIM..(c + 1) * DIM]);
                }
                out
            })
            .collect();

        for c in 0..k {
            centroids[c * DIM..(c + 1) * DIM].copy_from_slice(&new_centroids[c]);
        }
    }

    centroids
}

fn make_max_heap(v: &mut [(f32, u64)]) {
    let n = v.len();
    for i in (0..n / 2).rev() {
        sift_down(v, i);
    }
}

fn sift_down(v: &mut [(f32, u64)], mut i: usize) {
    let n = v.len();
    loop {
        let left = 2 * i + 1;
        let right = 2 * i + 2;
        let mut largest = i;
        if left < n && v[left].0 > v[largest].0 {
            largest = left;
        }
        if right < n && v[right].0 > v[largest].0 {
            largest = right;
        }
        if largest == i {
            break;
        }
        v.swap(i, largest);
        i = largest;
    }
}
