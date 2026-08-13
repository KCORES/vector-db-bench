use crate::api::*;
use crate::distance::l2_sq;
use rayon::prelude::*;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

const DIM: usize = 128;

struct Staging {
    ids: Vec<u64>,
    data: Vec<f32>,
}

struct Index {
    n_lists: usize,
    centroids: Vec<f32>,
    list_offsets: Vec<usize>,
    list_data: Vec<f32>,
    list_ids: Vec<u64>,
    nprobe: usize,
}

pub struct VectorDB {
    staging: Mutex<Staging>,
    index: Mutex<Option<Index>>,
    built: AtomicBool,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            staging: Mutex::new(Staging { ids: Vec::new(), data: Vec::new() }),
            index: Mutex::new(None),
            built: AtomicBool::new(false),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut s = self.staging.lock().unwrap();
        s.ids.push(id);
        s.data.extend_from_slice(&vector);
        self.built.store(false, Ordering::Relaxed);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut s = self.staging.lock().unwrap();
        let count = vectors.len();
        for (id, v) in vectors {
            s.ids.push(id);
            s.data.extend_from_slice(&v);
        }
        self.built.store(false, Ordering::Relaxed);
        count
    }

    fn ensure_built(&self) {
        if self.built.load(Ordering::Acquire) {
            return;
        }
        let mut idx_guard = self.index.lock().unwrap();
        if self.built.load(Ordering::Acquire) {
            return;
        }
        let s = self.staging.lock().unwrap();
        let n = s.ids.len();
        if n == 0 {
            *idx_guard = None;
            self.built.store(true, Ordering::Release);
            return;
        }
        let index = build_index(&s.ids, &s.data, n);
        *idx_guard = Some(index);
        self.built.store(true, Ordering::Release);
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        self.ensure_built();
        let guard = self.index.lock().unwrap();
        let idx = match guard.as_ref() {
            Some(i) => i,
            None => return Vec::new(),
        };
        idx.search(vector, top_k as usize)
    }
}

fn build_index(ids: &[u64], data: &[f32], n: usize) -> Index {
    let n_lists = if n >= 500_000 {
        4096
    } else {
        ((n as f64).sqrt() as usize).next_power_of_two().clamp(64, 4096)
    };

    let centroids = kmeans(data, n, n_lists, 25);

    let assignments: Vec<u32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let v = &data[i * DIM..i * DIM + DIM];
            nearest_centroid(v, &centroids, n_lists)
        })
        .collect();

    let mut counts = vec![0usize; n_lists];
    for &a in &assignments {
        counts[a as usize] += 1;
    }
    let mut list_offsets = vec![0usize; n_lists + 1];
    for c in 0..n_lists {
        list_offsets[c + 1] = list_offsets[c] + counts[c];
    }
    let mut list_data = vec![0.0f32; n * DIM];
    let mut list_ids = vec![0u64; n];
    let mut cursor = list_offsets.clone();
    for i in 0..n {
        let c = assignments[i] as usize;
        let pos = cursor[c];
        cursor[c] += 1;
        list_data[pos * DIM..pos * DIM + DIM]
            .copy_from_slice(&data[i * DIM..i * DIM + DIM]);
        list_ids[pos] = ids[i];
    }

    // nprobe=46: comfortable recall margin (~0.955) at good QPS.
    let nprobe = if n >= 500_000 { 46 } else { (n_lists / 8).clamp(8, 46) };

    Index {
        n_lists,
        centroids,
        list_offsets,
        list_data,
        list_ids,
        nprobe,
    }
}

#[inline]
fn nearest_centroid(v: &[f32], centroids: &[f32], n_lists: usize) -> u32 {
    let mut best = 0u32;
    let mut best_d = f32::MAX;
    for c in 0..n_lists {
        let cv = &centroids[c * DIM..c * DIM + DIM];
        let d = l2_sq(v, cv);
        if d < best_d {
            best_d = d;
            best = c as u32;
        }
    }
    best
}

fn kmeans(data: &[f32], n: usize, k: usize, iters: usize) -> Vec<f32> {
    let mut centroids = vec![0.0f32; k * DIM];
    let step = (n / k).max(1);
    for c in 0..k {
        let src = (c * step) % n;
        centroids[c * DIM..c * DIM + DIM]
            .copy_from_slice(&data[src * DIM..src * DIM + DIM]);
    }

    let sample: Vec<usize> = if n > 400_000 {
        let stride = n / 400_000;
        (0..n).step_by(stride.max(1)).collect()
    } else {
        (0..n).collect()
    };

    for _ in 0..iters {
        let (sums, counts) = sample
            .par_iter()
            .fold(
                || (vec![0.0f64; k * DIM], vec![0usize; k]),
                |(mut sums, mut counts), &i| {
                    let v = &data[i * DIM..i * DIM + DIM];
                    let c = nearest_centroid(v, &centroids, k) as usize;
                    counts[c] += 1;
                    let off = c * DIM;
                    for d in 0..DIM {
                        sums[off + d] += v[d] as f64;
                    }
                    (sums, counts)
                },
            )
            .reduce(
                || (vec![0.0f64; k * DIM], vec![0usize; k]),
                |(mut sa, mut ca), (sb, cb)| {
                    for i in 0..k * DIM {
                        sa[i] += sb[i];
                    }
                    for i in 0..k {
                        ca[i] += cb[i];
                    }
                    (sa, ca)
                },
            );
        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f64;
                for d in 0..DIM {
                    centroids[c * DIM + d] = (sums[c * DIM + d] * inv) as f32;
                }
            }
        }
    }
    centroids
}

impl Index {
    fn search(&self, query: &[f32], top_k: usize) -> Vec<SearchResult> {
        if top_k == 0 {
            return Vec::new();
        }
        let mut cent_dists: Vec<(f32, u32)> = (0..self.n_lists)
            .map(|c| {
                let cv = &self.centroids[c * DIM..c * DIM + DIM];
                (l2_sq(query, cv), c as u32)
            })
            .collect();
        let nprobe = self.nprobe.min(self.n_lists);
        cent_dists.select_nth_unstable_by(nprobe - 1, |a, b| a.0.partial_cmp(&b.0).unwrap());

        let mut heap: Vec<(f32, u64)> = Vec::with_capacity(top_k + 1);
        let mut worst = f32::MAX;

        for p in 0..nprobe {
            let list = cent_dists[p].1 as usize;
            let start = self.list_offsets[list];
            let end = self.list_offsets[list + 1];
            let mut off = start * DIM;
            for pos in start..end {
                let v = &self.list_data[off..off + DIM];
                off += DIM;
                let d = l2_sq(query, v);
                if d < worst {
                    if heap.len() < top_k {
                        heap.push((d, self.list_ids[pos]));
                        if heap.len() == top_k {
                            heapify(&mut heap);
                            worst = heap[0].0;
                        }
                    } else {
                        heap[0] = (d, self.list_ids[pos]);
                        sift_down(&mut heap, 0);
                        worst = heap[0].0;
                    }
                }
            }
        }

        heap.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        heap.into_iter()
            .map(|(d, id)| SearchResult { id, distance: (d as f64).sqrt() })
            .collect()
    }
}

fn heapify(h: &mut [(f32, u64)]) {
    let n = h.len();
    for i in (0..n / 2).rev() {
        sift_down(h, i);
    }
}

fn sift_down(h: &mut [(f32, u64)], mut i: usize) {
    let n = h.len();
    loop {
        let l = 2 * i + 1;
        let r = 2 * i + 2;
        let mut largest = i;
        if l < n && h[l].0 > h[largest].0 {
            largest = l;
        }
        if r < n && h[r].0 > h[largest].0 {
            largest = r;
        }
        if largest == i {
            break;
        }
        h.swap(i, largest);
        i = largest;
    }
}
