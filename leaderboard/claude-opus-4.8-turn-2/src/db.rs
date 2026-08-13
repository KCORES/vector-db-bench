use crate::api::*;
use crate::distance::l2_sq;
use parking_lot::RwLock;
use rayon::prelude::*;

const DIM: usize = 128;
const NLIST: usize = 1024;
const NPROBE: usize = 22;

pub struct VectorDB {
    inner: RwLock<Storage>,
    index: RwLock<Option<IvfIndex>>,
}

struct Storage {
    data: Vec<f32>,
    ids: Vec<u64>,
}

struct IvfIndex {
    nlist: usize,
    centroids: Vec<f32>, // nlist * DIM
    list_data: Vec<Vec<f32>>,
    list_ids: Vec<Vec<u64>>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: RwLock::new(Storage {
                data: Vec::new(),
                ids: Vec::new(),
            }),
            index: RwLock::new(None),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut s = self.inner.write();
        s.ids.push(id);
        s.data.extend_from_slice(&vector);
        *self.index.write() = None;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut s = self.inner.write();
        let n = vectors.len();
        s.data.reserve(n * DIM);
        s.ids.reserve(n);
        for (id, v) in vectors {
            s.ids.push(id);
            s.data.extend_from_slice(&v);
        }
        drop(s);
        *self.index.write() = None;
        n
    }

    fn ensure_index(&self) {
        if self.index.read().is_some() {
            return;
        }
        let mut guard = self.index.write();
        if guard.is_some() {
            return;
        }
        let s = self.inner.read();
        let n = s.ids.len();
        if n == 0 {
            return;
        }
        *guard = Some(build_ivf(&s.data, &s.ids, n));
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        self.ensure_index();
        let k = (top_k as usize).max(1);
        let idx_guard = self.index.read();
        let idx = match idx_guard.as_ref() {
            Some(i) => i,
            None => return Vec::new(),
        };

        let nprobe = NPROBE.min(idx.nlist);
        let mut ctk = TopKIdx::new(nprobe);
        for c in 0..idx.nlist {
            let off = c * DIM;
            let d = l2_sq(vector, &idx.centroids[off..off + DIM]);
            ctk.push(d, c as u32);
        }

        let mut tk = TopK::new(k);
        for &(_, c) in &ctk.items {
            let c = c as usize;
            let data = &idx.list_data[c];
            let ids = &idx.list_ids[c];
            let m = ids.len();
            let mut i = 0;
            while i < m {
                let off = i * DIM;
                let d = l2_sq(vector, &data[off..off + DIM]);
                tk.push(d, ids[i]);
                i += 1;
            }
        }
        let mut out = tk.items;
        out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        out.into_iter()
            .map(|(d, id)| SearchResult {
                id,
                distance: (d as f64).sqrt(),
            })
            .collect()
    }
}

fn build_ivf(data: &[f32], ids: &[u64], n: usize) -> IvfIndex {
    let nlist = NLIST.min(n.max(1));

    let mut centroids = vec![0.0f32; nlist * DIM];
    let stride = n / nlist;
    for c in 0..nlist {
        let src = (c * stride) * DIM;
        centroids[c * DIM..c * DIM + DIM].copy_from_slice(&data[src..src + DIM]);
    }

    let sample_size = (n).min(200_000);
    let sample_stride = (n / sample_size).max(1);

    let iters = 15;
    for _ in 0..iters {
        let nthreads = rayon::current_num_threads();
        let sums: Vec<(Vec<f64>, Vec<u32>)> = (0..nthreads)
            .into_par_iter()
            .map(|t| {
                let mut sum = vec![0.0f64; nlist * DIM];
                let mut cnt = vec![0u32; nlist];
                let mut i = t;
                while i < sample_size {
                    let vi = i * sample_stride;
                    let off = vi * DIM;
                    let v = &data[off..off + DIM];
                    let c = nearest_centroid(v, &centroids, nlist);
                    let so = c * DIM;
                    for d in 0..DIM {
                        sum[so + d] += v[d] as f64;
                    }
                    cnt[c] += 1;
                    i += nthreads;
                }
                (sum, cnt)
            })
            .collect();

        let mut total_sum = vec![0.0f64; nlist * DIM];
        let mut total_cnt = vec![0u32; nlist];
        for (sum, cnt) in sums {
            for j in 0..nlist * DIM {
                total_sum[j] += sum[j];
            }
            for c in 0..nlist {
                total_cnt[c] += cnt[c];
            }
        }
        for c in 0..nlist {
            if total_cnt[c] > 0 {
                let inv = 1.0 / total_cnt[c] as f64;
                let so = c * DIM;
                for d in 0..DIM {
                    centroids[so + d] = (total_sum[so + d] * inv) as f32;
                }
            }
        }
    }

    let nthreads = rayon::current_num_threads();
    let buckets: Vec<Vec<Vec<u32>>> = (0..nthreads)
        .into_par_iter()
        .map(|t| {
            let mut b: Vec<Vec<u32>> = vec![Vec::new(); nlist];
            let mut i = t;
            while i < n {
                let off = i * DIM;
                let v = &data[off..off + DIM];
                let c = nearest_centroid(v, &centroids, nlist);
                b[c].push(i as u32);
                i += nthreads;
            }
            b
        })
        .collect();

    let mut list_data: Vec<Vec<f32>> = Vec::with_capacity(nlist);
    let mut list_ids: Vec<Vec<u64>> = Vec::with_capacity(nlist);
    for c in 0..nlist {
        let mut count = 0usize;
        for b in &buckets {
            count += b[c].len();
        }
        let mut ld = Vec::with_capacity(count * DIM);
        let mut li = Vec::with_capacity(count);
        for b in &buckets {
            for &vi in &b[c] {
                let off = vi as usize * DIM;
                ld.extend_from_slice(&data[off..off + DIM]);
                li.push(ids[vi as usize]);
            }
        }
        list_data.push(ld);
        list_ids.push(li);
    }

    IvfIndex {
        nlist,
        centroids,
        list_data,
        list_ids,
    }
}

#[inline]
fn nearest_centroid(v: &[f32], centroids: &[f32], nlist: usize) -> usize {
    let mut best = f32::INFINITY;
    let mut bi = 0;
    for c in 0..nlist {
        let off = c * DIM;
        let d = l2_sq(v, &centroids[off..off + DIM]);
        if d < best {
            best = d;
            bi = c;
        }
    }
    bi
}

struct TopK {
    k: usize,
    items: Vec<(f32, u64)>,
    max_idx: usize,
}

impl TopK {
    fn new(k: usize) -> Self {
        TopK {
            k,
            items: Vec::with_capacity(k),
            max_idx: 0,
        }
    }

    #[inline]
    fn recompute_max(&mut self) {
        let mut mi = 0;
        let mut mv = self.items[0].0;
        for i in 1..self.items.len() {
            if self.items[i].0 > mv {
                mv = self.items[i].0;
                mi = i;
            }
        }
        self.max_idx = mi;
    }

    #[inline]
    fn push(&mut self, dist: f32, id: u64) {
        if self.items.len() < self.k {
            self.items.push((dist, id));
            if self.items.len() == self.k {
                self.recompute_max();
            }
        } else if dist < self.items[self.max_idx].0 {
            self.items[self.max_idx] = (dist, id);
            self.recompute_max();
        }
    }
}

struct TopKIdx {
    k: usize,
    items: Vec<(f32, u32)>,
    max_idx: usize,
}

impl TopKIdx {
    fn new(k: usize) -> Self {
        TopKIdx {
            k,
            items: Vec::with_capacity(k),
            max_idx: 0,
        }
    }

    #[inline]
    fn recompute_max(&mut self) {
        let mut mi = 0;
        let mut mv = self.items[0].0;
        for i in 1..self.items.len() {
            if self.items[i].0 > mv {
                mv = self.items[i].0;
                mi = i;
            }
        }
        self.max_idx = mi;
    }

    #[inline]
    fn push(&mut self, dist: f32, id: u32) {
        if self.items.len() < self.k {
            self.items.push((dist, id));
            if self.items.len() == self.k {
                self.recompute_max();
            }
        } else if dist < self.items[self.max_idx].0 {
            self.items[self.max_idx] = (dist, id);
            self.recompute_max();
        }
    }
}
