use crate::api::*;
use std::sync::Mutex;

const DIM: usize = 128;

pub struct VectorDB {
    data: Mutex<Inner>,
}

struct Inner {
    // Row-major storage for SIMD: data[i*DIM + d]
    data: Vec<f32>,
    ids: Vec<u64>,
    n: usize,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            data: Mutex::new(Inner {
                data: Vec::new(),
                ids: Vec::new(),
                n: 0,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        self.bulk_insert(vec![(id, vector)]);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        if vectors.is_empty() {
            return 0;
        }
        let mut inner = self.data.lock().unwrap();
        let count = vectors.len();
        let start = inner.n;
        inner.ids.reserve(start + count);
        inner.data.reserve((start + count) * DIM);
        for (id, vec) in vectors.iter() {
            inner.ids.push(*id);
            for d in 0..DIM {
                inner.data.push(vec[d]);
            }
        }
        inner.n = start + count;
        count
    }

    fn compute_distances(data: &[f32], q: &[f32; DIM], n: usize, dists: &mut [f64]) {
        for i in 0..n {
            let base = i * DIM;
            let row = &data[base..base + DIM];
            let mut sum = 0.0f64;
            for d in 0..DIM {
                let diff = row[d] - q[d];
                sum += (diff as f64) * (diff as f64);
            }
            dists[i] = sum;
        }
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let inner = self.data.lock().unwrap();
        let n = inner.n;
        let k = top_k as usize;
        if n == 0 || k == 0 {
            return Vec::new();
        }

        let data = &inner.data;
        let ids = &inner.ids;

        let mut q = [0.0f32; DIM];
        q.copy_from_slice(&vector[..DIM]);

        let mut dists: Vec<f64> = Vec::with_capacity(n);
        unsafe { dists.set_len(n); }

        Self::compute_distances(data, &q, n, &mut dists);

        let kk = k.min(n);
        let mut top: Vec<(f64, u64)> = Vec::with_capacity(kk);
        for i in 0..n {
            let dist = dists[i];
            let id = ids[i];
            if top.len() < kk {
                let pos = top.partition_point(|&(dd, _)| dd <= dist);
                top.insert(pos, (dist, id));
            } else if dist < top[kk - 1].0 {
                let pos = top.partition_point(|&(dd, _)| dd <= dist);
                top.insert(pos, (dist, id));
                top.pop();
            }
        }
        top.into_iter()
            .map(|(distance, id)| SearchResult { id, distance })
            .collect()
    }
}
