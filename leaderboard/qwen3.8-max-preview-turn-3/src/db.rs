use crate::api::*;
use crate::distance::{l2_distance, nearest_centroid, scan_sq8};
use rayon::prelude::*;
use std::collections::BinaryHeap;
use std::sync::RwLock;

const DIM: usize = 128;
const N_CENTROIDS: usize = 2048;
const N_PROBE: usize = 48;
const KMEANS_ITERS: usize = 10;
const SAMPLE_SIZE: usize = 150_000;

struct Index {
    centroids: Vec<f32>,
    clustered_data: Vec<f32>,
    clustered_ids: Vec<u64>,
    offsets: Vec<u32>,
    quantized: Vec<u8>,
    scale: Vec<f32>,
    minv: Vec<f32>,
}

pub struct VectorDB {
    data: RwLock<Vec<f32>>,
    ids: RwLock<Vec<u64>>,
    index: RwLock<Option<Index>>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            data: RwLock::new(Vec::new()),
            ids: RwLock::new(Vec::new()),
            index: RwLock::new(None),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut data = self.data.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        data.extend_from_slice(&vector);
        ids.push(id);
        *self.index.write().unwrap() = None;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut data = self.data.write().unwrap();
        let mut ids = self.ids.write().unwrap();
        data.reserve(count * DIM);
        ids.reserve(count);
        for (id, v) in vectors {
            data.extend_from_slice(&v);
            ids.push(id);
        }
        *self.index.write().unwrap() = None;
        count
    }

    fn build_index(data: &[f32], ids: &[u64]) -> Index {
        let n = ids.len();

        let sample_n0 = SAMPLE_SIZE.min(n);
        let step = (n / sample_n0).max(1);
        let mut sample: Vec<f32> = Vec::with_capacity(sample_n0 * DIM);
        let mut i = 0;
        let mut taken = 0;
        while taken < sample_n0 && i < n {
            sample.extend_from_slice(&data[i * DIM..(i + 1) * DIM]);
            i += step;
            taken += 1;
        }
        let sample_n = taken;

        let mut centroids: Vec<f32> = Vec::with_capacity(N_CENTROIDS * DIM);
        let cstep = (sample_n / N_CENTROIDS).max(1);
        for c in 0..N_CENTROIDS {
            let idx = (c * cstep).min(sample_n - 1);
            centroids.extend_from_slice(&sample[idx * DIM..(idx + 1) * DIM]);
        }

        let mut assign: Vec<u32> = vec![0; sample_n];
        let mut sums: Vec<f64> = vec![0.0; N_CENTROIDS * DIM];
        let mut counts: Vec<u32> = vec![0; N_CENTROIDS];

        for _iter in 0..KMEANS_ITERS {
            assign.par_chunks_mut(4096).enumerate().for_each(|(chunk, am)| {
                let base = chunk * 4096;
                for j in 0..am.len() {
                    let p = base + j;
                    let v = &sample[p * DIM..(p + 1) * DIM];
                    am[j] = nearest_centroid(v, &centroids);
                }
            });

            for s in sums.iter_mut() {
                *s = 0.0;
            }
            for c in counts.iter_mut() {
                *c = 0;
            }
            for p in 0..sample_n {
                let c = assign[p] as usize;
                counts[c] += 1;
                let off = c * DIM;
                let v = &sample[p * DIM..(p + 1) * DIM];
                for d in 0..DIM {
                    sums[off + d] += v[d] as f64;
                }
            }
            for c in 0..N_CENTROIDS {
                if counts[c] > 0 {
                    let off = c * DIM;
                    let inv = 1.0 / counts[c] as f64;
                    for d in 0..DIM {
                        centroids[off + d] = (sums[off + d] * inv) as f32;
                    }
                }
            }
        }

        let mut all_assign: Vec<u32> = vec![0; n];
        all_assign.par_chunks_mut(4096).enumerate().for_each(|(chunk, am)| {
            let base = chunk * 4096;
            for j in 0..am.len() {
                let p = base + j;
                let v = &data[p * DIM..(p + 1) * DIM];
                am[j] = nearest_centroid(v, &centroids);
            }
        });

        let mut offsets: Vec<u32> = vec![0; N_CENTROIDS + 1];
        for &c in all_assign.iter() {
            offsets[c as usize + 1] += 1;
        }
        for c in 0..N_CENTROIDS {
            offsets[c + 1] += offsets[c];
        }

        let mut clustered_data: Vec<f32> = vec![0.0; n * DIM];
        let mut clustered_ids: Vec<u64> = vec![0; n];
        let mut cursor: Vec<u32> = offsets[..N_CENTROIDS].to_vec();
        for p in 0..n {
            let c = all_assign[p] as usize;
            let pos = cursor[c] as usize;
            cursor[c] += 1;
            clustered_data[pos * DIM..(pos + 1) * DIM]
                .copy_from_slice(&data[p * DIM..(p + 1) * DIM]);
            clustered_ids[pos] = ids[p];
        }

        let mut minv: Vec<f32> = vec![f32::MAX; DIM];
        let mut maxv: Vec<f32> = vec![f32::MIN; DIM];
        for p in 0..n {
            let off = p * DIM;
            for d in 0..DIM {
                let x = clustered_data[off + d];
                if x < minv[d] {
                    minv[d] = x;
                }
                if x > maxv[d] {
                    maxv[d] = x;
                }
            }
        }
        let mut scale: Vec<f32> = vec![0.0; DIM];
        for d in 0..DIM {
            let range = maxv[d] - minv[d];
            scale[d] = if range > 0.0 { range / 255.0 } else { 1.0 };
        }
        let mut quantized: Vec<u8> = vec![0u8; n * DIM];
        for p in 0..n {
            let off = p * DIM;
            for d in 0..DIM {
                let q = ((clustered_data[off + d] - minv[d]) / scale[d]).round();
                let q = q.clamp(0.0, 255.0) as u8;
                quantized[off + d] = q;
            }
        }

        Index {
            centroids,
            clustered_data,
            clustered_ids,
            offsets,
            quantized,
            scale,
            minv,
        }
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        {
            let idx = self.index.read().unwrap();
            if idx.is_none() {
                drop(idx);
                let data = self.data.read().unwrap();
                let ids = self.ids.read().unwrap();
                let mut idx_w = self.index.write().unwrap();
                if idx_w.is_none() {
                    let built = Self::build_index(&data, &ids);
                    *idx_w = Some(built);
                }
            }
        }

        let idx_guard = self.index.read().unwrap();
        let index = idx_guard.as_ref().unwrap();
        let k = top_k as usize;
        let m = (k * 5).max(64);

        let nc = N_CENTROIDS;
        let mut cdist: Vec<(u64, u32)> = Vec::with_capacity(nc);
        for c in 0..nc {
            let off = c * DIM;
            let d = l2_distance(vector, &index.centroids[off..off + DIM]);
            cdist.push((d.to_bits(), c as u32));
        }
        cdist.sort_unstable();
        let probe = N_PROBE.min(nc);

        let mut coarse: BinaryHeap<(u64, u32)> = BinaryHeap::with_capacity(m + 1);
        for pi in 0..probe {
            let c = cdist[pi].1 as usize;
            let start = index.offsets[c] as usize;
            let end = index.offsets[c + 1] as usize;
            let qslice = &index.quantized[start * DIM..end * DIM];
            scan_sq8(
                vector,
                qslice,
                &index.scale,
                &index.minv,
                start as u32,
                m,
                &mut coarse,
            );
        }

        let mut fine: BinaryHeap<(u64, u64)> = BinaryHeap::with_capacity(k + 1);
        for (_akey, pos) in coarse.into_iter() {
            let pos = pos as usize;
            let off = pos * DIM;
            let d = l2_distance(vector, &index.clustered_data[off..off + DIM]);
            let key = d.to_bits();
            let id = index.clustered_ids[pos];
            if fine.len() < k {
                fine.push((key, id));
            } else if fine.peek().unwrap().0 > key {
                fine.pop();
                fine.push((key, id));
            }
        }

        let mut results: Vec<SearchResult> = fine
            .into_iter()
            .map(|(key, id)| SearchResult { id, distance: f64::from_bits(key) })
            .collect();
        results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        results
    }
}
