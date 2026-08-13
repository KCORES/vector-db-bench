use crate::api::*;
use crate::distance::dot;
use std::cmp::Ordering;
use std::sync::RwLock;

const DIM: usize = 128;
const NUM_CLUSTERS: usize = 4096;
const KMEANS_ITERS: usize = 8;
const NPROBE: usize = 64;

#[derive(Clone, Copy)]
struct Cand {
    dist: f32,
    id: u64,
}

pub struct VectorDB {
    raw_data: RwLock<Vec<f32>>,
    raw_ids: RwLock<Vec<u64>>,
    index: RwLock<Option<IVFIndex>>,
}

struct IVFIndex {
    centroids: Vec<f32>,
    centroid_norms: Vec<f32>,
    cluster_data: Vec<Vec<f32>>,
    cluster_norms: Vec<Vec<f32>>,
    cluster_ids: Vec<Vec<u64>>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            raw_data: RwLock::new(Vec::with_capacity(1_000_000 * DIM)),
            raw_ids: RwLock::new(Vec::with_capacity(1_000_000)),
            index: RwLock::new(None),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        assert_eq!(vector.len(), DIM);
        let mut data = self.raw_data.write().unwrap();
        let mut ids = self.raw_ids.write().unwrap();
        data.extend_from_slice(&vector);
        ids.push(id);
        let mut idx = self.index.write().unwrap();
        *idx = None;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut data = self.raw_data.write().unwrap();
        let mut ids = self.raw_ids.write().unwrap();
        data.reserve(count * DIM);
        ids.reserve(count);
        for (id, vec) in vectors {
            data.extend_from_slice(&vec);
            ids.push(id);
        }
        drop(data);
        drop(ids);
        let mut idx = self.index.write().unwrap();
        *idx = None;
        count
    }

    fn build_index(&self) {
        let data = self.raw_data.read().unwrap();
        let ids = self.raw_ids.read().unwrap();
        let n = ids.len();
        if n == 0 {
            return;
        }
        let k = NUM_CLUSTERS.min(n);

        let mut centroids = vec![0.0f32; k * DIM];
        let step = n / k;
        for c in 0..k {
            let src = (c * step).min(n - 1) * DIM;
            centroids[c * DIM..(c + 1) * DIM].copy_from_slice(&data[src..src + DIM]);
        }

        let mut assignments = vec![0u32; n];

        for _iter in 0..KMEANS_ITERS {
            assign_clusters(&data, n, k, &centroids, &mut assignments);

            let mut new_cent = vec![0.0f32; k * DIM];
            let mut counts = vec![0u32; k];
            for i in 0..n {
                let c = assignments[i] as usize;
                counts[c] += 1;
                let base = i * DIM;
                let cbase = c * DIM;
                for d in 0..DIM {
                    new_cent[cbase + d] += data[base + d];
                }
            }
            for c in 0..k {
                let cbase = c * DIM;
                if counts[c] > 0 {
                    let inv = 1.0 / counts[c] as f32;
                    for d in 0..DIM {
                        new_cent[cbase + d] *= inv;
                    }
                } else {
                    new_cent[cbase..cbase + DIM].copy_from_slice(&centroids[cbase..cbase + DIM]);
                }
            }
            centroids = new_cent;
        }

        assign_clusters(&data, n, k, &centroids, &mut assignments);

        let mut cluster_counts = vec![0u32; k];
        for &c in &assignments {
            cluster_counts[c as usize] += 1;
        }
        let mut cluster_data: Vec<Vec<f32>> = Vec::with_capacity(k);
        let mut cluster_norms: Vec<Vec<f32>> = Vec::with_capacity(k);
        let mut cluster_ids: Vec<Vec<u64>> = Vec::with_capacity(k);
        for c in 0..k {
            cluster_data.push(Vec::with_capacity(cluster_counts[c] as usize * DIM));
            cluster_norms.push(Vec::with_capacity(cluster_counts[c] as usize));
            cluster_ids.push(Vec::with_capacity(cluster_counts[c] as usize));
        }
        for i in 0..n {
            let c = assignments[i] as usize;
            let base = i * DIM;
            let v = &data[base..base + DIM];
            let mut norm = 0.0f32;
            for &x in v {
                norm += x * x;
            }
            cluster_data[c].extend_from_slice(v);
            cluster_norms[c].push(norm);
            cluster_ids[c].push(ids[i]);
        }

        let mut centroid_norms = vec![0.0f32; k];
        for c in 0..k {
            let cbase = c * DIM;
            let mut s = 0.0f32;
            for d in 0..DIM {
                s += centroids[cbase + d] * centroids[cbase + d];
            }
            centroid_norms[c] = s;
        }

        let mut idx = self.index.write().unwrap();
        *idx = Some(IVFIndex {
            centroids,
            centroid_norms,
            cluster_data,
            cluster_norms,
            cluster_ids,
        });
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        {
            let idx = self.index.read().unwrap();
            if idx.is_none() {
                drop(idx);
                self.build_index();
            }
        }
        let idx_guard = self.index.read().unwrap();
        let idx = idx_guard.as_ref().unwrap();
        let top_k = top_k as usize;
        if top_k == 0 {
            return Vec::new();
        }

        let mut qnorm = 0.0f32;
        for &x in vector {
            qnorm += x * x;
        }

        let k = idx.cluster_ids.len();
        let mut cent_dists: Vec<(f32, u32)> = Vec::with_capacity(k);
        for c in 0..k {
            let cbase = c * DIM;
            let cv = &idx.centroids[cbase..cbase + DIM];
            let d = qnorm + idx.centroid_norms[c] - 2.0 * dot(vector, cv);
            cent_dists.push((d, c as u32));
        }
        let nprobe = NPROBE.min(k);
        cent_dists.select_nth_unstable_by(nprobe - 1, |a, b| {
            a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal)
        });

        let num_threads = 4;
        let probe: Vec<usize> = cent_dists[..nprobe]
            .iter()
            .map(|&(_, c)| c as usize)
            .collect();
        let chunk = (probe.len() + num_threads - 1) / num_threads;

        let mut query = [0.0f32; DIM];
        query.copy_from_slice(vector);

        let results: Vec<Vec<Cand>> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for t in 0..num_threads {
                let start = t * chunk;
                let end = ((t + 1) * chunk).min(probe.len());
                if start >= end {
                    continue;
                }
                let my: Vec<usize> = probe[start..end].to_vec();
                handles.push(s.spawn(move || {
                    let mut heap: Vec<Cand> = Vec::with_capacity(top_k + 1);
                    for &c in &my {
                        let cdata = &idx.cluster_data[c];
                        let cnorms = &idx.cluster_norms[c];
                        let cids = &idx.cluster_ids[c];
                        let m = cids.len();
                        for i in 0..m {
                            let base = i * DIM;
                            let v = &cdata[base..base + DIM];
                            let dt = dot(&query, v);
                            let d = qnorm + cnorms[i] - 2.0 * dt;
                            if heap.len() < top_k {
                                heap.push(Cand { dist: d, id: cids[i] });
                                if heap.len() == top_k {
                                    for j in (0..top_k / 2).rev() {
                                        sift_down(&mut heap, j);
                                    }
                                }
                            } else if d < heap[0].dist {
                                heap[0] = Cand { dist: d, id: cids[i] };
                                sift_down(&mut heap, 0);
                            }
                        }
                    }
                    heap
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut merged: Vec<Cand> = Vec::with_capacity(top_k);
        for r in results {
            for c in r {
                if merged.len() < top_k {
                    merged.push(c);
                    if merged.len() == top_k {
                        for j in (0..top_k / 2).rev() {
                            sift_down(&mut merged, j);
                        }
                    }
                } else if c.dist < merged[0].dist {
                    merged[0] = c;
                    sift_down(&mut merged, 0);
                }
            }
        }

        merged.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(Ordering::Equal));
        merged.truncate(top_k);
        merged
            .into_iter()
            .map(|c| SearchResult {
                id: c.id,
                distance: (c.dist.max(0.0) as f64).sqrt(),
            })
            .collect()
    }
}

fn assign_clusters(data: &[f32], n: usize, k: usize, centroids: &[f32], assignments: &mut [u32]) {
    let num_threads = 4;
    let chunk = (n + num_threads - 1) / num_threads;
    let base_ptr = assignments.as_mut_ptr() as usize;

    let cnorms: Vec<f32> = (0..k)
        .map(|c| {
            let cbase = c * DIM;
            let mut s = 0.0f32;
            for d in 0..DIM {
                s += centroids[cbase + d] * centroids[cbase + d];
            }
            s
        })
        .collect();
    let cnorms_ptr = cnorms.as_ptr() as usize;
    let centroids_ptr = centroids.as_ptr() as usize;
    let data_ptr = data.as_ptr() as usize;

    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..num_threads {
            let start = t * chunk;
            let end = ((t + 1) * chunk).min(n);
            if start >= end {
                continue;
            }
            let p = base_ptr + start * std::mem::size_of::<u32>();
            let len = end - start;
            handles.push(s.spawn(move || {
                let ptr = p as *mut u32;
                let cnp = cnorms_ptr as *const f32;
                let cp = centroids_ptr as *const f32;
                let dp = data_ptr as *const f32;
                for li in 0..len {
                    let i = start + li;
                    let base = i * DIM;
                    let v = unsafe { std::slice::from_raw_parts(dp.add(base), DIM) };
                    let mut vn = 0.0f32;
                    for &x in v {
                        vn += x * x;
                    }
                    let mut best_c = 0u32;
                    let mut best_d = f32::INFINITY;
                    for c in 0..k {
                        let cbase = c * DIM;
                        let cv = unsafe { std::slice::from_raw_parts(cp.add(cbase), DIM) };
                        let d = vn + unsafe { *cnp.add(c) } - 2.0 * dot(v, cv);
                        if d < best_d {
                            best_d = d;
                            best_c = c as u32;
                        }
                    }
                    unsafe {
                        *ptr.add(li) = best_c;
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
}

#[inline]
fn sift_down(heap: &mut [Cand], mut i: usize) {
    let n = heap.len();
    loop {
        let left = 2 * i + 1;
        let right = 2 * i + 2;
        let mut largest = i;
        if left < n && heap[left].dist > heap[largest].dist {
            largest = left;
        }
        if right < n && heap[right].dist > heap[largest].dist {
            largest = right;
        }
        if largest == i {
            break;
        }
        heap.swap(i, largest);
        i = largest;
    }
}
