use crate::api::*;
use crate::distance::dot_f32;
use std::sync::RwLock;
use std::thread;
use rayon::prelude::*;

const DIM: usize = 128;
const NLIST: usize = 1024;
const NPROBE: usize = 40;
const NUM_THREADS: usize = 4;

pub struct VectorDB {
    inner: RwLock<Inner>,
}

struct Inner {
    ids: Vec<u64>,
    vectors: Vec<f32>,
    norms: Vec<f32>,

    built: bool,
    centroids: Vec<f32>,
    centroid_norms: Vec<f32>,
    list_offsets: Vec<usize>,
    list_lengths: Vec<usize>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: RwLock::new(Inner {
                ids: Vec::new(),
                vectors: Vec::new(),
                norms: Vec::new(),
                built: false,
                centroids: Vec::new(),
                centroid_norms: Vec::new(),
                list_offsets: Vec::new(),
                list_lengths: Vec::new(),
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write().unwrap();
        let norm: f32 = vector.iter().map(|x| x * x).sum();
        inner.norms.push(norm);
        inner.ids.push(id);
        inner.vectors.extend_from_slice(&vector);
        inner.built = false;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut inner = self.inner.write().unwrap();
        inner.ids.reserve(count);
        inner.vectors.reserve(count * DIM);
        inner.norms.reserve(count);
        for (id, vec) in vectors {
            let norm: f32 = vec.iter().map(|x| x * x).sum();
            inner.norms.push(norm);
            inner.ids.push(id);
            inner.vectors.extend_from_slice(&vec);
        }
        inner.built = false;
        count
    }

    pub fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        {
            let mut inner = self.inner.write().unwrap();
            if !inner.built {
                build_index(&mut inner);
                inner.built = true;
            }
        }
        let inner = self.inner.read().unwrap();
        let n = inner.ids.len();
        let top_k = top_k as usize;
        if n == 0 {
            return Vec::new();
        }

        let qnorm: f32 = query.iter().map(|x| x * x).sum();
        let nlist = inner.list_offsets.len();
        let nprobe = NPROBE.min(nlist);

        // 1. Find nprobe closest centroids (single-threaded).
        let mut centroid_dists: Vec<(f32, usize)> = Vec::with_capacity(nlist);
        for c in 0..nlist {
            let cv = &inner.centroids[c*DIM..(c+1)*DIM];
            let dot = dot_f32(query, cv);
            centroid_dists.push((qnorm + inner.centroid_norms[c] - 2.0 * dot, c));
        }
        centroid_dists.select_nth_unstable_by(nprobe - 1, |a, b| a.0.partial_cmp(&b.0).unwrap());

        // Collect contiguous vector ranges for probed lists.
        let probe: Vec<(usize, usize)> = centroid_dists[..nprobe]
            .iter()
            .map(|&(_, c)| (inner.list_offsets[c], inner.list_lengths[c]))
            .collect();
        let total_vecs: usize = probe.iter().map(|&(_, l)| l).sum();

        // Partition work across threads.
        let mut thread_work: Vec<Vec<(usize, usize)>> = vec![Vec::new(); NUM_THREADS];
        let per = total_vecs.div_ceil(NUM_THREADS);
        let mut cur_thread = 0;
        let mut cur_remaining = per;
        for (off, len) in probe {
            let mut taken = 0usize;
            while taken < len {
                let give = cur_remaining.min(len - taken);
                thread_work[cur_thread].push((off + taken, give));
                taken += give;
                cur_remaining -= give;
                if cur_remaining == 0 {
                    cur_thread += 1;
                    cur_remaining = per;
                }
            }
        }

        // Capture pointers as plain addresses (usize) which are Send.
        let ids_addr = inner.ids.as_ptr() as usize;
        let vecs_addr = inner.vectors.as_ptr() as usize;
        let norms_addr = inner.norms.as_ptr() as usize;
        let qaddr = query.as_ptr() as usize;

        let partials: Vec<Vec<(f64, u64)>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(NUM_THREADS);
            for tid in 0..NUM_THREADS {
                let work = &thread_work[tid];
                handles.push(s.spawn(move || {
                    let ids = ids_addr as *const u64;
                    let vecs = vecs_addr as *const f32;
                    let norms = norms_addr as *const f32;
                    let qptr = qaddr as *const f32;
                    let q = unsafe { std::slice::from_raw_parts(qptr, DIM) };
                    let mut heap: Vec<(f64, u64)> = Vec::with_capacity(top_k + 1);
                    for &(base, count) in work {
                        for j in 0..count {
                            let i = base + j;
                            let v = unsafe { std::slice::from_raw_parts(vecs.add(i * DIM), DIM) };
                            let dot = dot_f32(q, v);
                            let d = (qnorm + unsafe { *norms.add(i) } - 2.0 * dot) as f64;
                            let d = d.max(0.0);
                            let id = unsafe { *ids.add(i) };
                            if heap.len() < top_k {
                                heap.push((d, id));
                                if heap.len() == top_k {
                                    heap.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                                }
                            } else if d < heap[0].0 {
                                heap[0] = (d, id);
                                sift_down_max(&mut heap);
                            }
                        }
                    }
                    heap
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut merged: Vec<(f64, u64)> = Vec::with_capacity(top_k * NUM_THREADS);
        for p in partials {
            merged.extend(p);
        }
        merged.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        merged.truncate(top_k);
        merged.into_iter().map(|(distance, id)| SearchResult { id, distance }).collect()
    }
}

fn build_index(inner: &mut Inner) {
    let n = inner.ids.len();
    if n == 0 { return; }
    let k = NLIST.min(n);
    let step = n / k;

    let mut centroids: Vec<f32> = Vec::with_capacity(k * DIM);
    for ci in 0..k {
        let idx = (ci * step).min(n - 1);
        centroids.extend_from_slice(&inner.vectors[idx*DIM..(idx+1)*DIM]);
    }

    let mut assign: Vec<u32> = vec![0u32; n];
    let max_iters = 8;

    for _iter in 0..max_iters {
        let c_norms: Vec<f32> = (0..k)
            .map(|c| centroids[c*DIM..(c+1)*DIM].iter().map(|x| x * x).sum::<f32>())
            .collect();
        assign.par_iter_mut().enumerate().for_each(|(i, a)| {
            let v = &inner.vectors[i*DIM..(i+1)*DIM];
            let vnorm = inner.norms[i];
            let mut best_c = 0u32;
            let mut best_d = f32::INFINITY;
            for c in 0..k {
                let cv = &centroids[c*DIM..(c+1)*DIM];
                let dot = dot_f32(v, cv);
                let d = vnorm + c_norms[c] - 2.0 * dot;
                if d < best_d { best_d = d; best_c = c as u32; }
            }
            *a = best_c;
        });

        let mut new_centroids = vec![0.0f32; k * DIM];
        let mut counts = vec![0u64; k];
        for i in 0..n {
            let c = assign[i] as usize;
            counts[c] += 1;
            for d in 0..DIM {
                new_centroids[c*DIM + d] += inner.vectors[i*DIM + d];
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                for d in 0..DIM {
                    new_centroids[c*DIM + d] *= inv;
                }
            } else {
                let idx = ((c * step) + 13) % n;
                new_centroids[c*DIM..(c+1)*DIM].copy_from_slice(&inner.vectors[idx*DIM..(idx+1)*DIM]);
            }
        }
        centroids = new_centroids;
    }

    let c_norms: Vec<f32> = (0..k)
        .map(|c| centroids[c*DIM..(c+1)*DIM].iter().map(|x| x * x).sum::<f32>())
        .collect();
    assign.par_iter_mut().enumerate().for_each(|(i, a)| {
        let v = &inner.vectors[i*DIM..(i+1)*DIM];
        let vnorm = inner.norms[i];
        let mut best_c = 0u32;
        let mut best_d = f32::INFINITY;
        for c in 0..k {
            let cv = &centroids[c*DIM..(c+1)*DIM];
            let dot = dot_f32(v, cv);
            let d = vnorm + c_norms[c] - 2.0 * dot;
            if d < best_d { best_d = d; best_c = c as u32; }
        }
        *a = best_c;
    });

    let mut lengths = vec![0usize; k];
    for &c in &assign { lengths[c as usize] += 1; }
    let mut offsets = vec![0usize; k];
    let mut acc = 0usize;
    for c in 0..k { offsets[c] = acc; acc += lengths[c]; }

    let mut new_vecs = vec![0.0f32; n * DIM];
    let mut new_ids = vec![0u64; n];
    let mut new_norms = vec![0.0f32; n];
    let mut cursor = offsets.clone();
    for i in 0..n {
        let c = assign[i] as usize;
        let pos = cursor[c];
        cursor[c] += 1;
        new_ids[pos] = inner.ids[i];
        new_norms[pos] = inner.norms[i];
        new_vecs[pos*DIM..(pos+1)*DIM].copy_from_slice(&inner.vectors[i*DIM..(i+1)*DIM]);
    }

    inner.vectors = new_vecs;
    inner.ids = new_ids;
    inner.norms = new_norms;
    inner.centroids = centroids;
    inner.centroid_norms = c_norms;
    inner.list_offsets = offsets;
    inner.list_lengths = lengths;
}

#[inline(always)]
fn sift_down_max(heap: &mut [(f64, u64)]) {
    let mut pos = 0;
    let len = heap.len();
    loop {
        let left = 2 * pos + 1;
        let right = 2 * pos + 2;
        let mut largest = pos;
        if left < len && heap[left].0 > heap[largest].0 { largest = left; }
        if right < len && heap[right].0 > heap[largest].0 { largest = right; }
        if largest == pos { break; }
        heap.swap(pos, largest);
        pos = largest;
    }
}
