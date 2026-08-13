use crate::api::*;
use crate::distance::l2_distance;
use rayon::prelude::*;
use std::arch::x86_64::*;
use std::cmp::Ordering;
use std::sync::RwLock;

const DIM: usize = 128;
const IVF_NLIST: usize = 1024;
const IVF_NPROBE: usize = 32;
const IVF_THRESHOLD: usize = 100_000;

pub struct VectorDB {
    inner: RwLock<Inner>,
}

struct Inner {
    ids: Vec<u64>,
    vectors: Vec<f32>,
    index: Option<IvfIndex>,
    dirty: bool,
}

struct IvfIndex {
    nlist: usize,
    nprobe: usize,
    centroids: Vec<f32>,
    ids: Vec<Vec<u64>>,
    vectors: Vec<Vec<f32>>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: RwLock::new(Inner {
                ids: Vec::new(),
                vectors: Vec::new(),
                index: None,
                dirty: false,
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut inner = self.inner.write().unwrap();
        inner.ids.push(id);
        inner.vectors.extend_from_slice(&vector);
        inner.dirty = true;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut inner = self.inner.write().unwrap();
        let count = vectors.len();
        inner.ids.reserve(count);
        inner.vectors.reserve(count * DIM);
        for (id, vec) in vectors {
            inner.ids.push(id);
            inner.vectors.extend_from_slice(&vec);
        }
        inner.dirty = true;
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let k = top_k as usize;
        if k == 0 {
            return Vec::new();
        }

        // Fast path: try read lock
        {
            let inner = self.inner.read().unwrap();
            if let Some(index) = &inner.index {
                return search_with_index(index, vector, k);
            }
            if inner.ids.len() < IVF_THRESHOLD {
                return search_flat(&inner, vector, k);
            }
        }

        // Need to build index: take write lock
        let mut inner = self.inner.write().unwrap();
        if inner.index.is_none() {
            let index = build_ivf_index(&inner);
            inner.index = Some(index);
            inner.dirty = false;
        }
        search_with_index(inner.index.as_ref().unwrap(), vector, k)
    }
}

fn search_with_index(index: &IvfIndex, query: &[f32], k: usize) -> Vec<SearchResult> {
    if std::is_x86_feature_detected!("avx512f") {
        unsafe { search_ivf_avx512(index, query, k) }
    } else if std::is_x86_feature_detected!("avx2") {
        unsafe { search_ivf_avx2(index, query, k) }
    } else {
        search_ivf_scalar(index, query, k)
    }
}

fn build_ivf_index(inner: &Inner) -> IvfIndex {
    let n = inner.ids.len();
    let nlist = IVF_NLIST.min(n / 2).max(1);
    let nprobe = IVF_NPROBE.min(nlist);

    // Select centroids evenly spaced from the dataset
    let mut centroids = vec![0.0f32; nlist * DIM];
    let step = n / nlist;
    for c in 0..nlist {
        let src = c * step;
        let c_start = c * DIM;
        let v_start = src * DIM;
        centroids[c_start..c_start + DIM]
            .copy_from_slice(&inner.vectors[v_start..v_start + DIM]);
    }

    // Assign each vector to nearest centroid
    let assignments: Vec<usize> = (0..n)
        .into_par_iter()
        .map(|i| {
            let vptr = unsafe { inner.vectors.as_ptr().add(i * DIM) };
            let cptr = centroids.as_ptr();
            let mut best = f32::INFINITY;
            let mut best_idx = 0usize;
            for c in 0..nlist {
                let d = unsafe { vector_distance_avx512(vptr, cptr.add(c * DIM)) };
                if d < best {
                    best = d;
                    best_idx = c;
                }
            }
            best_idx
        })
        .collect();

    // Build inverted lists
    let mut ids: Vec<Vec<u64>> = vec![Vec::new(); nlist];
    let mut vectors: Vec<Vec<f32>> = vec![Vec::new(); nlist];
    for i in 0..n {
        let c = assignments[i];
        ids[c].push(inner.ids[i]);
        vectors[c].extend_from_slice(&inner.vectors[i * DIM..(i + 1) * DIM]);
    }

    IvfIndex {
        nlist,
        nprobe,
        centroids,
        ids,
        vectors,
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn search_ivf_avx512(index: &IvfIndex, query: &[f32], k: usize) -> Vec<SearchResult> {
    let nlist = index.nlist;
    let nprobe = index.nprobe;
    let qptr = query.as_ptr();
    let cptr = index.centroids.as_ptr();

    let mut centroid_dists: [(f32, usize); 1024] = [(0.0, 0); 1024];
    for c in 0..nlist {
        let mut sum = _mm512_setzero_ps();
        for j in (0..DIM).step_by(16) {
            let va = _mm512_loadu_ps(cptr.add(c * DIM + j));
            let vb = _mm512_loadu_ps(qptr.add(j));
            let diff = _mm512_sub_ps(va, vb);
            sum = _mm512_fmadd_ps(diff, diff, sum);
        }
        centroid_dists[c] = (_mm512_reduce_add_ps(sum), c);
    }
    centroid_dists[0..nlist].sort_unstable_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });

    let mut top: Vec<(f64, u64)> = Vec::with_capacity(k);

    for ci in 0..nprobe {
        let c = centroid_dists[ci].1;
        let ids = &index.ids[c];
        let vectors = &index.vectors[c];
        let m = ids.len();
        let vptr = vectors.as_ptr();
        for i in 0..m {
            let viptr = vptr.add(i * DIM);
            let mut sum = _mm512_setzero_ps();
            for j in (0..DIM).step_by(16) {
                let va = _mm512_loadu_ps(viptr.add(j));
                let vb = _mm512_loadu_ps(qptr.add(j));
                let diff = _mm512_sub_ps(va, vb);
                sum = _mm512_fmadd_ps(diff, diff, sum);
            }
            let d = _mm512_reduce_add_ps(sum) as f64;
            let id = ids[i];

            if top.len() < k {
                top.push((d, id));
                if top.len() == k {
                    top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
                }
            } else if d < top[0].0 {
                top[0] = (d, id);
                let mut j = 0;
                while j + 1 < k && top[j].0 < top[j + 1].0 {
                    top.swap(j, j + 1);
                    j += 1;
                }
            }
        }
    }

    top.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    top.into_iter()
        .map(|(d, id)| SearchResult { id, distance: d })
        .collect()
}

#[target_feature(enable = "avx2")]
unsafe fn search_ivf_avx2(index: &IvfIndex, query: &[f32], k: usize) -> Vec<SearchResult> {
    let nlist = index.nlist;
    let nprobe = index.nprobe;
    let qptr = query.as_ptr();
    let cptr = index.centroids.as_ptr();

    let mut centroid_dists: Vec<(f32, usize)> = Vec::with_capacity(nlist);
    for c in 0..nlist {
        let mut sum = _mm256_setzero_ps();
        for j in (0..DIM).step_by(8) {
            let va = _mm256_loadu_ps(cptr.add(c * DIM + j));
            let vb = _mm256_loadu_ps(qptr.add(j));
            let diff = _mm256_sub_ps(va, vb);
            sum = _mm256_fmadd_ps(diff, diff, sum);
        }
        let mut arr: [f32; 8] = [0.0; 8];
        _mm256_storeu_ps(arr.as_mut_ptr(), sum);
        let d = arr.iter().sum::<f32>();
        centroid_dists.push((d, c));
    }
    centroid_dists.sort_unstable_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });

    let mut top: Vec<(f64, u64)> = Vec::with_capacity(k);

    for ci in 0..nprobe {
        let c = centroid_dists[ci].1;
        let ids = &index.ids[c];
        let vectors = &index.vectors[c];
        let m = ids.len();
        let vptr = vectors.as_ptr();
        for i in 0..m {
            let viptr = vptr.add(i * DIM);
            let mut sum = _mm256_setzero_ps();
            for j in (0..DIM).step_by(8) {
                let va = _mm256_loadu_ps(viptr.add(j));
                let vb = _mm256_loadu_ps(qptr.add(j));
                let diff = _mm256_sub_ps(va, vb);
                sum = _mm256_fmadd_ps(diff, diff, sum);
            }
            let mut arr: [f32; 8] = [0.0; 8];
            _mm256_storeu_ps(arr.as_mut_ptr(), sum);
            let d = arr.iter().sum::<f32>() as f64;
            let id = ids[i];

            if top.len() < k {
                top.push((d, id));
                if top.len() == k {
                    top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
                }
            } else if d < top[0].0 {
                top[0] = (d, id);
                let mut j = 0;
                while j + 1 < k && top[j].0 < top[j + 1].0 {
                    top.swap(j, j + 1);
                    j += 1;
                }
            }
        }
    }

    top.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    top.into_iter()
        .map(|(d, id)| SearchResult { id, distance: d })
        .collect()
}

fn search_ivf_scalar(index: &IvfIndex, query: &[f32], k: usize) -> Vec<SearchResult> {
    let nlist = index.nlist;
    let nprobe = index.nprobe;

    let mut centroid_dists: Vec<(f64, usize)> = Vec::with_capacity(nlist);
    for c in 0..nlist {
        let d = l2_distance(&index.centroids[c * DIM..(c + 1) * DIM], query);
        centroid_dists.push((d, c));
    }
    centroid_dists.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });

    let mut top: Vec<(f64, u64)> = Vec::with_capacity(k);

    for ci in 0..nprobe {
        let c = centroid_dists[ci].1;
        let ids = &index.ids[c];
        let vectors = &index.vectors[c];
        let m = ids.len();
        for i in 0..m {
            let d = l2_distance(&vectors[i * DIM..(i + 1) * DIM], query);
            let id = ids[i];

            if top.len() < k {
                top.push((d, id));
                if top.len() == k {
                    top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
                }
            } else if d < top[0].0 {
                top[0] = (d, id);
                let mut j = 0;
                while j + 1 < k && top[j].0 < top[j + 1].0 {
                    top.swap(j, j + 1);
                    j += 1;
                }
            }
        }
    }

    top.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    top.into_iter()
        .map(|(d, id)| SearchResult { id, distance: d })
        .collect()
}

#[target_feature(enable = "avx512f")]
unsafe fn vector_distance_avx512(a: *const f32, b: *const f32) -> f32 {
    let mut sum = _mm512_setzero_ps();
    for j in (0..DIM).step_by(16) {
        let va = _mm512_loadu_ps(a.add(j));
        let vb = _mm512_loadu_ps(b.add(j));
        let diff = _mm512_sub_ps(va, vb);
        sum = _mm512_fmadd_ps(diff, diff, sum);
    }
    _mm512_reduce_add_ps(sum)
}

fn search_flat(inner: &Inner, query: &[f32], k: usize) -> Vec<SearchResult> {
    let n = inner.ids.len();
    if n == 0 {
        return Vec::new();
    }

    if std::is_x86_feature_detected!("avx512f") {
        unsafe { search_flat_avx512(inner, query, k) }
    } else if std::is_x86_feature_detected!("avx2") {
        unsafe { search_flat_avx2(inner, query, k) }
    } else {
        search_flat_scalar(inner, query, k)
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn search_flat_avx512(inner: &Inner, query: &[f32], k: usize) -> Vec<SearchResult> {
    let n = inner.ids.len();
    let vectors = inner.vectors.as_ptr();
    let ids = inner.ids.as_ptr();
    let qptr = query.as_ptr();

    let mut top: Vec<(f64, u64)> = Vec::with_capacity(k);

    for i in 0..n {
        let vptr = vectors.add(i * DIM);
        let mut sum = _mm512_setzero_ps();
        for j in (0..DIM).step_by(16) {
            let va = _mm512_loadu_ps(vptr.add(j));
            let vb = _mm512_loadu_ps(qptr.add(j));
            let diff = _mm512_sub_ps(va, vb);
            sum = _mm512_fmadd_ps(diff, diff, sum);
        }
        let d = _mm512_reduce_add_ps(sum) as f64;
        let id = *ids.add(i);

        if top.len() < k {
            top.push((d, id));
            if top.len() == k {
                top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
            }
        } else if d < top[0].0 {
            top[0] = (d, id);
            let mut j = 0;
            while j + 1 < k && top[j].0 < top[j + 1].0 {
                top.swap(j, j + 1);
                j += 1;
            }
        }
    }

    top.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    top.into_iter()
        .map(|(d, id)| SearchResult { id, distance: d })
        .collect()
}

#[target_feature(enable = "avx2")]
unsafe fn search_flat_avx2(inner: &Inner, query: &[f32], k: usize) -> Vec<SearchResult> {
    let n = inner.ids.len();
    let vectors = inner.vectors.as_ptr();
    let ids = inner.ids.as_ptr();
    let qptr = query.as_ptr();

    let mut top: Vec<(f64, u64)> = Vec::with_capacity(k);

    for i in 0..n {
        let vptr = vectors.add(i * DIM);
        let mut sum = _mm256_setzero_ps();
        for j in (0..DIM).step_by(8) {
            let va = _mm256_loadu_ps(vptr.add(j));
            let vb = _mm256_loadu_ps(qptr.add(j));
            let diff = _mm256_sub_ps(va, vb);
            sum = _mm256_fmadd_ps(diff, diff, sum);
        }
        let mut arr: [f32; 8] = [0.0; 8];
        _mm256_storeu_ps(arr.as_mut_ptr(), sum);
        let d = arr.iter().sum::<f32>() as f64;
        let id = *ids.add(i);

        if top.len() < k {
            top.push((d, id));
            if top.len() == k {
                top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
            }
        } else if d < top[0].0 {
            top[0] = (d, id);
            let mut j = 0;
            while j + 1 < k && top[j].0 < top[j + 1].0 {
                top.swap(j, j + 1);
                j += 1;
            }
        }
    }

    top.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    top.into_iter()
        .map(|(d, id)| SearchResult { id, distance: d })
        .collect()
}

fn search_flat_scalar(inner: &Inner, query: &[f32], k: usize) -> Vec<SearchResult> {
    let n = inner.ids.len();
    let vectors = inner.vectors.as_ptr();
    let ids = inner.ids.as_ptr();
    let qptr = query.as_ptr();

    let mut top: Vec<(f64, u64)> = Vec::with_capacity(k);

    for i in 0..n {
        let vptr = unsafe { vectors.add(i * DIM) };
        let d = l2_distance(
            unsafe { std::slice::from_raw_parts(vptr, DIM) },
            unsafe { std::slice::from_raw_parts(qptr, DIM) },
        );
        let id = unsafe { *ids.add(i) };

        if top.len() < k {
            top.push((d, id));
            if top.len() == k {
                top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
            }
        } else if d < top[0].0 {
            top[0] = (d, id);
            let mut j = 0;
            while j + 1 < k && top[j].0 < top[j + 1].0 {
                top.swap(j, j + 1);
                j += 1;
            }
        }
    }

    top.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    top.into_iter()
        .map(|(d, id)| SearchResult { id, distance: d })
        .collect()
}
