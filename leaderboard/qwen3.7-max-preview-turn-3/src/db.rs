use crate::api::*;
use std::arch::x86_64::*;
use std::cmp::Ordering;
use std::sync::RwLock;

const DIM: usize = 128;

pub struct VectorDB {
    vectors: RwLock<Vec<f32>>,
    ids: RwLock<Vec<u64>>,
    index: RwLock<Option<Index>>,
}

struct Index {
    centroids: Vec<[f32; DIM]>,
    list_offsets: Vec<usize>,
    list_sizes: Vec<usize>,
    flat_ids: Vec<u64>,
    flat_vectors: Vec<f32>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            vectors: RwLock::new(Vec::new()),
            ids: RwLock::new(Vec::new()),
            index: RwLock::new(None),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        assert_eq!(vector.len(), DIM);
        self.vectors.write().unwrap().extend_from_slice(&vector);
        self.ids.write().unwrap().push(id);
        *self.index.write().unwrap() = None;
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut sv = self.vectors.write().unwrap();
        let mut si = self.ids.write().unwrap();
        sv.reserve(count * DIM);
        si.reserve(count);
        for (id, vec) in vectors {
            assert_eq!(vec.len(), DIM);
            sv.extend_from_slice(&vec);
            si.push(id);
        }
        *self.index.write().unwrap() = None;
        count
    }

    fn ensure_index(&self) {
        if self.index.read().unwrap().is_some() { return; }
        let vectors = self.vectors.read().unwrap();
        let ids = self.ids.read().unwrap();
        if ids.is_empty() { return; }
        *self.index.write().unwrap() = Some(build_index(&ids, &vectors));
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        assert_eq!(vector.len(), DIM);
        self.ensure_index();
        let index = self.index.read().unwrap();
        match *index {
            Some(ref idx) => search_index(idx, vector, top_k as usize),
            None => Vec::new(),
        }
    }
}

const NLIST: usize = 4096;
const NPROBE: usize = 56;
const KMEANS_ITERS: usize = 10;

use rayon::prelude::*;

fn build_index(ids: &[u64], vectors: &[f32]) -> Index {
    let n = ids.len();

    let mut centroids: Vec<[f32; DIM]> = Vec::with_capacity(NLIST);
    let mut min_dists = vec![f32::MAX; n];
    let mut first = [0.0f32; DIM];
    first.copy_from_slice(&vectors[0..DIM]);
    centroids.push(first);

    for _ in 1..NLIST {
        let last = centroids.last().unwrap();
        min_dists.par_iter_mut().enumerate().for_each(|(j, md)| {
            let d = l2_sq_arr(last, &vectors[j * DIM..(j + 1) * DIM]);
            if d < *md { *md = d; }
        });
        let step = (n / 4000).max(1);
        let (bi, _) = (0..n).step_by(step)
            .map(|j| (j, min_dists[j]))
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap()).unwrap();
        let mut c = [0.0f32; DIM];
        c.copy_from_slice(&vectors[bi * DIM..(bi + 1) * DIM]);
        centroids.push(c);
    }

    let mut asgn = vec![0usize; n];
    for _ in 0..KMEANS_ITERS {
        asgn.par_iter_mut().enumerate().for_each(|(i, a)| {
            let v = &vectors[i * DIM..(i + 1) * DIM];
            let (bc, _) = centroids.iter().enumerate()
                .map(|(c, ce)| (c, l2_sq_arr(ce, v)))
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap()).unwrap();
            *a = bc;
        });
        let mut nc = vec![[0.0f32; DIM]; NLIST];
        let mut cnt = vec![0u32; NLIST];
        for i in 0..n {
            let c = asgn[i]; cnt[c] += 1;
            let v = &vectors[i*DIM..(i+1)*DIM];
            for d in 0..DIM { nc[c][d] += v[d]; }
        }
        for c in 0..NLIST {
            if cnt[c] > 0 {
                let inv = 1.0 / cnt[c] as f32;
                for d in 0..DIM { nc[c][d] *= inv; }
                centroids[c] = nc[c];
            }
        }
    }

    asgn.par_iter_mut().enumerate().for_each(|(i, a)| {
        let v = &vectors[i*DIM..(i+1)*DIM];
        let (bc, _) = centroids.iter().enumerate()
            .map(|(c, ce)| (c, l2_sq_arr(ce, v)))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap()).unwrap();
        *a = bc;
    });

    let mut ls = vec![0usize; NLIST];
    for &c in &asgn { ls[c] += 1; }
    let mut lo = vec![0usize; NLIST];
    let mut o = 0;
    for c in 0..NLIST { lo[c] = o; o += ls[c]; }

    let mut flat_ids = vec![0u64; n];
    let mut flat_vectors = vec![0.0f32; n * DIM];
    let mut wp = lo.clone();
    for i in 0..n {
        let c = asgn[i]; let p = wp[c]; wp[c] += 1;
        flat_ids[p] = ids[i];
        flat_vectors[p*DIM..(p+1)*DIM].copy_from_slice(&vectors[i*DIM..(i+1)*DIM]);
    }

    Index { centroids, list_offsets: lo, list_sizes: ls, flat_ids, flat_vectors }
}

#[inline]
fn l2_sq_arr(a: &[f32; DIM], b: &[f32]) -> f32 {
    unsafe { l2_sq_avx512(a.as_ptr(), b.as_ptr()) }
}

#[target_feature(enable = "avx512f")]
unsafe fn l2_sq_avx512(a: *const f32, b: *const f32) -> f32 {
    let mut s0 = _mm512_setzero_ps();
    let mut s1 = _mm512_setzero_ps();
    let mut s2 = _mm512_setzero_ps();
    let mut s3 = _mm512_setzero_ps();
    macro_rules! step { ($s:ident, $o:expr) => {
        let va = _mm512_loadu_ps(a.add($o)); let vb = _mm512_loadu_ps(b.add($o));
        let diff = _mm512_sub_ps(va, vb); $s = _mm512_fmadd_ps(diff, diff, $s);
    }}
    step!(s0, 0); step!(s1, 16); step!(s2, 32); step!(s3, 48);
    step!(s0, 64); step!(s1, 80); step!(s2, 96); step!(s3, 112);
    _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)))
}

#[derive(Clone, Copy)]
struct Entry { dist_sq: f32, idx: usize }
impl PartialEq for Entry { fn eq(&self, o: &Self) -> bool { self.dist_sq == o.dist_sq } }
impl Eq for Entry {}
impl PartialOrd for Entry { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) } }
impl Ord for Entry { fn cmp(&self, o: &Self) -> Ordering { self.dist_sq.partial_cmp(&o.dist_sq).unwrap_or(Ordering::Equal) } }

struct TopK { data: Vec<Entry>, k: usize, threshold: f32 }
impl TopK {
    fn new(k: usize) -> Self { Self { data: Vec::with_capacity(k + 1), k, threshold: f32::MAX } }
    #[inline(always)]
    fn consider(&mut self, dist_sq: f32, idx: usize) {
        if dist_sq >= self.threshold { return; }
        if self.data.len() < self.k {
            self.data.push(Entry { dist_sq, idx });
            if self.data.len() == self.k {
                let n = self.data.len();
                for i in (0..n/2).rev() { sift_down(&mut self.data, i); }
                self.threshold = self.data[0].dist_sq;
            }
        } else {
            self.data[0] = Entry { dist_sq, idx };
            sift_down(&mut self.data, 0);
            self.threshold = self.data[0].dist_sq;
        }
    }
}

#[inline(always)]
fn sift_down(data: &mut [Entry], mut i: usize) {
    let n = data.len();
    loop {
        let l = 2*i+1; if l >= n { break; }
        let r = l+1;
        let mut big = i;
        if data[l].dist_sq > data[big].dist_sq { big = l; }
        if r < n && data[r].dist_sq > data[big].dist_sq { big = r; }
        if big == i { break; }
        data.swap(i, big); i = big;
    }
}

fn search_index(index: &Index, query: &[f32], top_k: usize) -> Vec<SearchResult> {
    let mut cd: Vec<(f32, usize)> = index.centroids.iter().enumerate()
        .map(|(i, c)| (l2_sq_arr(c, query), i)).collect();
    cd.select_nth_unstable_by(NPROBE - 1, |a, b| a.0.partial_cmp(&b.0).unwrap());

    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(NPROBE);
    for i in 0..NPROBE {
        let c = cd[i].1;
        let s = index.list_offsets[c];
        let e = s + index.list_sizes[c];
        if s < e { ranges.push((s, e)); }
    }
    ranges.sort_by_key(|&(s, _)| s);
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (s, e) in ranges {
        if let Some(last) = merged.last_mut() { if last.1 >= s { last.1 = last.1.max(e); continue; } }
        merged.push((s, e));
    }

    let total: usize = merged.iter().map(|(s, e)| e - s).sum();
    let ct = (total + 3) / 4;
    let mut chunks: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 4];
    let mut ci = 0; let mut csz = 0usize;
    for (s, e) in merged {
        let sz = e - s;
        if csz > 0 && csz + sz > ct && ci < 3 { ci += 1; csz = 0; }
        chunks[ci].push((s, e));
        csz += sz;
    }

    let fv: &[f32] = &index.flat_vectors;
    let fi: &[u64] = &index.flat_ids;

    let results: Vec<TopK> = chunks.par_iter().map(|chunk| {
        let mut topk = TopK::new(top_k);
        for &(start, end) in chunk {
            for i in start..end {
                let dist_sq = unsafe { l2_sq_avx512(query.as_ptr(), fv.as_ptr().add(i * DIM)) };
                topk.consider(dist_sq, i);
            }
        }
        topk
    }).collect();

    let mut final_topk = TopK::new(top_k);
    for r in results { for e in r.data { final_topk.consider(e.dist_sq, e.idx); } }

    final_topk.data.sort_by(|a, b| a.dist_sq.partial_cmp(&b.dist_sq).unwrap());
    final_topk.data.into_iter().map(|e| SearchResult {
        id: fi[e.idx],
        distance: (e.dist_sq as f64).sqrt(),
    }).collect()
}
