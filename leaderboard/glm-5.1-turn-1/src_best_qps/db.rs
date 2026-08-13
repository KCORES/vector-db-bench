use crate::api::*;
use std::collections::BinaryHeap;
use std::sync::{OnceLock, RwLock};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

const DIM: usize = 128;
const N_CLUSTERS: usize = 256;
const NPROBE: usize = 64;
const M_PQ: usize = 8;
const KSUB: usize = 256;
const SUB_DIM: usize = DIM / M_PQ; // 16
const KMEANS_ITERS: usize = 8;
const PQ_KMEANS_ITERS: usize = 8;
const TRAIN_SAMPLE: usize = 50_000;
const RERANK_K: usize = 600;

// ---------------------------------------------------------------------------
struct Data { vectors: Vec<f32>, ids: Vec<u64> }

// ---------------------------------------------------------------------------
struct IVFPQIndex {
    centroids: Vec<f32>,
    cluster_offsets: Vec<usize>,
    codebooks: Vec<f32>,
    cluster_codes: Vec<u8>,
    cluster_ids: Vec<u64>,
    cluster_data: Vec<f32>,
}

impl IVFPQIndex {
    fn empty() -> Self {
        IVFPQIndex {
            centroids: Vec::new(), cluster_offsets: vec![0],
            codebooks: Vec::new(), cluster_codes: Vec::new(),
            cluster_ids: Vec::new(), cluster_data: Vec::new(),
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn build(data: &Data) -> Self { unsafe { Self::build_avx512(data) } }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn build_avx512(data: &Data) -> Self {
        let n = data.ids.len();
        if n == 0 { return Self::empty(); }
        let nc = N_CLUSTERS.min(n);
        let centroids = Self::train_ivf(data, nc);
        let asgn = Self::assign(data, &centroids, nc);
        let codebooks = Self::train_pq(data);
        let codes = Self::encode(data, &codebooks);
        let (offs, cc, ci, cd) = Self::reorder(data, &asgn, &codes, nc);
        IVFPQIndex { centroids, cluster_offsets: offs, codebooks, cluster_codes: cc, cluster_ids: ci, cluster_data: cd }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn train_ivf(data: &Data, nc: usize) -> Vec<f32> {
        let n = data.ids.len();
        let mut cen = vec![0.0f32; nc * DIM];
        for c in 0..nc {
            let i = c * n / nc;
            cen[c*DIM..(c+1)*DIM].copy_from_slice(&data.vectors[i*DIM..(i+1)*DIM]);
        }
        let sn = TRAIN_SAMPLE.min(n);
        let step = n as f64 / sn as f64;
        for _ in 0..KMEANS_ITERS {
            let mut sums = vec![0.0f64; nc * DIM];
            let mut cnt = vec![0usize; nc];
            for s in 0..sn {
                let i = (s as f64 * step) as usize;
                let vp = data.vectors.as_ptr().add(i * DIM);
                let (bc, _) = nearest_c(vp, &cen, nc);
                cnt[bc] += 1;
                for d in 0..DIM { sums[bc*DIM+d] += *vp.add(d) as f64; }
            }
            for c in 0..nc {
                if cnt[c] > 0 {
                    let inv = 1.0 / cnt[c] as f64;
                    for d in 0..DIM { cen[c*DIM+d] = (sums[c*DIM+d] * inv) as f32; }
                }
            }
        }
        cen
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn assign(data: &Data, cen: &[f32], nc: usize) -> Vec<usize> {
        let n = data.ids.len();
        let mut a = vec![0usize; n];
        for i in 0..n { a[i] = nearest_c(data.vectors.as_ptr().add(i*DIM), cen, nc).0; }
        a
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn train_pq(data: &Data) -> Vec<f32> {
        let n = data.ids.len();
        let sn = TRAIN_SAMPLE.min(n);
        let step = n as f64 / sn as f64;
        let mut cb = vec![0.0f32; M_PQ * KSUB * SUB_DIM];
        for m in 0..M_PQ {
            let base = m * KSUB * SUB_DIM;
            for c in 0..KSUB {
                let si = c * sn / KSUB;
                let vi = (si as f64 * step) as usize;
                let src = vi * DIM + m * SUB_DIM;
                for d in 0..SUB_DIM { cb[base+c*SUB_DIM+d] = data.vectors[src+d]; }
            }
            for _ in 0..PQ_KMEANS_ITERS {
                let mut sums = vec![0.0f64; KSUB * SUB_DIM];
                let mut cnt = vec![0usize; KSUB];
                for s in 0..sn {
                    let vi = (s as f64 * step) as usize;
                    let sp = data.vectors.as_ptr().add(vi*DIM+m*SUB_DIM);
                    let bc = nearest_sub(sp, &cb[base..], KSUB);
                    cnt[bc] += 1;
                    for d in 0..SUB_DIM { sums[bc*SUB_DIM+d] += *sp.add(d) as f64; }
                }
                for c in 0..KSUB {
                    if cnt[c] > 0 {
                        let inv = 1.0 / cnt[c] as f64;
                        for d in 0..SUB_DIM { cb[base+c*SUB_DIM+d] = (sums[c*SUB_DIM+d]*inv) as f32; }
                    }
                }
            }
        }
        cb
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn encode(data: &Data, cb: &[f32]) -> Vec<u8> {
        let n = data.ids.len();
        let mut codes = vec![0u8; n * M_PQ];
        for i in 0..n {
            for m in 0..M_PQ {
                let sp = data.vectors.as_ptr().add(i*DIM+m*SUB_DIM);
                let base = m * KSUB * SUB_DIM;
                codes[i*M_PQ+m] = nearest_sub(sp, &cb[base..], KSUB) as u8;
            }
        }
        codes
    }

    fn reorder(data: &Data, asgn: &[usize], codes: &[u8], nc: usize)
        -> (Vec<usize>, Vec<u8>, Vec<u64>, Vec<f32>)
    {
        let n = data.ids.len();
        let mut offs = vec![0usize; nc+1];
        for &c in asgn { offs[c+1] += 1; }
        for c in 0..nc { offs[c+1] += offs[c]; }
        let mut cc = vec![0u8; n*M_PQ];
        let mut ci = vec![0u64; n];
        let mut cd = vec![0.0f32; n*DIM];
        let mut wp = offs.clone();
        for i in 0..n {
            let c = asgn[i]; let p = wp[c];
            cd[p*DIM..(p+1)*DIM].copy_from_slice(&data.vectors[i*DIM..(i+1)*DIM]);
            ci[p] = data.ids[i];
            cc[p*M_PQ..(p+1)*M_PQ].copy_from_slice(&codes[i*M_PQ..(i+1)*M_PQ]);
            wp[c] += 1;
        }
        (offs, cc, ci, cd)
    }

    // ------------------------------------------------------------------
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let total = self.cluster_ids.len();
        if total == 0 { return Vec::new(); }
        let k = (top_k as usize).min(total);
        let nc = self.cluster_offsets.len() - 1;
        let qp = query.as_ptr();

        // 1) Nearest centroids
        let mut cdists: Vec<(f32, usize)> = (0..nc)
            .map(|c| (dist_sq_128(qp, self.centroids.as_ptr().add(c*DIM)), c))
            .collect();
        cdists.sort_by(|a,b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let probe = NPROBE.min(nc);

        // 2) PQ distance table
        let mut tbl = [[0.0f32; KSUB]; M_PQ];
        for m in 0..M_PQ {
            let qs = qp.add(m * SUB_DIM);
            let cb = self.codebooks.as_ptr().add(m * KSUB * SUB_DIM);
            for c in 0..KSUB { tbl[m][c] = dist_sq_16(qs, cb.add(c*SUB_DIM)); }
        }

        // 3) PQ scan with max-heap
        let rk = RERANK_K;
        let mut heap: BinaryHeap<(u32, usize)> = BinaryHeap::with_capacity(rk);
        let mut hmax: u32 = 0;
        let codes = &self.cluster_codes;

        for &(_, cl) in &cdists[..probe] {
            let s = self.cluster_offsets[cl];
            let e = self.cluster_offsets[cl + 1];
            for j in s..e {
                let base = j * M_PQ;
                let c0 = *codes.get_unchecked(base) as usize;
                let c1 = *codes.get_unchecked(base+1) as usize;
                let c2 = *codes.get_unchecked(base+2) as usize;
                let c3 = *codes.get_unchecked(base+3) as usize;
                let c4 = *codes.get_unchecked(base+4) as usize;
                let c5 = *codes.get_unchecked(base+5) as usize;
                let c6 = *codes.get_unchecked(base+6) as usize;
                let c7 = *codes.get_unchecked(base+7) as usize;
                let ad = tbl[0][c0] + tbl[1][c1] + tbl[2][c2] + tbl[3][c3]
                       + tbl[4][c4] + tbl[5][c5] + tbl[6][c6] + tbl[7][c7];
                let bits = ad.to_bits();
                if heap.len() < rk {
                    heap.push((bits, j));
                    if bits > hmax { hmax = bits; }
                } else if bits < hmax {
                    heap.pop();
                    heap.push((bits, j));
                    hmax = heap.peek().unwrap().0;
                }
            }
        }

        // 4) Re-rank
        let mut best: Vec<(f32, u64)> = Vec::with_capacity(k);
        let mut mx = f32::MAX;
        for (_, j) in heap {
            let dsq = dist_sq_128(qp, self.cluster_data.as_ptr().add(j*DIM));
            if best.len() < k {
                let p = best.partition_point(|&(d,_)| d < dsq);
                best.insert(p, (dsq, *self.cluster_ids.get_unchecked(j)));
                mx = best.last().map_or(f32::MAX, |(d,_)| *d);
            } else if dsq < mx {
                best.pop();
                let p = best.partition_point(|&(d,_)| d < dsq);
                best.insert(p, (dsq, *self.cluster_ids.get_unchecked(j)));
                mx = best.last().map_or(f32::MAX, |(d,_)| *d);
            }
        }

        best.into_iter()
            .map(|(dsq, id)| SearchResult { id, distance: (dsq as f64).sqrt() })
            .collect()
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn search(&self, query: &[f32], top_k: u32) -> Vec<SearchResult> {
        let k = (top_k as usize).min(self.cluster_ids.len());
        if k == 0 { return Vec::new(); }
        let mut r: Vec<SearchResult> = self.cluster_ids.iter()
            .zip(self.cluster_data.chunks_exact(DIM))
            .map(|(id, v)| SearchResult { id: *id, distance: crate::distance::l2_distance(query, v) })
            .collect();
        r.select_nth_unstable_by(k-1, |a,b| a.distance.partial_cmp(&b.distance).unwrap());
        r.truncate(k);
        r.sort_by(|a,b| a.distance.partial_cmp(&b.distance).unwrap());
        r
    }
}

// ---------------------------------------------------------------------------
// AVX-512 helpers
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn dist_sq_128(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let mut s0 = _mm512_setzero_ps();
    let mut s1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i < 128 {
        let va = _mm512_loadu_ps(a.add(i));
        let vb = _mm512_loadu_ps(b.add(i));
        let d = _mm512_sub_ps(va, vb);
        s0 = _mm512_fmadd_ps(d, d, s0);
        let va2 = _mm512_loadu_ps(a.add(i+16));
        let vb2 = _mm512_loadu_ps(b.add(i+16));
        let d2 = _mm512_sub_ps(va2, vb2);
        s1 = _mm512_fmadd_ps(d2, d2, s1);
        i += 32;
    }
    _mm512_reduce_add_ps(_mm512_add_ps(s0, s1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn dist_sq_16(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let d = _mm512_sub_ps(_mm512_loadu_ps(a), _mm512_loadu_ps(b));
    _mm512_reduce_add_ps(_mm512_mul_ps(d, d))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn nearest_c(v: *const f32, cen: &[f32], nc: usize) -> (usize, f32) {
    let mut bc = 0; let mut bd = f32::MAX;
    for c in 0..nc { let d = dist_sq_128(v, cen.as_ptr().add(c*DIM)); if d < bd { bd=d; bc=c; } }
    (bc, bd)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn nearest_sub(s: *const f32, cb: &[f32], ks: usize) -> usize {
    let mut bc = 0; let mut bd = f32::MAX;
    for c in 0..ks { let d = dist_sq_16(s, cb.as_ptr().add(c*SUB_DIM)); if d < bd { bd=d; bc=c; } }
    bc
}

// ---------------------------------------------------------------------------
pub struct VectorDB {
    data: RwLock<Data>,
    index: OnceLock<IVFPQIndex>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB { data: RwLock::new(Data { vectors: Vec::new(), ids: Vec::new() }), index: OnceLock::new() }
    }
    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut d = self.data.write().unwrap();
        d.ids.push(id); d.vectors.extend(vector);
    }
    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut d = self.data.write().unwrap();
        let n = vectors.len();
        d.vectors.reserve(n*DIM); d.ids.reserve(n);
        for (id, v) in vectors { d.ids.push(id); d.vectors.extend(v); }
        n
    }
    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let idx = self.index.get_or_init(|| { let d = self.data.read().unwrap(); IVFPQIndex::build(&d) });
        unsafe { idx.search(vector, top_k) }
    }
}
