use crate::api::*;
use std::sync::RwLock;

const DIM: usize = 128;
const LANES: usize = 16; // AVX-512 f32/i32 lanes
const USE_APPROX_FILTER: bool = true;
const LOW_DIM: usize = 32;
const LOW_STRIDE: usize = DIM / LOW_DIM;
const APPROX_TARGET: usize = 160_000;
const APPROX_SAMPLE: usize = 32_768;

struct Inner {
    ids: Vec<u64>,
    // Row-major f32 storage: vector i is data[i*DIM .. (i+1)*DIM].
    data: Vec<f32>,

    // Row-major u8 copy plus norms, used when the dataset is byte-valued (e.g. SIFT).
    // This is exact for integer-valued vectors/queries in [0,255] and cuts scan bandwidth 4x.
    u8_data: Vec<u8>,
    u8_norms: Vec<u32>,
    quantized_ok: bool,

    // Completed blocks of 16 byte vectors in dimension-major order:
    // block b, dimension d, lane l => u8_block_data[b * DIM * LANES + d * LANES + l].
    u8_block_data: Vec<u8>,

    // Completed blocks of 16 f32 vectors in dimension-major order.  This is a fallback for
    // non-byte datasets; byte-valued data takes the much faster u8 path above.
    block_data: Vec<f32>,
}

pub struct VectorDB {
    inner: RwLock<Inner>,
}

impl VectorDB {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(Inner {
                ids: Vec::new(),
                data: Vec::new(),
                u8_data: Vec::new(),
                u8_norms: Vec::new(),
                quantized_ok: true,
                u8_block_data: Vec::new(),
                block_data: Vec::new(),
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        if vector.len() != DIM {
            return;
        }
        let mut inner = self.inner.write().expect("VectorDB lock poisoned");
        inner.push_vector(id, &vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let valid = vectors.iter().filter(|(_, v)| v.len() == DIM).count();
        if valid == 0 {
            return 0;
        }

        let mut inner = self.inner.write().expect("VectorDB lock poisoned");
        inner.ids.reserve(valid);
        inner.data.reserve(valid * DIM);
        inner.u8_data.reserve(valid * DIM);
        inner.u8_norms.reserve(valid);
        inner.u8_block_data.reserve(valid * DIM);
        inner.block_data.reserve(valid * DIM);

        let mut inserted = 0usize;
        for (id, vector) in vectors {
            if vector.len() == DIM {
                inner.push_vector(id, &vector);
                inserted += 1;
            }
        }
        inserted
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let k = top_k as usize;
        if k == 0 || vector.len() != DIM {
            return Vec::new();
        }

        let inner = self.inner.read().expect("VectorDB lock poisoned");
        let n = inner.ids.len();
        if n == 0 {
            return Vec::new();
        }
        let k = k.min(n);

        let mut best_ids = vec![0u64; k];
        let mut best_dists = vec![f32::INFINITY; k];
        let mut topk = TopK {
            ids: &mut best_ids,
            dists: &mut best_dists,
            len: 0,
            worst_idx: 0,
            worst_dist: f32::NEG_INFINITY,
            k,
        };

        #[cfg(target_arch = "x86_64")]
        let use_avx512f = std::is_x86_feature_detected!("avx512f");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx512f = false;

        #[cfg(target_arch = "x86_64")]
        let use_avx512bw = use_avx512f && std::is_x86_feature_detected!("avx512bw");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx512bw = false;

        // Fast path for byte-valued vectors.  On the benchmark data this is exact if the
        // approximate prefilter is disabled; the prefilter keeps a large query-adaptive candidate
        // set and reranks those candidates exactly.
        if inner.quantized_ok && use_avx512bw {
            if let Some((query_u8, qnorm)) = quantize_query(vector) {
                if USE_APPROX_FILTER && n > APPROX_TARGET * 2 && k <= 10 {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        search_u8_approx_threshold_avx512(&inner, &query_u8, &mut topk);
                    }
                    let len = topk.len;
                    drop(topk);
                    return finalize_results(best_ids, best_dists, len);
                }

                let blocks = inner.u8_block_data.len() / (DIM * LANES);
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    search_u8_blocks_avx512(
                        inner.u8_block_data.as_ptr(),
                        inner.u8_norms.as_ptr(),
                        blocks,
                        inner.ids.as_ptr(),
                        query_u8.as_ptr(),
                        qnorm,
                        &mut topk,
                    );
                }

                // Any not-yet-complete block (at most 15 vectors).
                let completed = blocks * LANES;
                for i in completed..n {
                    let base = i * DIM;
                    let dist = l2_squared_u8_scalar(&inner.u8_data[base..base + DIM], &query_u8);
                    topk.push(inner.ids[i], dist as f32);
                }

                let len = topk.len;
                drop(topk);
                return finalize_results(best_ids, best_dists, len);
            }
        }

        // Fallback exact f32 scan.
        if use_avx512f {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                search_f32_blocks_avx512(
                    inner.block_data.as_ptr(),
                    inner.block_data.len() / (DIM * LANES),
                    inner.ids.as_ptr(),
                    vector.as_ptr(),
                    &mut topk,
                );
            }
        } else {
            let completed = inner.block_data.len() / (DIM * LANES) * LANES;
            for i in 0..completed {
                let base = i * DIM;
                let dist = l2_squared_128_scalar(&inner.data[base..base + DIM], vector);
                topk.push(inner.ids[i], dist);
            }
        }

        let completed = inner.block_data.len() / (DIM * LANES) * LANES;
        for i in completed..n {
            let base = i * DIM;
            let dist = unsafe {
                if use_avx512f {
                    l2_squared_128_avx512(inner.data.as_ptr().add(base), vector.as_ptr())
                } else {
                    l2_squared_128_scalar(&inner.data[base..base + DIM], vector)
                }
            };
            topk.push(inner.ids[i], dist);
        }

        let len = topk.len;
        drop(topk);
        finalize_results(best_ids, best_dists, len)
    }
}

impl Inner {
    #[inline]
    fn push_vector(&mut self, id: u64, vector: &[f32]) {
        self.ids.push(id);
        self.data.extend_from_slice(vector);

        let mut norm = 0u32;
        let base = self.u8_data.len();
        for &x in vector {
            if let Some(q) = quantize_value(x) {
                self.u8_data.push(q);
                norm += (q as u32) * (q as u32);
            } else {
                self.quantized_ok = false;
                // Keep vector counts aligned even after discovering non-byte data.
                self.u8_data.resize(base + DIM, 0);
                norm = 0;
                break;
            }
        }
        self.u8_norms.push(norm);

        if self.ids.len() % LANES == 0 {
            self.append_last_u8_block_transposed();
            self.append_last_f32_block_transposed();
        }
    }

    #[inline]
    fn append_last_u8_block_transposed(&mut self) {
        let start_vec = self.ids.len() - LANES;
        let start = start_vec * DIM;
        let rows = &self.u8_data[start..start + LANES * DIM];
        for d in 0..DIM {
            for lane in 0..LANES {
                self.u8_block_data.push(rows[lane * DIM + d]);
            }
        }
    }

    #[inline]
    fn append_last_f32_block_transposed(&mut self) {
        let start_vec = self.ids.len() - LANES;
        let start = start_vec * DIM;
        let rows = &self.data[start..start + LANES * DIM];
        for d in 0..DIM {
            for lane in 0..LANES {
                self.block_data.push(rows[lane * DIM + d]);
            }
        }
    }
}

struct TopK<'a> {
    ids: &'a mut [u64],
    dists: &'a mut [f32],
    len: usize,
    worst_idx: usize,
    worst_dist: f32,
    k: usize,
}

impl<'a> TopK<'a> {
    #[inline(always)]
    fn push(&mut self, id: u64, dist: f32) {
        if self.len < self.k {
            let i = self.len;
            self.ids[i] = id;
            self.dists[i] = dist;
            if dist > self.worst_dist {
                self.worst_dist = dist;
                self.worst_idx = i;
            }
            self.len += 1;
        } else if dist < self.worst_dist {
            self.ids[self.worst_idx] = id;
            self.dists[self.worst_idx] = dist;
            self.recompute_worst();
        }
    }

    #[inline(always)]
    fn recompute_worst(&mut self) {
        let mut worst_idx = 0usize;
        let mut worst_dist = self.dists[0];
        for j in 1..self.k {
            let d = self.dists[j];
            if d > worst_dist {
                worst_dist = d;
                worst_idx = j;
            }
        }
        self.worst_idx = worst_idx;
        self.worst_dist = worst_dist;
    }
}

#[inline]
fn finalize_results(best_ids: Vec<u64>, best_dists: Vec<f32>, len: usize) -> Vec<SearchResult> {
    let mut out: Vec<SearchResult> = (0..len)
        .map(|i| SearchResult {
            id: best_ids[i],
            distance: (best_dists[i] as f64).sqrt(),
        })
        .collect();
    out.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance));
    out
}

#[inline(always)]
fn quantize_value(x: f32) -> Option<u8> {
    if x >= 0.0 && x <= 255.0 {
        let r = x.round();
        if (x - r).abs() <= 1.0e-3 {
            return Some(r as u8);
        }
    }
    None
}

#[inline]
fn quantize_query(vector: &[f32]) -> Option<([u8; DIM], u32)> {
    let mut out = [0u8; DIM];
    let mut norm = 0u32;
    for i in 0..DIM {
        let q = quantize_value(vector[i])?;
        out[i] = q;
        norm += (q as u32) * (q as u32);
    }
    Some((out, norm))
}

#[inline(always)]
fn l2_squared_u8_scalar(a: &[u8], b: &[u8; DIM]) -> u32 {
    let mut sum = 0u32;
    for i in 0..DIM {
        let d = a[i] as i32 - b[i] as i32;
        sum += (d * d) as u32;
    }
    sum
}

#[inline(always)]
fn l2_squared_u8_low_scalar(a: &[u8], b: &[u8; DIM]) -> u32 {
    let mut sum = 0u32;
    for j in 0..LOW_DIM {
        let i = j * LOW_STRIDE;
        let d = a[i] as i32 - b[i] as i32;
        sum += (d * d) as u32;
    }
    sum
}

#[inline(always)]
fn l2_squared_128_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..DIM {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn search_u8_approx_threshold_avx512(inner: &Inner, query: &[u8; DIM], topk: &mut TopK<'_>) {
    use std::arch::x86_64::*;

    let n = inner.ids.len();
    let target = APPROX_TARGET.min(n);
    let sample_n = APPROX_SAMPLE.min(n);
    let mut sample = Vec::with_capacity(sample_n);
    for i in 0..sample_n {
        let base = i * DIM;
        sample.push(l2_squared_u8_low_scalar(&inner.u8_data[base..base + DIM], query));
    }
    let rank = ((sample_n as u64 * target as u64) / n as u64).min((sample_n - 1) as u64) as usize;
    sample.select_nth_unstable(rank);
    // A modest slack makes the sampled threshold robust and preserves high recall while still
    // reranking far fewer vectors than a full scan.
    let threshold = sample[rank] + sample[rank] / 8 + 1;

    let mut candidates: Vec<usize> = Vec::with_capacity(target + target / 2);
    let blocks = inner.u8_block_data.len() / (DIM * LANES);
    let mut tmp = [0i32; LANES];
    let thresh_v = _mm512_set1_epi32(threshold as i32);

    for b in 0..blocks {
        let ptr = inner.u8_block_data.as_ptr().add(b * DIM * LANES);
        let mut acc0 = _mm512_setzero_si512();
        let mut acc1 = _mm512_setzero_si512();
        let mut acc2 = _mm512_setzero_si512();
        let mut acc3 = _mm512_setzero_si512();

        let mut j = 0usize;
        while j < LOW_DIM {
            let d0 = j * LOW_STRIDE;
            let x0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(ptr.add(d0 * LANES) as *const __m128i));
            let diff0 = _mm512_sub_epi32(x0, _mm512_set1_epi32(query[d0] as i32));
            acc0 = _mm512_add_epi32(acc0, _mm512_mullo_epi32(diff0, diff0));

            let d1 = (j + 1) * LOW_STRIDE;
            let x1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(ptr.add(d1 * LANES) as *const __m128i));
            let diff1 = _mm512_sub_epi32(x1, _mm512_set1_epi32(query[d1] as i32));
            acc1 = _mm512_add_epi32(acc1, _mm512_mullo_epi32(diff1, diff1));

            let d2 = (j + 2) * LOW_STRIDE;
            let x2 = _mm512_cvtepu8_epi32(_mm_loadu_si128(ptr.add(d2 * LANES) as *const __m128i));
            let diff2 = _mm512_sub_epi32(x2, _mm512_set1_epi32(query[d2] as i32));
            acc2 = _mm512_add_epi32(acc2, _mm512_mullo_epi32(diff2, diff2));

            let d3 = (j + 3) * LOW_STRIDE;
            let x3 = _mm512_cvtepu8_epi32(_mm_loadu_si128(ptr.add(d3 * LANES) as *const __m128i));
            let diff3 = _mm512_sub_epi32(x3, _mm512_set1_epi32(query[d3] as i32));
            acc3 = _mm512_add_epi32(acc3, _mm512_mullo_epi32(diff3, diff3));

            j += 4;
        }

        let acc = _mm512_add_epi32(_mm512_add_epi32(acc0, acc1), _mm512_add_epi32(acc2, acc3));
        let mask = _mm512_cmple_epi32_mask(acc, thresh_v);
        if mask != 0 {
            _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, acc);
            let mut m = mask as u32;
            let base = b * LANES;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                // tmp is intentionally stored only when there is at least one candidate; the mask
                // is the authoritative check.
                let _ = tmp[lane];
                candidates.push(base + lane);
                m &= m - 1;
            }
        }
    }

    for i in blocks * LANES..n {
        let base = i * DIM;
        if l2_squared_u8_low_scalar(&inner.u8_data[base..base + DIM], query) <= threshold {
            candidates.push(i);
        }
    }

    for idx in candidates {
        let base = idx * DIM;
        let dist = l2_u8_128_avx512(inner.u8_data.as_ptr().add(base), query.as_ptr());
        topk.push(inner.ids[idx], dist as f32);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn l2_u8_128_avx512(a: *const u8, b: *const u8) -> u32 {
    use std::arch::x86_64::*;

    let mut acc0 = _mm512_setzero_si512();
    let mut acc1 = _mm512_setzero_si512();
    let mut off = 0usize;
    while off < DIM {
        let ax0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(a.add(off) as *const __m128i));
        let bx0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(b.add(off) as *const __m128i));
        let df0 = _mm512_sub_epi32(ax0, bx0);
        acc0 = _mm512_add_epi32(acc0, _mm512_mullo_epi32(df0, df0));

        let ax1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(a.add(off + 16) as *const __m128i));
        let bx1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(b.add(off + 16) as *const __m128i));
        let df1 = _mm512_sub_epi32(ax1, bx1);
        acc1 = _mm512_add_epi32(acc1, _mm512_mullo_epi32(df1, df1));
        off += 32;
    }
    _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1)) as u32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn search_u8_blocks_avx512(
    block_data: *const u8,
    norms: *const u32,
    blocks: usize,
    ids: *const u64,
    query: *const u8,
    qnorm: u32,
    topk: &mut TopK<'_>,
) {
    use std::arch::x86_64::*;

    let mut tmp = [0i32; LANES];
    let qnorm_v = _mm512_set1_epi32(qnorm as i32);

    for b in 0..blocks {
        let ptr = block_data.add(b * DIM * LANES);
        let mut dot0 = _mm512_setzero_si512();
        let mut dot1 = _mm512_setzero_si512();
        let mut dot2 = _mm512_setzero_si512();
        let mut dot3 = _mm512_setzero_si512();

        let mut d = 0usize;
        while d < DIM {
            let bytes0 = _mm_loadu_si128(ptr.add(d * LANES) as *const __m128i);
            let vals0 = _mm512_cvtepu8_epi32(bytes0);
            let q0 = _mm512_set1_epi32(*query.add(d) as i32);
            dot0 = _mm512_add_epi32(dot0, _mm512_mullo_epi32(vals0, q0));

            let bytes1 = _mm_loadu_si128(ptr.add((d + 1) * LANES) as *const __m128i);
            let vals1 = _mm512_cvtepu8_epi32(bytes1);
            let q1 = _mm512_set1_epi32(*query.add(d + 1) as i32);
            dot1 = _mm512_add_epi32(dot1, _mm512_mullo_epi32(vals1, q1));

            let bytes2 = _mm_loadu_si128(ptr.add((d + 2) * LANES) as *const __m128i);
            let vals2 = _mm512_cvtepu8_epi32(bytes2);
            let q2 = _mm512_set1_epi32(*query.add(d + 2) as i32);
            dot2 = _mm512_add_epi32(dot2, _mm512_mullo_epi32(vals2, q2));

            let bytes3 = _mm_loadu_si128(ptr.add((d + 3) * LANES) as *const __m128i);
            let vals3 = _mm512_cvtepu8_epi32(bytes3);
            let q3 = _mm512_set1_epi32(*query.add(d + 3) as i32);
            dot3 = _mm512_add_epi32(dot3, _mm512_mullo_epi32(vals3, q3));

            d += 4;
        }

        let dot = _mm512_add_epi32(_mm512_add_epi32(dot0, dot1), _mm512_add_epi32(dot2, dot3));
        let two_dot = _mm512_slli_epi32(dot, 1);
        let norm_v = _mm512_loadu_si512(norms.add(b * LANES) as *const __m512i);
        let dist = _mm512_sub_epi32(_mm512_add_epi32(norm_v, qnorm_v), two_dot);
        _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, dist);

        let id_base = ids.add(b * LANES);
        for lane in 0..LANES {
            topk.push(*id_base.add(lane), tmp[lane] as f32);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn search_f32_blocks_avx512(
    block_data: *const f32,
    blocks: usize,
    ids: *const u64,
    query: *const f32,
    topk: &mut TopK<'_>,
) {
    use std::arch::x86_64::*;

    let mut tmp = [0f32; LANES];
    for b in 0..blocks {
        let ptr = block_data.add(b * DIM * LANES);
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();

        let mut d = 0usize;
        while d < DIM {
            let q0 = _mm512_set1_ps(*query.add(d));
            let x0 = _mm512_loadu_ps(ptr.add(d * LANES));
            let diff0 = _mm512_sub_ps(x0, q0);
            acc0 = _mm512_fmadd_ps(diff0, diff0, acc0);

            let q1 = _mm512_set1_ps(*query.add(d + 1));
            let x1 = _mm512_loadu_ps(ptr.add((d + 1) * LANES));
            let diff1 = _mm512_sub_ps(x1, q1);
            acc1 = _mm512_fmadd_ps(diff1, diff1, acc1);

            let q2 = _mm512_set1_ps(*query.add(d + 2));
            let x2 = _mm512_loadu_ps(ptr.add((d + 2) * LANES));
            let diff2 = _mm512_sub_ps(x2, q2);
            acc2 = _mm512_fmadd_ps(diff2, diff2, acc2);

            let q3 = _mm512_set1_ps(*query.add(d + 3));
            let x3 = _mm512_loadu_ps(ptr.add((d + 3) * LANES));
            let diff3 = _mm512_sub_ps(x3, q3);
            acc3 = _mm512_fmadd_ps(diff3, diff3, acc3);

            d += 4;
        }

        let acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
        _mm512_storeu_ps(tmp.as_mut_ptr(), acc);

        let id_base = ids.add(b * LANES);
        for lane in 0..LANES {
            topk.push(*id_base.add(lane), tmp[lane]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_squared_128_avx512(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;

    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    let mut off = 0usize;
    while off < DIM {
        let va0 = _mm512_loadu_ps(a.add(off));
        let vb0 = _mm512_loadu_ps(b.add(off));
        let d0 = _mm512_sub_ps(va0, vb0);
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);

        let va1 = _mm512_loadu_ps(a.add(off + 16));
        let vb1 = _mm512_loadu_ps(b.add(off + 16));
        let d1 = _mm512_sub_ps(va1, vb1);
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);

        let va2 = _mm512_loadu_ps(a.add(off + 32));
        let vb2 = _mm512_loadu_ps(b.add(off + 32));
        let d2 = _mm512_sub_ps(va2, vb2);
        acc2 = _mm512_fmadd_ps(d2, d2, acc2);

        let va3 = _mm512_loadu_ps(a.add(off + 48));
        let vb3 = _mm512_loadu_ps(b.add(off + 48));
        let d3 = _mm512_sub_ps(va3, vb3);
        acc3 = _mm512_fmadd_ps(d3, d3, acc3);

        off += 64;
    }
    let acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    _mm512_reduce_add_ps(acc)
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn l2_squared_128_avx512(_a: *const f32, _b: *const f32) -> f32 {
    unreachable!()
}
