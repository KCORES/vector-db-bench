#![allow(unexpected_cfgs)]

use std::sync::OnceLock;

/// Scalar L2 (Euclidean) distance between two vectors.
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    let n = a.len().min(b.len());
    for i in 0..n {
        let d = (a[i] as f64) - (b[i] as f64);
        sum += d * d;
    }
    sum.sqrt()
}

// ===========================================================================
// TopK accumulator: keeps the `k` smallest (distance, id) pairs, ascending.
// Fixed-size (k <= 64) so the hot path has no heap traffic.
// ===========================================================================

pub struct TopK {
    k: usize,
    dists: [f32; 64],
    ids: [u64; 64],
    filled: usize,
}

impl TopK {
    #[inline]
    pub fn new(k: usize) -> Self {
        debug_assert!(k <= 64);
        TopK {
            k,
            dists: [f32::INFINITY; 64],
            ids: [0u64; 64],
            filled: 0,
        }
    }

    #[inline]
    pub fn insert(&mut self, d: f32, id: u64) {
        if self.filled < self.k {
            let mut i = self.filled;
            self.dists[i] = d;
            self.ids[i] = id;
            while i > 0 && self.dists[i] < self.dists[i - 1] {
                self.dists.swap(i, i - 1);
                self.ids.swap(i, i - 1);
                i -= 1;
            }
            self.filled += 1;
        } else if d < self.dists[self.k - 1] {
            let mut i = self.k - 1;
            self.dists[i] = d;
            self.ids[i] = id;
            while i > 0 && self.dists[i] < self.dists[i - 1] {
                self.dists.swap(i, i - 1);
                self.ids.swap(i, i - 1);
                i -= 1;
            }
        }
    }

    #[inline]
    pub fn into_sorted(self) -> Vec<(f32, u64)> {
        (0..self.filled).map(|i| (self.dists[i], self.ids[i])).collect()
    }
}

// ===========================================================================
// Squared-L2 SIMD kernels (x86_64).
// ===========================================================================

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn reduce512(s: std::arch::x86_64::__m512) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm512_castps512_ps128(s);
    let hi = _mm512_extractf32x4_ps(s, 1);
    let hi2 = _mm512_extractf32x4_ps(s, 2);
    let hi3 = _mm512_extractf32x4_ps(s, 3);
    let s2 = _mm_add_ps(_mm_add_ps(lo, hi), _mm_add_ps(hi2, hi3));
    let s3 = _mm_hadd_ps(s2, s2);
    let s4 = _mm_hadd_ps(s3, s3);
    _mm_cvtss_f32(s4)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn reduce256(s: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(s);
    let hi = _mm256_extractf128_ps(s, 1);
    let s2 = _mm_add_ps(lo, hi);
    let s3 = _mm_hadd_ps(s2, s2);
    let s4 = _mm_hadd_ps(s3, s3);
    _mm_cvtss_f32(s4)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn l2_sq_512(q: *const f32, b: *const f32, dim: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut a4 = _mm512_setzero_ps();
    let mut a5 = _mm512_setzero_ps();
    let mut a6 = _mm512_setzero_ps();
    let mut a7 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 128 <= dim {
        let d0 = _mm512_sub_ps(_mm512_loadu_ps(q.add(i)), _mm512_loadu_ps(b.add(i)));
        a0 = _mm512_fmadd_ps(d0, d0, a0);
        let d1 = _mm512_sub_ps(_mm512_loadu_ps(q.add(i + 16)), _mm512_loadu_ps(b.add(i + 16)));
        a1 = _mm512_fmadd_ps(d1, d1, a1);
        let d2 = _mm512_sub_ps(_mm512_loadu_ps(q.add(i + 32)), _mm512_loadu_ps(b.add(i + 32)));
        a2 = _mm512_fmadd_ps(d2, d2, a2);
        let d3 = _mm512_sub_ps(_mm512_loadu_ps(q.add(i + 48)), _mm512_loadu_ps(b.add(i + 48)));
        a3 = _mm512_fmadd_ps(d3, d3, a3);
        let d4 = _mm512_sub_ps(_mm512_loadu_ps(q.add(i + 64)), _mm512_loadu_ps(b.add(i + 64)));
        a4 = _mm512_fmadd_ps(d4, d4, a4);
        let d5 = _mm512_sub_ps(_mm512_loadu_ps(q.add(i + 80)), _mm512_loadu_ps(b.add(i + 80)));
        a5 = _mm512_fmadd_ps(d5, d5, a5);
        let d6 = _mm512_sub_ps(_mm512_loadu_ps(q.add(i + 96)), _mm512_loadu_ps(b.add(i + 96)));
        a6 = _mm512_fmadd_ps(d6, d6, a6);
        let d7 = _mm512_sub_ps(_mm512_loadu_ps(q.add(i + 112)), _mm512_loadu_ps(b.add(i + 112)));
        a7 = _mm512_fmadd_ps(d7, d7, a7);
        i += 128;
    }
    while i + 16 <= dim {
        let d = _mm512_sub_ps(_mm512_loadu_ps(q.add(i)), _mm512_loadu_ps(b.add(i)));
        a0 = _mm512_fmadd_ps(d, d, a0);
        i += 16;
    }
    let s = _mm512_add_ps(
        _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)),
        _mm512_add_ps(_mm512_add_ps(a4, a5), _mm512_add_ps(a6, a7)),
    );
    let mut r = reduce512(s);
    while i < dim {
        let d = *q.add(i) - *b.add(i);
        r += d * d;
        i += 1;
    }
    r
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn l2_sq_256(q: *const f32, b: *const f32, dim: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= dim {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(q.add(i)), _mm256_loadu_ps(b.add(i)));
        a0 = _mm256_fmadd_ps(d0, d0, a0);
        let d1 = _mm256_sub_ps(_mm256_loadu_ps(q.add(i + 8)), _mm256_loadu_ps(b.add(i + 8)));
        a1 = _mm256_fmadd_ps(d1, d1, a1);
        let d2 = _mm256_sub_ps(_mm256_loadu_ps(q.add(i + 16)), _mm256_loadu_ps(b.add(i + 16)));
        a2 = _mm256_fmadd_ps(d2, d2, a2);
        let d3 = _mm256_sub_ps(_mm256_loadu_ps(q.add(i + 24)), _mm256_loadu_ps(b.add(i + 24)));
        a3 = _mm256_fmadd_ps(d3, d3, a3);
        i += 32;
    }
    while i + 8 <= dim {
        let d = _mm256_sub_ps(_mm256_loadu_ps(q.add(i)), _mm256_loadu_ps(b.add(i)));
        a0 = _mm256_fmadd_ps(d, d, a0);
        i += 8;
    }
    let s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    let mut r = reduce256(s);
    while i < dim {
        let d = *q.add(i) - *b.add(i);
        r += d * d;
        i += 1;
    }
    r
}

unsafe fn l2_sq_scalar(q: *const f32, b: *const f32, dim: usize) -> f32 {
    let mut r = 0f32;
    for i in 0..dim {
        let d = *q.add(i) - *b.add(i);
        r += d * d;
    }
    r
}

// ===========================================================================
// Batched scan: compute squared-L2 of `q` against `count` contiguous vectors
// starting at `base`, updating `tk`. `ids` is the parallel id array, or null
// to use (start + index) as the id (useful for centroid probing).
// ===========================================================================

type ScanFn = unsafe fn(*const f32, *const f32, usize, usize, *const u64, usize, &mut TopK);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scan_512(
    q: *const f32,
    base: *const f32,
    count: usize,
    dim: usize,
    ids: *const u64,
    start: usize,
    tk: &mut TopK,
) {
    for vi in 0..count {
        let d = l2_sq_512(q, base.add(vi * dim), dim);
        let id = if ids.is_null() {
            (start + vi) as u64
        } else {
            *ids.add(vi)
        };
        tk.insert(d, id);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scan_256(
    q: *const f32,
    base: *const f32,
    count: usize,
    dim: usize,
    ids: *const u64,
    start: usize,
    tk: &mut TopK,
) {
    for vi in 0..count {
        let d = l2_sq_256(q, base.add(vi * dim), dim);
        let id = if ids.is_null() {
            (start + vi) as u64
        } else {
            *ids.add(vi)
        };
        tk.insert(d, id);
    }
}

unsafe fn scan_scalar(
    q: *const f32,
    base: *const f32,
    count: usize,
    dim: usize,
    ids: *const u64,
    start: usize,
    tk: &mut TopK,
) {
    for vi in 0..count {
        let d = l2_sq_scalar(q, base.add(vi * dim), dim);
        let id = if ids.is_null() {
            (start + vi) as u64
        } else {
            *ids.add(vi)
        };
        tk.insert(d, id);
    }
}

static SCAN_FN: OnceLock<ScanFn> = OnceLock::new();

fn scan_fn() -> ScanFn {
    *SCAN_FN.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return scan_512;
            }
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
            {
                return scan_256;
            }
        }
        scan_scalar
    })
}

/// Scan vectors [start, end) of `base`/`ids`, updating `tk`.
#[inline]
pub fn scan(q: &[f32], base: &[f32], ids: &[u64], start: usize, end: usize, tk: &mut TopK) {
    if start >= end {
        return;
    }
    let dim = q.len();
    let f = scan_fn();
    unsafe {
        f(
            q.as_ptr(),
            base.as_ptr().add(start * dim),
            end - start,
            dim,
            ids.as_ptr().add(start),
            start,
            tk,
        );
    }
}

/// Scan all vectors of `base` (count = len/dim), using position as id.
#[inline]
pub fn scan_pos(q: &[f32], base: &[f32], tk: &mut TopK) {
    if base.is_empty() {
        return;
    }
    let dim = q.len();
    let count = base.len() / dim;
    let f = scan_fn();
    unsafe {
        f(q.as_ptr(), base.as_ptr(), count, dim, std::ptr::null(), 0, tk);
    }
}

// ===========================================================================
// Quantized scan: computes an approximate squared-L2 of `a` (adjusted query,
// a_i = (q_i - min_i) * scale_i) against u8-quantized vectors `qv`.
// t_i = (a_i - u_i) * sqrtw_i;  d = sum t_i^2.
// Appends (d, start_pos + index) to `out`.
// Unrolled 4x for memory-level parallelism.
// ===========================================================================

type QScanFn = unsafe fn(*const f32, *const f32, *const u8, usize, usize, &mut Vec<(f32, u64)>);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn qscan_512(
    a: *const f32,
    sw: *const f32,
    qv: *const u8,
    count: usize,
    start_pos: usize,
    out: &mut Vec<(f32, u64)>,
) {
    use std::arch::x86_64::*;
    let mut av = [_mm512_setzero_ps(); 8];
    let mut sv = [_mm512_setzero_ps(); 8];
    for j in 0..8 {
        av[j] = _mm512_loadu_ps(a.add(j * 16));
        sv[j] = _mm512_loadu_ps(sw.add(j * 16));
    }

    let mut vi = 0usize;
    while vi + 4 <= count {
        let b0 = qv.add(vi * 128);
        let b1 = b0.add(128);
        let b2 = b1.add(128);
        let b3 = b2.add(128);
        _mm_prefetch(b3.add(128) as *const i8, _MM_HINT_T0);
        _mm_prefetch(b3.add(256) as *const i8, _MM_HINT_T0);

        let mut c0 = _mm512_setzero_ps();
        let mut c1 = _mm512_setzero_ps();
        let mut c2 = _mm512_setzero_ps();
        let mut c3 = _mm512_setzero_ps();
        for j in 0..8 {
            let u0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                b0.add(j * 16) as *const __m128i,
            )));
            let u1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                b1.add(j * 16) as *const __m128i,
            )));
            let u2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                b2.add(j * 16) as *const __m128i,
            )));
            let u3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                b3.add(j * 16) as *const __m128i,
            )));
            let t0 = _mm512_mul_ps(_mm512_sub_ps(av[j], u0), sv[j]);
            let t1 = _mm512_mul_ps(_mm512_sub_ps(av[j], u1), sv[j]);
            let t2 = _mm512_mul_ps(_mm512_sub_ps(av[j], u2), sv[j]);
            let t3 = _mm512_mul_ps(_mm512_sub_ps(av[j], u3), sv[j]);
            c0 = _mm512_fmadd_ps(t0, t0, c0);
            c1 = _mm512_fmadd_ps(t1, t1, c1);
            c2 = _mm512_fmadd_ps(t2, t2, c2);
            c3 = _mm512_fmadd_ps(t3, t3, c3);
        }
        let p0 = (start_pos + vi) as u64;
        out.push((reduce512(c0), p0));
        out.push((reduce512(c1), p0 + 1));
        out.push((reduce512(c2), p0 + 2));
        out.push((reduce512(c3), p0 + 3));
        vi += 4;
    }
    while vi < count {
        let base = qv.add(vi * 128);
        let mut acc = _mm512_setzero_ps();
        for j in 0..8 {
            let bytes = _mm_loadu_si128(base.add(j * 16) as *const __m128i);
            let i32s = _mm512_cvtepu8_epi32(bytes);
            let f = _mm512_cvtepi32_ps(i32s);
            let t = _mm512_mul_ps(_mm512_sub_ps(av[j], f), sv[j]);
            acc = _mm512_fmadd_ps(t, t, acc);
        }
        let d = reduce512(acc);
        out.push((d, (start_pos + vi) as u64));
        vi += 1;
    }
}

unsafe fn qscan_scalar(
    a: *const f32,
    sw: *const f32,
    qv: *const u8,
    count: usize,
    start_pos: usize,
    out: &mut Vec<(f32, u64)>,
) {
    for vi in 0..count {
        let mut acc = 0f32;
        for d in 0..128 {
            let u = *qv.add(vi * 128 + d) as f32;
            let t = (*a.add(d) - u) * *sw.add(d);
            acc += t * t;
        }
        out.push((acc, (start_pos + vi) as u64));
    }
}

static QSCAN_FN: OnceLock<QScanFn> = OnceLock::new();

fn qscan_fn() -> QScanFn {
    *QSCAN_FN.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
            {
                return qscan_512;
            }
        }
        qscan_scalar
    })
}

/// Quantized scan over `qv` (packed u8, 128 bytes per vector).
#[inline]
pub fn qscan(a: &[f32], sw: &[f32], qv: &[u8], start_pos: usize, out: &mut Vec<(f32, u64)>) {
    if qv.is_empty() {
        return;
    }
    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(sw.len(), 128);
    let count = qv.len() / 128;
    let f = qscan_fn();
    unsafe {
        f(a.as_ptr(), sw.as_ptr(), qv.as_ptr(), count, start_pos, out);
    }
}

// ===========================================================================
// Nearest centroid (used during index build).
// ===========================================================================

type NearestFn = unsafe fn(*const f32, *const f32, usize, usize) -> u32;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn nearest_512(q: *const f32, centroids: *const f32, k: usize, dim: usize) -> u32 {
    let mut best = 0u32;
    let mut bd = f32::INFINITY;
    for c in 0..k {
        let d = l2_sq_512(q, centroids.add(c * dim), dim);
        if d < bd {
            bd = d;
            best = c as u32;
        }
    }
    best
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn nearest_256(q: *const f32, centroids: *const f32, k: usize, dim: usize) -> u32 {
    let mut best = 0u32;
    let mut bd = f32::INFINITY;
    for c in 0..k {
        let d = l2_sq_256(q, centroids.add(c * dim), dim);
        if d < bd {
            bd = d;
            best = c as u32;
        }
    }
    best
}

unsafe fn nearest_scalar(q: *const f32, centroids: *const f32, k: usize, dim: usize) -> u32 {
    let mut best = 0u32;
    let mut bd = f32::INFINITY;
    for c in 0..k {
        let d = l2_sq_scalar(q, centroids.add(c * dim), dim);
        if d < bd {
            bd = d;
            best = c as u32;
        }
    }
    best
}

static NEAREST_FN: OnceLock<NearestFn> = OnceLock::new();

/// Index of the closest centroid to `q` among `centroids` (k of them).
pub fn nearest_centroid(q: &[f32], centroids: &[f32], k: usize) -> u32 {
    let f = *NEAREST_FN.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return nearest_512;
            }
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
            {
                return nearest_256;
            }
        }
        nearest_scalar
    });
    unsafe { f(q.as_ptr(), centroids.as_ptr(), k, q.len()) }
}

// ===========================================================================
// Single squared-L2 dispatch (general purpose).
// ===========================================================================

type L2Fn = unsafe fn(*const f32, *const f32, usize) -> f32;

static L2_FN: OnceLock<L2Fn> = OnceLock::new();

/// Squared L2 distance between two slices, SIMD accelerated.
pub fn l2_sq_simd(q: &[f32], b: &[f32]) -> f32 {
    let f = *L2_FN.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return l2_sq_512;
            }
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
            {
                return l2_sq_256;
            }
        }
        l2_sq_scalar
    });
    unsafe { f(q.as_ptr(), b.as_ptr(), q.len()) }
}
