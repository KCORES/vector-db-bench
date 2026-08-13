//! SIMD-accelerated L2 (Euclidean) squared distance for f32 slices.

use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_sq_avx512(a: *const f32, b: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = [_mm512_setzero_ps(); 8];
    let mut i = 0usize;
    while i + 128 <= n {
        for c in 0..8 {
            let av = _mm512_loadu_ps(a.add(i + c * 16));
            let bv = _mm512_loadu_ps(b.add(i + c * 16));
            let d = _mm512_sub_ps(av, bv);
            acc[c] = _mm512_fmadd_ps(d, d, acc[c]);
        }
        i += 128;
    }
    while i + 16 <= n {
        let av = _mm512_loadu_ps(a.add(i));
        let bv = _mm512_loadu_ps(b.add(i));
        let d = _mm512_sub_ps(av, bv);
        acc[0] = _mm512_fmadd_ps(d, d, acc[0]);
        i += 16;
    }
    let mut s = _mm512_setzero_ps();
    for c in 0..8 {
        s = _mm512_add_ps(s, acc[c]);
    }
    let mut sum = _mm512_reduce_add_ps(s);
    while i < n {
        let d = *a.add(i) - *b.add(i);
        sum += d * d;
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn l2_sq_avx2(a: *const f32, b: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 8];
    let mut i = 0usize;
    while i + 64 <= n {
        for c in 0..8 {
            let av = _mm256_loadu_ps(a.add(i + c * 8));
            let bv = _mm256_loadu_ps(b.add(i + c * 8));
            let d = _mm256_sub_ps(av, bv);
            acc[c] = _mm256_fmadd_ps(d, d, acc[c]);
        }
        i += 64;
    }
    while i + 8 <= n {
        let av = _mm256_loadu_ps(a.add(i));
        let bv = _mm256_loadu_ps(b.add(i));
        let d = _mm256_sub_ps(av, bv);
        acc[0] = _mm256_fmadd_ps(d, d, acc[0]);
        i += 8;
    }
    let mut s = _mm256_setzero_ps();
    for c in 0..8 {
        s = _mm256_add_ps(s, acc[c]);
    }
    let hi = _mm256_extractf128_ps(s, 1);
    let lo = _mm256_castps256_ps128(s);
    let s128 = _mm_add_ps(hi, lo);
    let s2 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    let s3 = _mm_add_ps(s2, _mm_shuffle_ps(s2, s2, 1));
    let mut sum = _mm_cvtss_f32(s3);
    while i < n {
        let d = *a.add(i) - *b.add(i);
        sum += d * d;
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn l2_sq_sse2(a: *const f32, b: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = [_mm_setzero_ps(); 4];
    let mut i = 0usize;
    while i + 16 <= n {
        for c in 0..4 {
            let av = _mm_loadu_ps(a.add(i + c * 4));
            let bv = _mm_loadu_ps(b.add(i + c * 4));
            let d = _mm_sub_ps(av, bv);
            acc[c] = _mm_add_ps(acc[c], _mm_mul_ps(d, d));
        }
        i += 16;
    }
    while i + 4 <= n {
        let av = _mm_loadu_ps(a.add(i));
        let bv = _mm_loadu_ps(b.add(i));
        let d = _mm_sub_ps(av, bv);
        acc[0] = _mm_add_ps(acc[0], _mm_mul_ps(d, d));
        i += 4;
    }
    let mut s = _mm_setzero_ps();
    for c in 0..4 {
        s = _mm_add_ps(s, acc[c]);
    }
    let s2 = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s3 = _mm_add_ps(s2, _mm_shuffle_ps(s2, s2, 1));
    let mut sum = _mm_cvtss_f32(s3);
    while i < n {
        let d = *a.add(i) - *b.add(i);
        sum += d * d;
        i += 1;
    }
    sum
}

/// Squared L2 distance between two f32 slices.
#[inline]
pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if is_x86_feature_detected!("avx512f") {
            return l2_sq_avx512(pa, pb, n);
        }
        if is_x86_feature_detected!("avx2") {
            return l2_sq_avx2(pa, pb, n);
        }
        if is_x86_feature_detected!("sse2") {
            return l2_sq_sse2(pa, pb, n);
        }
    }
    let mut s = 0f32;
    for i in 0..n {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

static HAS_AVX512: OnceLock<bool> = OnceLock::new();

/// Squared L2 with minimal dispatch overhead (feature check cached).
#[inline]
pub fn l2_sq_fast(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if *HAS_AVX512.get_or_init(|| is_x86_feature_detected!("avx512f")) {
            return unsafe { l2_sq_avx512(a.as_ptr(), b.as_ptr(), a.len()) };
        }
    }
    l2_sq(a, b)
}

/// L2 (Euclidean) distance between two f32 slices.
#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    (l2_sq(a, b) as f64).sqrt()
}
