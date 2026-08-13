#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

const DIM: usize = 128;

/// Squared L2 distance (f64).
#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return unsafe { l2_distance_avx512(a, b) };
        }
        if is_x86_feature_detected!("avx2") {
            return unsafe { l2_distance_avx2(a, b) };
        }
    }
    l2_distance_scalar(a, b)
}

/// Slice dot product.
#[inline(always)]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            if a.len() == DIM {
                return unsafe { dot_avx512_128(a.as_ptr(), b.as_ptr()) };
            }
            return unsafe { dot_avx512(a, b) };
        }
        if is_x86_feature_detected!("avx2") {
            return unsafe { dot_avx2(a, b) };
        }
    }
    dot_scalar(a, b)
}

/// Unsafe raw-pointer variant: callers must ensure pointers reference 128 valid
/// floats. Only safe to call after AVX-512 has been detected.
#[inline(always)]
pub unsafe fn dot_f32_avx512_128_ptr(a: *const f32, b: *const f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        dot_avx512_128(a, b)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let sa = std::slice::from_raw_parts(a, DIM);
        let sb = std::slice::from_raw_parts(b, DIM);
        dot_scalar(sa, sb)
    }
}

fn l2_distance_scalar(a: &[f32], b: &[f32]) -> f64 {
    let mut sum: f32 = 0.0;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum as f64
}

fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum: f32 = 0.0;
    for i in 0..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

/// Specialized 128-float dot product with AVX-512, fully unrolled, 4 accumulators.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn dot_avx512_128(a: *const f32, b: *const f32) -> f32 {
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();

    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a),       _mm512_loadu_ps(b),       acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(16)), _mm512_loadu_ps(b.add(16)), acc1);
    acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(32)), _mm512_loadu_ps(b.add(32)), acc2);
    acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(48)), _mm512_loadu_ps(b.add(48)), acc3);
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(64)), _mm512_loadu_ps(b.add(64)), acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(80)), _mm512_loadu_ps(b.add(80)), acc1);
    acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(96)), _mm512_loadu_ps(b.add(96)), acc2);
    acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(112)), _mm512_loadu_ps(b.add(112)), acc3);

    _mm512_reduce_add_ps(_mm512_add_ps(
        _mm512_add_ps(acc0, acc1),
        _mm512_add_ps(acc2, acc3),
    ))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len();
    let mut i = 0;
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    while i + 64 <= n {
        let d0 = _mm512_sub_ps(_mm512_loadu_ps(a.as_ptr().add(i)), _mm512_loadu_ps(b.as_ptr().add(i)));
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        let d1 = _mm512_sub_ps(_mm512_loadu_ps(a.as_ptr().add(i+16)), _mm512_loadu_ps(b.as_ptr().add(i+16)));
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);
        let d2 = _mm512_sub_ps(_mm512_loadu_ps(a.as_ptr().add(i+32)), _mm512_loadu_ps(b.as_ptr().add(i+32)));
        acc0 = _mm512_fmadd_ps(d2, d2, acc0);
        let d3 = _mm512_sub_ps(_mm512_loadu_ps(a.as_ptr().add(i+48)), _mm512_loadu_ps(b.as_ptr().add(i+48)));
        acc1 = _mm512_fmadd_ps(d3, d3, acc1);
        i += 64;
    }
    let mut acc = _mm512_add_ps(acc0, acc1);
    while i + 16 <= n {
        let d = _mm512_sub_ps(_mm512_loadu_ps(a.as_ptr().add(i)), _mm512_loadu_ps(b.as_ptr().add(i)));
        acc = _mm512_fmadd_ps(d, d, acc);
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(acc);
    while i < n {
        let d = *a.get_unchecked(i) - *b.get_unchecked(i);
        sum += d * d;
        i += 1;
    }
    sum as f64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_avx512(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut i = 0;
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    while i + 64 <= n {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.as_ptr().add(i)), _mm512_loadu_ps(b.as_ptr().add(i)), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a.as_ptr().add(i+16)), _mm512_loadu_ps(b.as_ptr().add(i+16)), acc1);
        acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(a.as_ptr().add(i+32)), _mm512_loadu_ps(b.as_ptr().add(i+32)), acc2);
        acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(a.as_ptr().add(i+48)), _mm512_loadu_ps(b.as_ptr().add(i+48)), acc3);
        i += 64;
    }
    let mut acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    while i + 16 <= n {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a.as_ptr().add(i)), _mm512_loadu_ps(b.as_ptr().add(i)), acc);
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(acc);
    while i < n { sum += *a.get_unchecked(i) * *b.get_unchecked(i); i += 1; }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn l2_distance_avx2(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len();
    let mut i = 0;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    while i + 32 <= n {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        let d1 = _mm256_sub_ps(_mm256_loadu_ps(a.as_ptr().add(i+8)), _mm256_loadu_ps(b.as_ptr().add(i+8)));
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
        let d2 = _mm256_sub_ps(_mm256_loadu_ps(a.as_ptr().add(i+16)), _mm256_loadu_ps(b.as_ptr().add(i+16)));
        acc0 = _mm256_fmadd_ps(d2, d2, acc0);
        let d3 = _mm256_sub_ps(_mm256_loadu_ps(a.as_ptr().add(i+24)), _mm256_loadu_ps(b.as_ptr().add(i+24)));
        acc1 = _mm256_fmadd_ps(d3, d3, acc1);
        i += 32;
    }
    let mut acc = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        let d = _mm256_sub_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)));
        acc = _mm256_fmadd_ps(d, d, acc);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let sumss = _mm_add_ss(sums, shuf2);
    let mut sum = _mm_cvtss_f32(sumss);
    while i < n { let d = *a.get_unchecked(i) - *b.get_unchecked(i); sum += d * d; i += 1; }
    sum as f64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut i = 0;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    while i + 32 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i+8)), _mm256_loadu_ps(b.as_ptr().add(i+8)), acc1);
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i+16)), _mm256_loadu_ps(b.as_ptr().add(i+16)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i+24)), _mm256_loadu_ps(b.as_ptr().add(i+24)), acc1);
        i += 32;
    }
    let mut acc = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)), acc);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}
