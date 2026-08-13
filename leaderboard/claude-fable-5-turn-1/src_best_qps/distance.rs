#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Public API: true L2 (Euclidean) distance as f64.
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    (l2_sq(a, b) as f64).sqrt()
}

/// Squared L2 distance (f32). Order-preserving vs. true L2.
#[inline]
pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if a.len() == 128 && is_x86_feature_detected!("avx512f") {
            return unsafe { l2_sq_128_avx512(a.as_ptr(), b.as_ptr()) };
        }
        if is_x86_feature_detected!("avx512f") {
            return unsafe { l2_sq_avx512(a, b) };
        }
    }
    l2_sq_scalar(a, b)
}

/// Dot product of two 128-dim vectors, AVX-512.
/// Safety: both pointers must reference at least 128 f32s; requires avx512f.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn dot128_avx512(a: *const f32, b: *const f32) -> f32 {
    let mut acc0 = _mm512_mul_ps(_mm512_loadu_ps(a), _mm512_loadu_ps(b));
    let mut acc1 = _mm512_mul_ps(_mm512_loadu_ps(a.add(16)), _mm512_loadu_ps(b.add(16)));
    let mut acc2 = _mm512_mul_ps(_mm512_loadu_ps(a.add(32)), _mm512_loadu_ps(b.add(32)));
    let mut acc3 = _mm512_mul_ps(_mm512_loadu_ps(a.add(48)), _mm512_loadu_ps(b.add(48)));
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(64)), _mm512_loadu_ps(b.add(64)), acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(80)), _mm512_loadu_ps(b.add(80)), acc1);
    acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(96)), _mm512_loadu_ps(b.add(96)), acc2);
    acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(112)), _mm512_loadu_ps(b.add(112)), acc3);
    let s01 = _mm512_add_ps(acc0, acc1);
    let s23 = _mm512_add_ps(acc2, acc3);
    _mm512_reduce_add_ps(_mm512_add_ps(s01, s23))
}

#[inline]
pub fn dot128(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return unsafe { dot128_avx512(a.as_ptr(), b.as_ptr()) };
        }
    }
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Fully unrolled 128-dim squared L2, AVX-512.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn l2_sq_128_avx512(a: *const f32, b: *const f32) -> f32 {
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();

    let d0 = _mm512_sub_ps(_mm512_loadu_ps(a), _mm512_loadu_ps(b));
    acc0 = _mm512_fmadd_ps(d0, d0, acc0);
    let d1 = _mm512_sub_ps(_mm512_loadu_ps(a.add(16)), _mm512_loadu_ps(b.add(16)));
    acc1 = _mm512_fmadd_ps(d1, d1, acc1);
    let d2 = _mm512_sub_ps(_mm512_loadu_ps(a.add(32)), _mm512_loadu_ps(b.add(32)));
    acc2 = _mm512_fmadd_ps(d2, d2, acc2);
    let d3 = _mm512_sub_ps(_mm512_loadu_ps(a.add(48)), _mm512_loadu_ps(b.add(48)));
    acc3 = _mm512_fmadd_ps(d3, d3, acc3);
    let d4 = _mm512_sub_ps(_mm512_loadu_ps(a.add(64)), _mm512_loadu_ps(b.add(64)));
    acc0 = _mm512_fmadd_ps(d4, d4, acc0);
    let d5 = _mm512_sub_ps(_mm512_loadu_ps(a.add(80)), _mm512_loadu_ps(b.add(80)));
    acc1 = _mm512_fmadd_ps(d5, d5, acc1);
    let d6 = _mm512_sub_ps(_mm512_loadu_ps(a.add(96)), _mm512_loadu_ps(b.add(96)));
    acc2 = _mm512_fmadd_ps(d6, d6, acc2);
    let d7 = _mm512_sub_ps(_mm512_loadu_ps(a.add(112)), _mm512_loadu_ps(b.add(112)));
    acc3 = _mm512_fmadd_ps(d7, d7, acc3);

    let s01 = _mm512_add_ps(acc0, acc1);
    let s23 = _mm512_add_ps(acc2, acc3);
    _mm512_reduce_add_ps(_mm512_add_ps(s01, s23))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_sq_avx512(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let d = _mm512_sub_ps(_mm512_loadu_ps(pa.add(i)), _mm512_loadu_ps(pb.add(i)));
        acc = _mm512_fmadd_ps(d, d, acc);
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(acc);
    while i < n {
        let d = *pa.add(i) - *pb.add(i);
        sum += d * d;
        i += 1;
    }
    sum
}

#[inline]
fn l2_sq_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum()
}
