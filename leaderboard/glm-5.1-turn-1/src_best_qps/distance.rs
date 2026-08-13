#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Compute squared L2 distance between two 128-dim vectors using AVX-512.
/// Both pointers must point to at least 128 f32 values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub unsafe fn l2_distance_sq_avx512(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i < 128 {
        let va0 = _mm512_loadu_ps(a.add(i));
        let vb0 = _mm512_loadu_ps(b.add(i));
        let d0 = _mm512_sub_ps(va0, vb0);
        sum0 = _mm512_fmadd_ps(d0, d0, sum0);

        let va1 = _mm512_loadu_ps(a.add(i + 16));
        let vb1 = _mm512_loadu_ps(b.add(i + 16));
        let d1 = _mm512_sub_ps(va1, vb1);
        sum1 = _mm512_fmadd_ps(d1, d1, sum1);

        i += 32;
    }
    sum0 = _mm512_add_ps(sum0, sum1);
    _mm512_reduce_add_ps(sum0)
}

/// Compute squared L2 distance between two 128-dim vectors.
pub fn l2_distance_sq(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);
    #[cfg(target_arch = "x86_64")]
    {
        unsafe { l2_distance_sq_avx512(a.as_ptr(), b.as_ptr()) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        a.iter().zip(b.iter()).map(|(&x, &y)| (x - y) * (x - y)).sum()
    }
}

/// Compute L2 distance between two vectors (public API).
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    (l2_distance_sq(a, b) as f64).sqrt()
}
