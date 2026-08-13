/// Compute L2 SQUARED distance between two 128-dimensional float32 vectors.
/// Uses AVX-512 SIMD for maximum throughput.
/// Returns squared distance (no sqrt) - faster for comparison purposes.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn l2_sq_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    use std::arch::x86_64::*;

    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);

    let mut acc = _mm512_setzero_ps();

    // 8 iterations of 16 floats = 128 floats
    for i in 0..8 {
        let va = _mm512_loadu_ps(a.as_ptr().add(i * 16));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i * 16));
        let diff = _mm512_sub_ps(va, vb);
        let sq = _mm512_mul_ps(diff, diff);
        acc = _mm512_add_ps(acc, sq);
    }

    // Use _mm512_reduce_add_ps for efficient horizontal sum
    _mm512_reduce_add_ps(acc) as f64
}

/// Scalar fallback
#[inline]
fn l2_sq_distance_scalar(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum: f64 = 0.0;
    for i in 0..a.len() {
        let diff = (a[i] - b[i]) as f64;
        sum += diff * diff;
    }
    sum
}

/// Compute L2 (Euclidean) distance between two 128-dimensional float32 vectors.
#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(target_feature = "avx512f")]
    {
        unsafe { l2_sq_distance_avx512(a, b).sqrt() }
    }
    #[cfg(not(target_feature = "avx512f"))]
    {
        if is_x86_feature_detected!("avx512f") {
            unsafe { l2_sq_distance_avx512(a, b).sqrt() }
        } else {
            l2_sq_distance_scalar(a, b).sqrt()
        }
    }
}

/// Compute L2 SQUARED distance (public API) - no sqrt, faster for comparisons.
#[inline]
pub fn l2_sq_distance(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(target_feature = "avx512f")]
    {
        unsafe { l2_sq_distance_avx512(a, b) }
    }
    #[cfg(not(target_feature = "avx512f"))]
    {
        if is_x86_feature_detected!("avx512f") {
            unsafe { l2_sq_distance_avx512(a, b) }
        } else {
            l2_sq_distance_scalar(a, b)
        }
    }
}
