/// Compute L2 SQUARED distance between two 128-dimensional float32 vectors.
/// Uses AVX-512 SIMD for maximum throughput.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn l2_sq_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    use std::arch::x86_64::*;

    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);

    let mut acc = _mm512_setzero_ps();

    for i in 0..8 {
        let va = _mm512_loadu_ps(a.as_ptr().add(i * 16));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i * 16));
        let diff = _mm512_sub_ps(va, vb);
        let sq = _mm512_mul_ps(diff, diff);
        acc = _mm512_add_ps(acc, sq);
    }

    _mm512_reduce_add_ps(acc) as f64
}

/// Compute multiple L2 squared distances at once using AVX-512.
/// Processes `count` vectors from `data` (each of `dim` dimensions) against `query`.
/// Results are written to `out_distances`.
/// This is more efficient than calling l2_sq_distance individually because
/// the query vector stays in registers.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn l2_sq_distance_batch_avx512(
    query: &[f32],
    data: &[f32],
    dim: usize,
    count: usize,
    out_distances: &mut [f64],
) {
    use std::arch::x86_64::*;

    debug_assert_eq!(query.len(), dim);
    debug_assert_eq!(data.len(), count * dim);
    debug_assert_eq!(out_distances.len(), count);
    debug_assert_eq!(dim, 128);

    for i in 0..count {
        let base = data.as_ptr().add(i * dim);
        let mut acc = _mm512_setzero_ps();

        for j in 0..8 {
            let va = _mm512_loadu_ps(query.as_ptr().add(j * 16));
            let vb = _mm512_loadu_ps(base.add(j * 16));
            let diff = _mm512_sub_ps(va, vb);
            let sq = _mm512_mul_ps(diff, diff);
            acc = _mm512_add_ps(acc, sq);
        }

        out_distances[i] = _mm512_reduce_add_ps(acc) as f64;
    }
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

/// Compute L2 (Euclidean) distance between two 128-dimensional float32 vectors.
#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_sq_distance(a, b).sqrt()
}
