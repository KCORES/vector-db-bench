use std::arch::x86_64::*;

/// Compute L2 (Euclidean) distance between two vectors.
/// Returns the squared L2 distance (monotonic with actual L2, same ordering).
#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    unsafe { l2_sq_dist_ptr(a.as_ptr(), b.as_ptr()) as f64 }
}

/// Squared L2 distance between two 128-dim float32 vectors using AVX-512 + FMA.
/// Both pointers must be valid for reading 128 consecutive f32 values.
#[inline]
#[target_feature(enable = "avx512f,fma")]
pub unsafe fn l2_sq_dist_ptr(a: *const f32, b: *const f32) -> f32 {
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();

    // 128 floats = 4 groups of 32 (2 AVX-512 registers per group)
    for i in (0..128).step_by(32) {
        let d0 = _mm512_sub_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)));
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        let d1 = _mm512_sub_ps(_mm512_loadu_ps(a.add(i + 16)), _mm512_loadu_ps(b.add(i + 16)));
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);
    }

    _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1))
}
