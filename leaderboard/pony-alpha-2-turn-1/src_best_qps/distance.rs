#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Compute squared L2 distance between two 128-dimensional vectors using AVX-512 SIMD.
#[inline]
pub fn l2_distance_squared(a: &[f32], b: &[f32]) -> f32 {
    debug_assert!(a.len() >= 128);
    debug_assert!(b.len() >= 128);

    #[cfg(target_arch = "x86_64")]
    {
        // Safety: we know the target CPU supports AVX-512 (Cascade Lake).
        // The #[target_feature] on l2_sq_avx512 ensures AVX-512 instructions
        // are used, and this unsafe block acknowledges the feature requirement.
        return unsafe { l2_sq_avx512(a.as_ptr(), b.as_ptr()) };
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut sum = 0.0f32;
        for i in 0..128 {
            let d = a[i] - b[i];
            sum += d * d;
        }
        sum
    }
}

/// Compute L2 (Euclidean) distance between two vectors.
#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    (l2_distance_squared(a, b) as f64).sqrt()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn l2_sq_avx512(a: *const f32, b: *const f32) -> f32 {
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();

    // Process 128 floats = 8 x 16-wide AVX-512 registers
    // Unroll 2 iterations at a time for better pipelining
    for i in 0..4 {
        let a_ptr = a.add(i * 32);
        let b_ptr = b.add(i * 32);

        let a0 = _mm512_loadu_ps(a_ptr);
        let b0 = _mm512_loadu_ps(b_ptr);
        let diff0 = _mm512_sub_ps(a0, b0);
        sum0 = _mm512_fmadd_ps(diff0, diff0, sum0);

        let a1 = _mm512_loadu_ps(a_ptr.add(16));
        let b1 = _mm512_loadu_ps(b_ptr.add(16));
        let diff1 = _mm512_sub_ps(a1, b1);
        sum1 = _mm512_fmadd_ps(diff1, diff1, sum1);
    }

    let sum = _mm512_add_ps(sum0, sum1);

    // Horizontal reduction
    _mm512_reduce_add_ps(sum)
}
