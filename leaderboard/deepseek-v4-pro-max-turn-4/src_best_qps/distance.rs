use std::arch::x86_64::*;

/// Compute squared L2 distance between two 128-element f32 slices using AVX-512.
/// This processes 16 floats at a time, requiring only 8 iterations for 128 dims.
#[inline]
pub fn l2_distance_squared(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);

    unsafe {
        // Sum of squared differences across all 16-lane accumulators
        let mut sum = _mm512_setzero_ps();

        // Process 16 floats at a time (512 bits / 32 bits = 16)
        for i in (0..128).step_by(16) {
            let va = _mm512_loadu_ps(a.as_ptr().add(i));
            let vb = _mm512_loadu_ps(b.as_ptr().add(i));
            let diff = _mm512_sub_ps(va, vb);
            sum = _mm512_fmadd_ps(diff, diff, sum);
        }

        // Horizontal sum of all 16 lanes
        let sum = _mm512_reduce_add_ps(sum) as f64;
        sum
    }
}

/// Compute L2 (Euclidean) distance between two float32 slices.
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_distance_squared(a, b).sqrt()
}
