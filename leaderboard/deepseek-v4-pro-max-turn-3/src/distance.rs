#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Scalar fallback for L2 distance
#[inline(never)]
pub fn l2_distance_scalar(a: &[f32], b: &[f32]) -> f64 {
    let mut sum: f32 = 0.0;
    for i in 0..a.len() {
        let diff = a[i] - b[i];
        sum += diff * diff;
    }
    sum as f64
}

/// Standard AVX-512 L2 distance for two 128-dim f32 vectors (row-major)
#[cfg(target_arch = "x86_64")]
#[inline]
pub unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = _mm512_setzero_ps();
    let ptr_a = a.as_ptr();
    let ptr_b = b.as_ptr();
    // Process 16 f32 at a time (8 iterations for 128 dims)
    let mut i = 0;
    while i + 16 <= a.len() {
        let va = _mm512_loadu_ps(ptr_a.add(i));
        let vb = _mm512_loadu_ps(ptr_b.add(i));
        let diff = _mm512_sub_ps(va, vb);
        sum = _mm512_fmadd_ps(diff, diff, sum);
        i += 16;
    }
    let result: f32 = _mm512_reduce_add_ps(sum);
    // Handle any remaining elements (shouldn't happen for 128)
    let mut extra: f32 = 0.0;
    while i < a.len() {
        let diff = a[i] - b[i];
        extra += diff * diff;
        i += 1;
    }
    (result + extra) as f64
}

/// Public L2 distance function
#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        l2_distance_avx512(a, b)
    }
    #[cfg(not(target_arch = "x86_64"))]
    l2_distance_scalar(a, b)
}
