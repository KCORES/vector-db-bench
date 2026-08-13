#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Compute the L2 (Euclidean) squared distance between two 128-dimensional f32 vectors.
/// Returns the squared distance as f64.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let mut acc = _mm512_setzero_ps();
    for i in 0..8 {
        let va = _mm512_loadu_ps(a_ptr.add(i * 16));
        let vb = _mm512_loadu_ps(b_ptr.add(i * 16));
        let diff = _mm512_sub_ps(va, vb);
        acc = _mm512_fmadd_ps(diff, diff, acc);
    }
    _mm512_reduce_add_ps(acc) as f64
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    if is_x86_feature_detected!("avx512f") {
        unsafe { l2_distance_avx512(a, b) }
    } else {
        l2_distance_scalar(a, b)
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_distance_scalar(a, b)
}

#[inline(always)]
pub fn l2_distance_scalar(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        sum += (d as f64) * (d as f64);
    }
    sum
}
