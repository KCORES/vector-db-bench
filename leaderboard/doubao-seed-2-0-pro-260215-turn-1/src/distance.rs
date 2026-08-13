#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Compute L2 distance between two 128-dim vectors using AVX-512
/// Unsafe: requires AVX-512F support (guaranteed by target hardware environment)
#[target_feature(enable = "avx512f")]
pub unsafe fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let mut sum = _mm512_setzero_ps();
    for i in 0..8 {
        let a_vec = _mm512_loadu_ps(a_ptr.add(i * 16));
        let b_vec = _mm512_loadu_ps(b_ptr.add(i * 16));
        let diff = _mm512_sub_ps(a_vec, b_vec);
        sum = _mm512_add_ps(sum, _mm512_mul_ps(diff, diff));
    }
    let sum_sq = _mm512_reduce_add_ps(sum);
    sum_sq.sqrt() as f64
}

/// Compute dot product of two 128-dim vectors using AVX-512
/// Unsafe: requires AVX-512F support (guaranteed by target hardware environment)
#[target_feature(enable = "avx512f")]
pub unsafe fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let mut sum = _mm512_setzero_ps();
    for i in 0..8 {
        let a_vec = _mm512_loadu_ps(a_ptr.add(i * 16));
        let b_vec = _mm512_loadu_ps(b_ptr.add(i * 16));
        sum = _mm512_add_ps(sum, _mm512_mul_ps(a_vec, b_vec));
    }
    _mm512_reduce_add_ps(sum)
}

/// Compute squared L2 norm of a vector using AVX-512
/// Unsafe: requires AVX-512F support (guaranteed by target hardware environment)
#[target_feature(enable = "avx512f")]
pub unsafe fn squared_norm(a: &[f32]) -> f32 {
    dot_product(a, a)
}
