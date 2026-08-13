use std::arch::x86_64::*;

/// Compute L2 (Euclidean) distance between two 128-dimensional vectors
#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);
    
    unsafe {
        l2_distance_avx512(a, b)
    }
}

/// Compute L2 distance when a is stored flat (no stride check needed)
#[inline(always)]
pub fn l2_distance_flat(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);
    
    unsafe {
        l2_distance_avx512(a, b)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    // 128 floats = exactly 8 AVX-512 registers (8 * 16 = 128)
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    let mut sum2 = _mm512_setzero_ps();
    let mut sum3 = _mm512_setzero_ps();
    
    // Unrolled and pipelined computation for 128 elements
    // Load b vector elements (query) - used repeatedly
    let b0 = _mm512_loadu_ps(b.as_ptr().add(0));
    let b1 = _mm512_loadu_ps(b.as_ptr().add(16));
    let b2 = _mm512_loadu_ps(b.as_ptr().add(32));
    let b3 = _mm512_loadu_ps(b.as_ptr().add(48));
    let b4 = _mm512_loadu_ps(b.as_ptr().add(64));
    let b5 = _mm512_loadu_ps(b.as_ptr().add(80));
    let b6 = _mm512_loadu_ps(b.as_ptr().add(96));
    let b7 = _mm512_loadu_ps(b.as_ptr().add(112));
    
    // Process first 64 elements (4 vectors of 16 floats each)
    let a0 = _mm512_loadu_ps(a.as_ptr().add(0));
    let a1 = _mm512_loadu_ps(a.as_ptr().add(16));
    let a2 = _mm512_loadu_ps(a.as_ptr().add(32));
    let a3 = _mm512_loadu_ps(a.as_ptr().add(48));
    
    let diff0 = _mm512_sub_ps(a0, b0);
    let diff1 = _mm512_sub_ps(a1, b1);
    let diff2 = _mm512_sub_ps(a2, b2);
    let diff3 = _mm512_sub_ps(a3, b3);
    
    sum0 = _mm512_add_ps(sum0, _mm512_mul_ps(diff0, diff0));
    sum1 = _mm512_add_ps(sum1, _mm512_mul_ps(diff1, diff1));
    sum2 = _mm512_add_ps(sum2, _mm512_mul_ps(diff2, diff2));
    sum3 = _mm512_add_ps(sum3, _mm512_mul_ps(diff3, diff3));
    
    // Process second 64 elements (next 4 vectors)
    let a4 = _mm512_loadu_ps(a.as_ptr().add(64));
    let a5 = _mm512_loadu_ps(a.as_ptr().add(80));
    let a6 = _mm512_loadu_ps(a.as_ptr().add(96));
    let a7 = _mm512_loadu_ps(a.as_ptr().add(112));
    
    let diff4 = _mm512_sub_ps(a4, b4);
    let diff5 = _mm512_sub_ps(a5, b5);
    let diff6 = _mm512_sub_ps(a6, b6);
    let diff7 = _mm512_sub_ps(a7, b7);
    
    sum0 = _mm512_add_ps(sum0, _mm512_mul_ps(diff4, diff4));
    sum1 = _mm512_add_ps(sum1, _mm512_mul_ps(diff5, diff5));
    sum2 = _mm512_add_ps(sum2, _mm512_mul_ps(diff6, diff6));
    sum3 = _mm512_add_ps(sum3, _mm512_mul_ps(diff7, diff7));
    
    // Horizontal sum of all accumulators
    let mut final_sum = sum0;
    final_sum = _mm512_add_ps(final_sum, sum1);
    final_sum = _mm512_add_ps(final_sum, sum2);
    final_sum = _mm512_add_ps(final_sum, sum3);
    
    // Sum all lanes of the vector
    let mut arr = [0.0f32; 16];
    _mm512_storeu_ps(arr.as_mut_ptr(), final_sum);
    let mut total_sum = 0.0f32;
    for j in 0..16 {
        total_sum += arr[j];
    }
    
    (total_sum as f64).sqrt()
}
