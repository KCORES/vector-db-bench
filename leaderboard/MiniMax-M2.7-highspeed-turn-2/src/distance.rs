use std::arch::x86_64::*;

const DIM: usize = 128;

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
    
    // Load b vector elements (query) once - used repeatedly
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
    
    let sq0 = _mm512_mul_ps(diff0, diff0);
    let sq1 = _mm512_mul_ps(diff1, diff1);
    let sq2 = _mm512_mul_ps(diff2, diff2);
    let sq3 = _mm512_mul_ps(diff3, diff3);
    
    // Process second 64 elements (next 4 vectors)
    let a4 = _mm512_loadu_ps(a.as_ptr().add(64));
    let a5 = _mm512_loadu_ps(a.as_ptr().add(80));
    let a6 = _mm512_loadu_ps(a.as_ptr().add(96));
    let a7 = _mm512_loadu_ps(a.as_ptr().add(112));
    
    let diff4 = _mm512_sub_ps(a4, b4);
    let diff5 = _mm512_sub_ps(a5, b5);
    let diff6 = _mm512_sub_ps(a6, b6);
    let diff7 = _mm512_sub_ps(a7, b7);
    
    let sq4 = _mm512_mul_ps(diff4, diff4);
    let sq5 = _mm512_mul_ps(diff5, diff5);
    let sq6 = _mm512_mul_ps(diff6, diff6);
    let sq7 = _mm512_mul_ps(diff7, diff7);
    
    // Sum all squared differences using tree reduction
    let sum01 = _mm512_add_ps(sq0, sq1);
    let sum23 = _mm512_add_ps(sq2, sq3);
    let sum45 = _mm512_add_ps(sq4, sq5);
    let sum67 = _mm512_add_ps(sq6, sq7);
    
    let sum0123 = _mm512_add_ps(sum01, sum23);
    let sum4567 = _mm512_add_ps(sum45, sum67);
    
    let total = _mm512_add_ps(sum0123, sum4567);
    
    // Use reduction to get sum of all lanes
    let mut arr = [0.0f32; 16];
    _mm512_storeu_ps(arr.as_mut_ptr(), total);
    let mut total_sum = 0.0f32;
    for j in 0..16 {
        total_sum += arr[j];
    }
    
    (total_sum as f64).sqrt()
}

/// Pre-compute squared lengths of vectors to speed up distance calculations
/// L2 distance squared: ||a - b||^2 = ||a||^2 + ||b||^2 - 2 * a.b
#[inline(always)]
pub fn l2_distance_with_precomputed(a: &[f32], a_sq_len: f32, b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);
    
    unsafe {
        l2_distance_avx512_with_precomputed(a, a_sq_len, b)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
unsafe fn l2_distance_avx512_with_precomputed(a: &[f32], a_sq_len: f32, b: &[f32]) -> f64 {
    // Compute dot product: a . b
    let b0 = _mm512_loadu_ps(b.as_ptr().add(0));
    let b1 = _mm512_loadu_ps(b.as_ptr().add(16));
    let b2 = _mm512_loadu_ps(b.as_ptr().add(32));
    let b3 = _mm512_loadu_ps(b.as_ptr().add(48));
    let b4 = _mm512_loadu_ps(b.as_ptr().add(64));
    let b5 = _mm512_loadu_ps(b.as_ptr().add(80));
    let b6 = _mm512_loadu_ps(b.as_ptr().add(96));
    let b7 = _mm512_loadu_ps(b.as_ptr().add(112));
    
    let a0 = _mm512_loadu_ps(a.as_ptr().add(0));
    let a1 = _mm512_loadu_ps(a.as_ptr().add(16));
    let a2 = _mm512_loadu_ps(a.as_ptr().add(32));
    let a3 = _mm512_loadu_ps(a.as_ptr().add(48));
    let a4 = _mm512_loadu_ps(a.as_ptr().add(64));
    let a5 = _mm512_loadu_ps(a.as_ptr().add(80));
    let a6 = _mm512_loadu_ps(a.as_ptr().add(96));
    let a7 = _mm512_loadu_ps(a.as_ptr().add(112));
    
    let prod0 = _mm512_mul_ps(a0, b0);
    let prod1 = _mm512_mul_ps(a1, b1);
    let prod2 = _mm512_mul_ps(a2, b2);
    let prod3 = _mm512_mul_ps(a3, b3);
    let prod4 = _mm512_mul_ps(a4, b4);
    let prod5 = _mm512_mul_ps(a5, b5);
    let prod6 = _mm512_mul_ps(a6, b6);
    let prod7 = _mm512_mul_ps(a7, b7);
    
    // Sum all products
    let sum01 = _mm512_add_ps(prod0, prod1);
    let sum23 = _mm512_add_ps(prod2, prod3);
    let sum45 = _mm512_add_ps(prod4, prod5);
    let sum67 = _mm512_add_ps(prod6, prod7);
    
    let sum0123 = _mm512_add_ps(sum01, sum23);
    let sum4567 = _mm512_add_ps(sum45, sum67);
    
    let dotprod = _mm512_add_ps(sum0123, sum4567);
    
    // Horizontal sum of dot product
    let mut arr = [0.0f32; 16];
    _mm512_storeu_ps(arr.as_mut_ptr(), dotprod);
    let mut dot = 0.0f32;
    for j in 0..16 {
        dot += arr[j];
    }
    
    // Compute ||a||^2 + ||b||^2 - 2 * a.b
    // But we have a_sq_len = ||a||^2, and we need ||b||^2
    // For simplicity, compute ||b||^2 as well
    let b_sq0 = _mm512_mul_ps(b0, b0);
    let b_sq1 = _mm512_mul_ps(b1, b1);
    let b_sq2 = _mm512_mul_ps(b2, b2);
    let b_sq3 = _mm512_mul_ps(b3, b3);
    let b_sq4 = _mm512_mul_ps(b4, b4);
    let b_sq5 = _mm512_mul_ps(b5, b5);
    let b_sq6 = _mm512_mul_ps(b6, b6);
    let b_sq7 = _mm512_mul_ps(b7, b7);
    
    let bs01 = _mm512_add_ps(b_sq0, b_sq1);
    let bs23 = _mm512_add_ps(b_sq2, b_sq3);
    let bs45 = _mm512_add_ps(b_sq4, b_sq5);
    let bs67 = _mm512_add_ps(b_sq6, b_sq7);
    
    let bs0123 = _mm512_add_ps(bs01, bs23);
    let bs4567 = _mm512_add_ps(bs45, bs67);
    
    let b_sq_len = _mm512_add_ps(bs0123, bs4567);
    
    let mut arr2 = [0.0f32; 16];
    _mm512_storeu_ps(arr2.as_mut_ptr(), b_sq_len);
    let mut b_sq = 0.0f32;
    for j in 0..16 {
        b_sq += arr2[j];
    }
    
    let dist_sq = a_sq_len + b_sq - 2.0 * dot;
    dist_sq.sqrt() as f64
}
