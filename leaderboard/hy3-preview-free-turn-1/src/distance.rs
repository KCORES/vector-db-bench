use std::arch::x86_64::*;

// AVX-512 implementation for 128-dimensional L2 distance
#[cfg(target_feature = "avx512f")]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    unsafe {
        let mut sum0 = _mm512_setzero_ps();
        let mut sum1 = _mm512_setzero_ps();
        
        // Process 32 elements at a time (4 iterations for 128 elements)
        for i in 0..4 {
            let offset = i * 32;
            let a_vec = _mm512_loadu_ps(a.as_ptr().add(offset));
            let b_vec = _mm512_loadu_ps(b.as_ptr().add(offset));
            let diff = _mm512_sub_ps(a_vec, b_vec);
            let squared = _mm512_mul_ps(diff, diff);
            
            if i % 2 == 0 {
                sum0 = _mm512_add_ps(sum0, squared);
            } else {
                sum1 = _mm512_add_ps(sum1, squared);
            }
        }
        
        // Combine sums
        let sum = _mm512_add_ps(sum0, sum1);
        
        // Horizontal sum using _mm512_reduce_add_ps
        let result = _mm512_reduce_add_ps(sum);
        (result as f64).sqrt()
    }
}

// Fallback implementation without AVX-512
#[cfg(not(target_feature = "avx512f"))]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for i in 0..a.len() {
        let diff = a[i] as f64 - b[i] as f64;
        sum += diff * diff;
    }
    sum.sqrt()
}
