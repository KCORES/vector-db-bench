use std::arch::x86_64::*;

#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    let mut sum2 = _mm512_setzero_ps();
    let mut sum3 = _mm512_setzero_ps();
    
    // Process 64 floats at a time (4 x 512-bit registers = 64 floats)
    // 128 dims = 2 iterations of 64
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    
    // First 64 floats
    for i in (0..64).step_by(16) {
        let va = _mm512_loadu_ps(a_ptr.add(i));
        let vb = _mm512_loadu_ps(b_ptr.add(i));
        let diff = _mm512_sub_ps(va, vb);
        sum0 = _mm512_fmadd_ps(diff, diff, sum0);
    }
    
    // Second 64 floats  
    for i in (64..128).step_by(16) {
        let va = _mm512_loadu_ps(a_ptr.add(i));
        let vb = _mm512_loadu_ps(b_ptr.add(i));
        let diff = _mm512_sub_ps(va, vb);
        sum1 = _mm512_fmadd_ps(diff, diff, sum1);
    }
    
    let total = _mm512_add_ps(_mm512_add_ps(sum0, sum1), _mm512_add_ps(sum2, sum3));
    _mm512_reduce_add_ps(total) as f64
}

#[target_feature(enable = "avx2")]
unsafe fn l2_distance_avx2(a: &[f32], b: &[f32]) -> f64 {
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut sum2 = _mm256_setzero_ps();
    let mut sum3 = _mm256_setzero_ps();
    
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    
    // Process 32 floats at a time (4 x 256-bit registers)
    // 128 dims = 4 iterations
    for i in (0..128).step_by(32) {
        let va0 = _mm256_loadu_ps(a_ptr.add(i));
        let vb0 = _mm256_loadu_ps(b_ptr.add(i));
        let diff0 = _mm256_sub_ps(va0, vb0);
        sum0 = _mm256_fmadd_ps(diff0, diff0, sum0);
        
        let va1 = _mm256_loadu_ps(a_ptr.add(i + 8));
        let vb1 = _mm256_loadu_ps(b_ptr.add(i + 8));
        let diff1 = _mm256_sub_ps(va1, vb1);
        sum1 = _mm256_fmadd_ps(diff1, diff1, sum1);
        
        let va2 = _mm256_loadu_ps(a_ptr.add(i + 16));
        let vb2 = _mm256_loadu_ps(b_ptr.add(i + 16));
        let diff2 = _mm256_sub_ps(va2, vb2);
        sum2 = _mm256_fmadd_ps(diff2, diff2, sum2);
        
        let va3 = _mm256_loadu_ps(a_ptr.add(i + 24));
        let vb3 = _mm256_loadu_ps(b_ptr.add(i + 24));
        let diff3 = _mm256_sub_ps(va3, vb3);
        sum3 = _mm256_fmadd_ps(diff3, diff3, sum3);
    }
    
    let total = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
    // Horizontal sum
    let lo = _mm256_castps256_ps128(total);
    let hi = _mm256_extractf128_ps(total, 1);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let final_sum = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(final_sum) as f64
}

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    // Check if we can use AVX-512
    if is_x86_feature_detected!("avx512f") {
        unsafe { l2_distance_avx512(a, b) }
    } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe { l2_distance_avx2(a, b) }
    } else {
        // Fallback scalar implementation
        a.iter().zip(b.iter())
            .map(|(x, y)| {
                let diff = *x - *y;
                (diff * diff) as f64
            })
            .sum()
    }
}
