use std::arch::x86_64::*;

#[target_feature(enable = "avx512f", enable = "avx512bw")]
pub unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let len = a.len();
    debug_assert!(len == 128);
    
    let a_ptr = a.as_ptr() as *const i8;
    let b_ptr = b.as_ptr() as *const i8;
    
    // Process 16 floats at a time (AVX-512)
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    let mut sum2 = _mm512_setzero_ps();
    let mut sum3 = _mm512_setzero_ps();
    
    let mut i = 0;
    while i + 64 <= len {
        // Prefetch ahead
        _mm_prefetch::<_MM_HINT_T0>(a_ptr.add((i + 64) * 4));
        _mm_prefetch::<_MM_HINT_T0>(b_ptr.add((i + 64) * 4));
        
        let a0 = _mm512_loadu_ps(a.as_ptr().add(i));
        let b0 = _mm512_loadu_ps(b.as_ptr().add(i));
        let diff0 = _mm512_sub_ps(a0, b0);
        sum0 = _mm512_fmadd_ps(diff0, diff0, sum0);
        
        let a1 = _mm512_loadu_ps(a.as_ptr().add(i + 16));
        let b1 = _mm512_loadu_ps(b.as_ptr().add(i + 16));
        let diff1 = _mm512_sub_ps(a1, b1);
        sum1 = _mm512_fmadd_ps(diff1, diff1, sum1);
        
        let a2 = _mm512_loadu_ps(a.as_ptr().add(i + 32));
        let b2 = _mm512_loadu_ps(b.as_ptr().add(i + 32));
        let diff2 = _mm512_sub_ps(a2, b2);
        sum2 = _mm512_fmadd_ps(diff2, diff2, sum2);
        
        let a3 = _mm512_loadu_ps(a.as_ptr().add(i + 48));
        let b3 = _mm512_loadu_ps(b.as_ptr().add(i + 48));
        let diff3 = _mm512_sub_ps(a3, b3);
        sum3 = _mm512_fmadd_ps(diff3, diff3, sum3);
        
        i += 64;
    }
    
    // Combine sums
    let sum01 = _mm512_add_ps(sum0, sum1);
    let sum23 = _mm512_add_ps(sum2, sum3);
    let total = _mm512_add_ps(sum01, sum23);
    
    // Horizontal sum using reduce
    let mut arr = [0.0f32; 16];
    _mm512_storeu_ps(arr.as_mut_ptr(), total);
    let result: f32 = arr.iter().sum();
    
    result as f64
}

#[target_feature(enable = "avx2")]
pub unsafe fn l2_distance_avx2(a: &[f32], b: &[f32]) -> f64 {
    let len = a.len();
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    
    let mut sum = _mm256_setzero_ps();
    
    let mut i = 0;
    while i + 8 <= len {
        let a_vec = _mm256_loadu_ps(a_ptr.add(i));
        let b_vec = _mm256_loadu_ps(b_ptr.add(i));
        let diff = _mm256_sub_ps(a_vec, b_vec);
        let sq = _mm256_mul_ps(diff, diff);
        sum = _mm256_add_ps(sum, sq);
        i += 8;
    }
    
    // Horizontal sum of 8 floats
    let mut arr = [0.0f32; 8];
    _mm256_storeu_ps(arr.as_mut_ptr(), sum);
    let mut result: f32 = arr.iter().sum();
    
    // Handle remaining elements
    while i < len {
        let diff = a[i] - b[i];
        result += diff * diff;
        i += 1;
    }
    
    result as f64
}

#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    
    if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
        unsafe { l2_distance_avx512(a, b) }
    } else if is_x86_feature_detected!("avx2") {
        unsafe { l2_distance_avx2(a, b) }
    } else {
        // Scalar fallback
        let mut sum = 0.0f32;
        for i in 0..a.len() {
            let diff = a[i] - b[i];
            sum += diff * diff;
        }
        sum as f64
    }
}
