use std::arch::x86_64::*;

/// AVX-512 L2 distance for 128-dimensional vectors
#[target_feature(enable = "avx512f")]
pub unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), 128);
    
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    
    // Process 16 floats at a time
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    let mut sum2 = _mm512_setzero_ps();
    let mut sum3 = _mm512_setzero_ps();
    
    let mut i = 0;
    while i < 128 {
        let a0 = _mm512_loadu_ps(a_ptr.add(i));
        let b0 = _mm512_loadu_ps(b_ptr.add(i));
        let diff0 = _mm512_sub_ps(a0, b0);
        sum0 = _mm512_fmadd_ps(diff0, diff0, sum0);
        
        let a1 = _mm512_loadu_ps(a_ptr.add(i + 16));
        let b1 = _mm512_loadu_ps(b_ptr.add(i + 16));
        let diff1 = _mm512_sub_ps(a1, b1);
        sum1 = _mm512_fmadd_ps(diff1, diff1, sum1);
        
        let a2 = _mm512_loadu_ps(a_ptr.add(i + 32));
        let b2 = _mm512_loadu_ps(b_ptr.add(i + 32));
        let diff2 = _mm512_sub_ps(a2, b2);
        sum2 = _mm512_fmadd_ps(diff2, diff2, sum2);
        
        let a3 = _mm512_loadu_ps(a_ptr.add(i + 48));
        let b3 = _mm512_loadu_ps(b_ptr.add(i + 48));
        let diff3 = _mm512_sub_ps(a3, b3);
        sum3 = _mm512_fmadd_ps(diff3, diff3, sum3);
        
        i += 64;
    }
    
    let sum01 = _mm512_add_ps(sum0, sum1);
    let sum23 = _mm512_add_ps(sum2, sum3);
    let total = _mm512_add_ps(sum01, sum23);
    
    let mut arr = [0.0f32; 16];
    _mm512_storeu_ps(arr.as_mut_ptr(), total);
    
    let result = arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7]
               + arr[8] + arr[9] + arr[10] + arr[11] + arr[12] + arr[13] + arr[14] + arr[15];
    
    result as f64
}

/// AVX2 L2 distance for 128-dimensional vectors
#[target_feature(enable = "avx2")]
pub unsafe fn l2_distance_avx2(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), 128);
    
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut sum2 = _mm256_setzero_ps();
    let mut sum3 = _mm256_setzero_ps();
    
    let mut i = 0;
    while i < 128 {
        let a0 = _mm256_loadu_ps(a_ptr.add(i));
        let b0 = _mm256_loadu_ps(b_ptr.add(i));
        let diff0 = _mm256_sub_ps(a0, b0);
        sum0 = _mm256_fmadd_ps(diff0, diff0, sum0);
        
        let a1 = _mm256_loadu_ps(a_ptr.add(i + 8));
        let b1 = _mm256_loadu_ps(b_ptr.add(i + 8));
        let diff1 = _mm256_sub_ps(a1, b1);
        sum1 = _mm256_fmadd_ps(diff1, diff1, sum1);
        
        let a2 = _mm256_loadu_ps(a_ptr.add(i + 16));
        let b2 = _mm256_loadu_ps(b_ptr.add(i + 16));
        let diff2 = _mm256_sub_ps(a2, b2);
        sum2 = _mm256_fmadd_ps(diff2, diff2, sum2);
        
        let a3 = _mm256_loadu_ps(a_ptr.add(i + 24));
        let b3 = _mm256_loadu_ps(b_ptr.add(i + 24));
        let diff3 = _mm256_sub_ps(a3, b3);
        sum3 = _mm256_fmadd_ps(diff3, diff3, sum3);
        
        i += 32;
    }
    
    let sum01 = _mm256_add_ps(sum0, sum1);
    let sum23 = _mm256_add_ps(sum2, sum3);
    let total = _mm256_add_ps(sum01, sum23);
    
    let mut arr = [0.0f32; 8];
    _mm256_storeu_ps(arr.as_mut_ptr(), total);
    
    let result = arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7];
    result as f64
}

#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    
    if is_x86_feature_detected!("avx512f") {
        return unsafe { l2_distance_avx512(a, b) };
    }
    
    if is_x86_feature_detected!("avx2") {
        return unsafe { l2_distance_avx2(a, b) };
    }
    
    // Scalar fallback
    let mut sum = 0.0f64;
    for i in 0..a.len() {
        let diff = a[i] - b[i];
        sum += (diff * diff) as f64;
    }
    sum
}
