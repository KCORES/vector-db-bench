use std::arch::x86_64::*;

#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    
    let len = a.len();
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    
    let mut i = 0;
    
    // Process 16 floats at a time with AVX-512 (512 bits = 16 f32s)
    #[cfg(target_feature = "avx512f")]
    if is_x86_feature_detected!("avx512f") && len >= 16 {
        let mut acc0 = _mm512_setzero();
        let mut acc1 = _mm512_setzero();
        let mut acc2 = _mm512_setzero();
        let mut acc3 = _mm512_setzero();
        
        let limit = len - (len % 64);
        
        while i < limit {
            // Unroll 4x for better ILP
            let a0 = _mm512_loadu_ps(a.as_ptr().add(i));
            let b0 = _mm512_loadu_ps(b.as_ptr().add(i));
            let diff0 = _mm512_sub_ps(a0, b0);
            acc0 = _mm512.fmadd_ps(diff0, diff0, acc0);
            
            let a1 = _mm512_loadu_ps(a.as_ptr().add(i + 16));
            let b1 = _mm512_loadu_ps(b.as_ptr().add(i + 16));
            let diff1 = _mm512_sub_ps(a1, b1);
            acc1 = _mm512.fmadd_ps(diff1, diff1, acc1);
            
            let a2 = _mm512_loadu_ps(a.as_ptr().add(i + 32));
            let b2 = _mm512_loadu_ps(b.as_ptr().add(i + 32));
            let diff2 = _mm512_sub_ps(a2, b2);
            acc2 = _mm512.fmadd_ps(diff2, diff2, acc2);
            
            let a3 = _mm512_loadu_ps(a.as_ptr().add(i + 48));
            let b3 = _mm512_loadu_ps(b.as_ptr().add(i + 48));
            let diff3 = _mm512_sub_ps(a3, b3);
            acc3 = _mm512.fmadd_ps(diff3, diff3, acc3);
            
            i += 64;
        }
        
        // Process remaining 16-float blocks
        while i + 16 <= len {
            let a0 = _mm512_loadu_ps(a.as_ptr().add(i));
            let b0 = _mm512_loadu_ps(b.as_ptr().add(i));
            let diff0 = _mm512_sub_ps(a0, b0);
            acc0 = _mm512.fmadd_ps(diff0, diff0, acc0);
            i += 16;
        }
        
        // Combine accumulators
        acc0 = _mm512_add_ps(acc0, acc1);
        acc2 = _mm512_add_ps(acc2, acc3);
        acc0 = _mm512_add_ps(acc0, acc2);
        
        // Horizontal sum using pairwise additions
        let mut arr: [f32; 16] = [0.0; 16];
        _mm512_storeu_ps(arr.as_mut_ptr(), acc0);
        sum0 = arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7];
        sum1 = arr[8] + arr[9] + arr[10] + arr[11] + arr[12] + arr[13] + arr[14] + arr[15];
        
        // Handle remaining elements
        while i < len {
            let diff = a[i] - b[i];
            sum0 += diff * diff;
            i += 1;
        }
        
        return ((sum0 + sum1) as f64).sqrt();
    }
    
    // AVX2 fallback
    #[cfg(target_feature = "avx")]
    if is_x86_feature_detected!("avx") && len >= 8 {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        
        let limit = len - (len % 32);
        
        while i < limit {
            let a0 = _mm256_loadu_ps(a.as_ptr().add(i));
            let b0 = _mm256_loadu_ps(b.as_ptr().add(i));
            let diff0 = _mm256_sub_ps(a0, b0);
            acc0 = _mm256.fmadd_ps(diff0, diff0, acc0);
            
            let a1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
            let b1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
            let diff1 = _mm256_sub_ps(a1, b1);
            acc1 = _mm256.fmadd_ps(diff1, diff1, acc1);
            
            let a2 = _mm256_loadu_ps(a.as_ptr().add(i + 16));
            let b2 = _mm256_loadu_ps(b.as_ptr().add(i + 16));
            let diff2 = _mm256_sub_ps(a2, b2);
            acc2 = _mm256.fmadd_ps(diff2, diff2, acc2);
            
            let a3 = _mm256_loadu_ps(a.as_ptr().add(i + 24));
            let b3 = _mm256_loadu_ps(b.as_ptr().add(i + 24));
            let diff3 = _mm256_sub_ps(a3, b3);
            acc3 = _mm256.fmadd_ps(diff3, diff3, acc3);
            
            i += 32;
        }
        
        while i + 8 <= len {
            let a0 = _mm256_loadu_ps(a.as_ptr().add(i));
            let b0 = _mm256_loadu_ps(b.as_ptr().add(i));
            let diff0 = _mm256_sub_ps(a0, b0);
            acc0 = _mm256.fmadd_ps(diff0, diff0, acc0);
            i += 8;
        }
        
        acc0 = _mm256_add_ps(acc0, acc1);
        acc2 = _mm256_add_ps(acc2, acc3);
        acc0 = _mm256_add_ps(acc0, acc2);
        
        let mut arr: [f32; 8] = [0.0; 8];
        _mm256_storeu_ps(arr.as_mut_ptr(), acc0);
        sum0 = arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7];
        
        while i < len {
            let diff = a[i] - b[i];
            sum0 += diff * diff;
            i += 1;
        }
        
        return (sum0 as f64).sqrt();
    }
    
    // Pure scalar fallback
    while i < len {
        let diff = a[i] - b[i];
        sum0 += diff * diff;
        i += 1;
    }
    
    (sum0 as f64).sqrt()
}
