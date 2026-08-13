#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    use std::arch::x86_64::*;
    
    let len = a.len();
    let mut sum = 0.0_f64;
    
    // Process 16 floats at a time using AVX-512
    let mut i = 0;
    while i + 16 <= len {
        let va = unsafe { _mm512_loadu_ps(a.as_ptr().add(i)) };
        let vb = unsafe { _mm512_loadu_ps(b.as_ptr().add(i)) };
        let diff = unsafe { _mm512_sub_ps(va, vb) };
        let sq = unsafe { _mm512_mul_ps(diff, diff) };
        
        // Horizontal add - sum all 16 lanes
        let hsum = unsafe {
            // Split into two 256-bit halves
            let lo = _mm512_extractf32x8_ps(sq, 0);
            let hi = _mm512_extractf32x8_ps(sq, 1);
            // Add corresponding elements
            let added = _mm256_add_ps(lo, hi);
            // Horizontal add pairs
            let h1 = _mm256_hadd_ps(added, added);
            // Shuffle and add again
            let h2 = _mm256_hadd_ps(h1, h1);
            // Extract low 2 elements and add
            let lo_val = _mm256_cvtss_f32(h2);
            let hi_val = _mm256_cvtss_f32(_mm256_permute_ps(h2, 1));
            lo_val + hi_val
        };
        
        sum += hsum as f64;
        i += 16;
    }
    
    // Handle remaining elements with scalar
    while i < len {
        let diff = (a[i] - b[i]) as f64;
        sum += diff * diff;
        i += 1;
    }
    
    sum.sqrt()
}

#[cfg(not(target_arch = "x86_64"))]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0_f64;
    for i in 0..a.len() {
        let diff = (a[i] - b[i]) as f64;
        sum += diff * diff;
    }
    sum.sqrt()
}
