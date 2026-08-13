pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), 128);
    
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        // Use AVX-512 for 128-dimensional vectors (128 floats = 512 bytes = 8 AVX-512 registers)
        unsafe {
            use std::arch::x86_64::*;
            let mut sum = _mm512_setzero_ps();
            
            // Process all 128 elements
            for i in (0..a.len()).step_by(16) {
                let va = _mm512_loadu_ps(a.as_ptr().add(i));
                let vb = _mm512_loadu_ps(b.as_ptr().add(i));
                let diff = _mm512_sub_ps(va, vb);
                let sq = _mm512_mul_ps(diff, diff);
                sum = _mm512_add_ps(sum, sq);
            }
            
            // Reduce sum across all 16 values in the 512-bit register
            let result = _mm512_reduce_add_ps(sum);
            result as f64
        }
    }
    
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        a.iter()
            .zip(b.iter())
            .map(|(&ai, &bi)| {
                let diff = ai - bi;
                diff * diff
            })
            .sum::<f32>()
            .into()
    }
}
