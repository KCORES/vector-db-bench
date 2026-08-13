use std::arch::x86_64::*;

/// Calculate L2 (Euclidean) distance between two 128-dimensional vectors using AVX-512
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "Vectors must have the same length");
    assert_eq!(a.len(), 128, "Vectors must be 128-dimensional");
    
    unsafe {
        // Use AVX-512 to process 16 floats at a time
        let mut sum_vec = _mm512_setzero_ps();
        
        for i in (0..128).step_by(16) {
            let va = _mm512_loadu_ps(a.as_ptr().add(i));
            let vb = _mm512_loadu_ps(b.as_ptr().add(i));
            let diff = _mm512_sub_ps(va, vb);
            let sq = _mm512_mul_ps(diff, diff);
            sum_vec = _mm512_add_ps(sum_vec, sq);
        }
        
        // Horizontal sum of all 16 lanes
        let result = _mm512_reduce_add_ps(sum_vec);
        (result as f64).sqrt()
    }
}