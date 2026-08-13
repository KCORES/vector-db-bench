#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return unsafe { l2_distance_avx512(a, b) };
        }
    }

    // Scalar fallback
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f32>()
        .sqrt() as f64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let mut sum = _mm512_setzero_ps();

    // Process 16 elements per iteration, 8 iterations for 128 elements
    for i in 0..8 {
        let a_vec = _mm512_loadu_ps(a_ptr.add(i * 16));
        let b_vec = _mm512_loadu_ps(b_ptr.add(i * 16));
        let diff = _mm512_sub_ps(a_vec, b_vec);
        let sq = _mm512_mul_ps(diff, diff);
        sum = _mm512_add_ps(sum, sq);
    }

    // Sum all elements in the AVX-512 register
    let sum_sq = _mm512_reduce_add_ps(sum);
    sum_sq.sqrt() as f64
}
