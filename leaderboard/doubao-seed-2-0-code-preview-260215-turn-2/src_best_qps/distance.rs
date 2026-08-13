use std::arch::x86_64::*;

#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let mut sum_sq = _mm512_setzero_ps();
    let len = a.len();
    let mut i = 0;

    // Process 16 elements at a time (512 bits = 16 f32)
    while i + 16 <= len {
        let a_chunk = _mm512_loadu_ps(a.as_ptr().add(i));
        let b_chunk = _mm512_loadu_ps(b.as_ptr().add(i));
        let diff = _mm512_sub_ps(a_chunk, b_chunk);
        let sq = _mm512_mul_ps(diff, diff);
        sum_sq = _mm512_add_ps(sum_sq, sq);
        i += 16;
    }

    // Reduce sum_sq to a single f32
    let sum = _mm512_reduce_add_ps(sum_sq);

    // Process remaining elements (0-15)
    let mut remaining_sum = 0.0f32;
    while i < len {
        let diff = a[i] - b[i];
        remaining_sum += diff * diff;
        i += 1;
    }

    let total_sum = sum as f64 + remaining_sum as f64;
    total_sum.sqrt()
}

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    // Check if AVX-512 is available
    if is_x86_feature_detected!("avx512f") {
        unsafe { l2_distance_avx512(a, b) }
    } else {
        // Fallback to scalar implementation
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y) as f64 * (x - y) as f64)
            .sum::<f64>()
            .sqrt()
    }
}
