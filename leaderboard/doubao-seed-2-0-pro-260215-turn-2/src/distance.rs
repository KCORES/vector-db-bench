#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Compute squared L2 distance between two vectors (faster, no sqrt, for comparison)
pub fn l2_squared(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), 128);
    // Ensure b is aligned to 64 bytes (since we store vectors in AlignedVec<64>)
    debug_assert_eq!(b.as_ptr() as usize % 64, 0, "Vector b must be 64-byte aligned");

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return unsafe { l2_squared_avx512(a, b) };
        }
    }

    // Fallback scalar implementation
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let diff = *x as f64 - *y as f64;
            diff * diff
        })
        .sum()
}

/// AVX-512 optimized implementation of squared L2 distance for 128-dimensional vectors
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_squared_avx512(a: &[f32], b: &[f32]) -> f64 {
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let mut sum = _mm512_setzero_ps();

    // Process 8 chunks of 16 f32 elements each (128 total elements)
    // b is 64-byte aligned, so use aligned load for b
    for i in 0..8 {
        let a_vec = _mm512_loadu_ps(a_ptr.add(i * 16)); // a is query, may not be aligned
        let b_vec = _mm512_load_ps(b_ptr.add(i * 16));  // b is stored aligned
        let diff = _mm512_sub_ps(a_vec, b_vec);
        let squared = _mm512_mul_ps(diff, diff);
        sum = _mm512_add_ps(sum, squared);
    }

    // Reduce all 16 elements in the sum register to a single scalar
    let total = _mm512_reduce_add_ps(sum);
    total as f64
}

/// Compute actual L2 distance (with sqrt, for final results)
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_squared(a, b).sqrt()
}
