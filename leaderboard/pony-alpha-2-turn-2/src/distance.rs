#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Compute L2 (Euclidean) distance between two f32 slices.
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: We just checked that AVX-512F is available.
            return unsafe { l2_distance_avx512(a, b) };
        }
    }

    // Scalar fallback
    let mut sum = 0.0f64;
    for i in 0..a.len() {
        let d = a[i] as f64 - b[i] as f64;
        sum += d * d;
    }
    sum.sqrt()
}

/// AVX-512 implementation of L2 distance computation.
/// Uses FMA (fused multiply-add) for `(a - b)^2` in one instruction.
/// Processes 4 × 16 = 64 floats per loop iteration for better ILP.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len();
    let ptr_a = a.as_ptr();
    let ptr_b = b.as_ptr();

    // Use 4 independent accumulators for instruction-level parallelism
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    let mut sum2 = _mm512_setzero_ps();
    let mut sum3 = _mm512_setzero_ps();

    let mut i = 0;
    // Process 64 floats (4 AVX-512 registers) per iteration
    while i + 64 <= n {
        let va0 = _mm512_loadu_ps(ptr_a.add(i));
        let vb0 = _mm512_loadu_ps(ptr_b.add(i));
        let diff0 = _mm512_sub_ps(va0, vb0);
        sum0 = _mm512_fmadd_ps(diff0, diff0, sum0);

        let va1 = _mm512_loadu_ps(ptr_a.add(i + 16));
        let vb1 = _mm512_loadu_ps(ptr_b.add(i + 16));
        let diff1 = _mm512_sub_ps(va1, vb1);
        sum1 = _mm512_fmadd_ps(diff1, diff1, sum1);

        let va2 = _mm512_loadu_ps(ptr_a.add(i + 32));
        let vb2 = _mm512_loadu_ps(ptr_b.add(i + 32));
        let diff2 = _mm512_sub_ps(va2, vb2);
        sum2 = _mm512_fmadd_ps(diff2, diff2, sum2);

        let va3 = _mm512_loadu_ps(ptr_a.add(i + 48));
        let vb3 = _mm512_loadu_ps(ptr_b.add(i + 48));
        let diff3 = _mm512_sub_ps(va3, vb3);
        sum3 = _mm512_fmadd_ps(diff3, diff3, sum3);

        i += 64;
    }

    // Handle remaining floats (0-63)
    while i + 16 <= n {
        let va = _mm512_loadu_ps(ptr_a.add(i));
        let vb = _mm512_loadu_ps(ptr_b.add(i));
        let diff = _mm512_sub_ps(va, vb);
        sum0 = _mm512_fmadd_ps(diff, diff, sum0);
        i += 16;
    }

    // Combine the 4 accumulators
    sum0 = _mm512_add_ps(sum0, sum1);
    sum2 = _mm512_add_ps(sum2, sum3);
    sum0 = _mm512_add_ps(sum0, sum2);

    let s = _mm512_reduce_add_ps(sum0);
    (s as f64).sqrt()
}
