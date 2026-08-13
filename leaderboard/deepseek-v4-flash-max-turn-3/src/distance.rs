// L2 (Euclidean) distance computation with SIMD acceleration
// 128-dimensional float32 vectors

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Compute L2 distance between two 128-dimensional float32 vectors
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            unsafe { return l2_distance_avx512(a, b); }
        }
        if is_x86_feature_detected!("avx2") {
            unsafe { return l2_distance_avx2(a, b); }
        }
    }
    l2_distance_scalar(a, b)
}

#[inline(always)]
fn l2_distance_scalar(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for i in 0..a.len() {
        let diff = a[i] as f64 - b[i] as f64;
        sum += diff * diff;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn l2_distance_avx2(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = _mm256_setzero_ps();
    let n = a.len();
    let mut i = 0;

    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        let diff = _mm256_sub_ps(va, vb);
        sum = _mm256_fmadd_ps(diff, diff, sum);
        i += 8;
    }

    // Horizontal sum
    let high = _mm256_extractf128_ps(sum, 1);
    let low = _mm256_castps256_ps128(sum);
    let sum128 = _mm_add_ps(low, high);
    let sum128 = _mm_hadd_ps(sum128, sum128);
    let sum128 = _mm_hadd_ps(sum128, sum128);

    let mut result: f32 = std::mem::zeroed();
    _mm_store_ss(&mut result, sum128);
    result as f64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    // Split accumulation into two independent paths to reduce dependency chain
    let mut sum1 = _mm512_setzero_ps();
    let mut sum2 = _mm512_setzero_ps();

    // Groups 0-3 (indices 0..64)
    for i in (0..64).step_by(16) {
        let va = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i));
        let diff = _mm512_sub_ps(va, vb);
        sum1 = _mm512_fmadd_ps(diff, diff, sum1);
    }

    // Groups 4-7 (indices 64..128)
    for i in (64..128).step_by(16) {
        let va = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i));
        let diff = _mm512_sub_ps(va, vb);
        sum2 = _mm512_fmadd_ps(diff, diff, sum2);
    }

    // Combine
    sum1 = _mm512_add_ps(sum1, sum2);

    // Horizontal sum reduction
    // Step 1: extract two 256-bit halves
    let lo256 = _mm512_castps512_ps256(sum1);
    let hi256 = _mm512_extractf32x8_ps(sum1, 1);
    let sum256 = _mm256_add_ps(lo256, hi256);

    // Step 2: extract two 128-bit halves from 256-bit
    let lo128 = _mm256_castps256_ps128(sum256);
    let hi128 = _mm256_extractf128_ps(sum256, 1);
    let sum128 = _mm_add_ps(lo128, hi128);

    // Step 3: horizontal add within 128-bit using haddps
    let sum128 = _mm_hadd_ps(sum128, sum128);
    let sum128 = _mm_hadd_ps(sum128, sum128);

    let result: f32 = _mm_cvtss_f32(sum128);
    result as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_l2_distance_same() {
        let a = vec![1.0f32; 128];
        let b = vec![1.0f32; 128];
        let dist = l2_distance(&a, &b);
        assert!((dist - 0.0).abs() < 1e-5);
    }

    #[test]
    fn test_l2_distance_known() {
        let mut a = vec![0.0f32; 128];
        let mut b = vec![0.0f32; 128];
        a[0] = 3.0;
        b[0] = 0.0;
        let dist = l2_distance(&a, &b);
        assert!((dist - 9.0).abs() < 1e-5);
    }
}
