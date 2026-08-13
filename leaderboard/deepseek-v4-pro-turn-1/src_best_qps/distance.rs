/// Compute squared L2 (Euclidean) distance between two 128-dimensional vectors.
/// Returns the sum of squared differences as f64.
///
/// Uses AVX-512 when available for fast vectorized computation (16 f32 lanes at once).
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    // Runtime feature detection for AVX-512
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512dq") {
            return unsafe { l2_distance_avx512(a, b) };
        }
        if is_x86_feature_detected!("avx2") {
            return unsafe { l2_distance_avx2(a, b) };
        }
    }
    l2_distance_scalar(a, b)
}

#[inline]
fn l2_distance_scalar(a: &[f32], b: &[f32]) -> f64 {
    let mut sum: f64 = 0.0;
    for i in 0..a.len() {
        let diff = a[i] - b[i];
        sum += (diff * diff) as f64;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    use std::arch::x86_64::*;

    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    let len = a.len();
    let mut i = 0;

    // Process 32 elements at a time (2 x 512-bit registers)
    while i + 32 <= len {
        let va0 = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb0 = _mm512_loadu_ps(b.as_ptr().add(i));
        let va1 = _mm512_loadu_ps(a.as_ptr().add(i + 16));
        let vb1 = _mm512_loadu_ps(b.as_ptr().add(i + 16));
        let diff0 = _mm512_sub_ps(va0, vb0);
        let diff1 = _mm512_sub_ps(va1, vb1);
        sum0 = _mm512_fmadd_ps(diff0, diff0, sum0);
        sum1 = _mm512_fmadd_ps(diff1, diff1, sum1);
        i += 32;
    }

    // Process remaining 16-element chunk
    if i + 16 <= len {
        let va = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i));
        let diff = _mm512_sub_ps(va, vb);
        sum0 = _mm512_fmadd_ps(diff, diff, sum0);
        i += 16;
    }

    // Combine accumulators
    sum0 = _mm512_add_ps(sum0, sum1);

    // Horizontal sum of 16 f32 lanes -> f32
    let total = _mm512_reduce_add_ps(sum0);

    // Handle remaining elements
    let mut result = total as f64;
    while i < len {
        let diff = a[i] - b[i];
        result += (diff * diff) as f64;
        i += 1;
    }
    result
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn l2_distance_avx2(a: &[f32], b: &[f32]) -> f64 {
    use std::arch::x86_64::*;

    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let len = a.len();
    let mut i = 0;

    // Process 16 elements at a time (2 x 256-bit registers)
    while i + 16 <= len {
        let va0 = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb0 = _mm256_loadu_ps(b.as_ptr().add(i));
        let va1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
        let vb1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
        let diff0 = _mm256_sub_ps(va0, vb0);
        let diff1 = _mm256_sub_ps(va1, vb1);
        sum0 = _mm256_fmadd_ps(diff0, diff0, sum0);
        sum1 = _mm256_fmadd_ps(diff1, diff1, sum1);
        i += 16;
    }

    // Process remaining 8-element chunk
    if i + 8 <= len {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        let diff = _mm256_sub_ps(va, vb);
        sum0 = _mm256_fmadd_ps(diff, diff, sum0);
        i += 8;
    }

    sum0 = _mm256_add_ps(sum0, sum1);

    // Horizontal sum of 8 f32 lanes
    let sum128_lo = _mm256_castps256_ps128(sum0);
    let sum128_hi = _mm256_extractf128_ps(sum0, 1);
    let sum128 = _mm_add_ps(sum128_lo, sum128_hi);
    let sum128 = _mm_hadd_ps(sum128, sum128);
    let sum128 = _mm_hadd_ps(sum128, sum128);
    let total = _mm_cvtss_f32(sum128);

    let mut result = total as f64;
    while i < len {
        let diff = a[i] - b[i];
        result += (diff * diff) as f64;
        i += 1;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_l2_distance() {
        let a = vec![0.0f32; 128];
        let b = vec![0.0f32; 128];
        assert_eq!(l2_distance(&a, &b), 0.0);

        let a = vec![1.0f32; 128];
        let b = vec![0.0f32; 128];
        assert_eq!(l2_distance(&a, &b), 128.0);

        let a = vec![1.0f32, 2.0];
        let b = vec![4.0f32, 6.0];
        assert_eq!(l2_distance(&a, &b), 25.0); // (1-4)^2 + (2-6)^2 = 9+16=25
    }
}
