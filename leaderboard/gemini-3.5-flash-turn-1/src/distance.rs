#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), 128);
    assert_eq!(b.len(), 128);
    unsafe { l2_distance_128_unchecked(a.as_ptr(), b.as_ptr()) as f64 }
}

#[inline(always)]
pub unsafe fn l2_distance_128_unchecked(a: *const f32, b: *const f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return l2_distance_avx512_f32(a, b);
        } else if is_x86_feature_detected!("avx2") {
            return l2_distance_avx2_f32(a, b);
        }
    }

    // Fallback
    let mut sum = 0.0f32;
    for i in 0..128 {
        let diff = *a.add(i) - *b.add(i);
        sum += diff * diff;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_avx512_f32(a: *const f32, b: *const f32) -> f32 {
    let mut sum = _mm512_setzero_ps();
    for i in 0..8 {
        let va = _mm512_loadu_ps(a.add(i * 16));
        let vb = _mm512_loadu_ps(b.add(i * 16));
        let diff = _mm512_sub_ps(va, vb);
        sum = _mm512_fmadd_ps(diff, diff, sum);
    }
    let mut arr = [0.0f32; 16];
    _mm512_storeu_ps(arr.as_mut_ptr(), sum);
    arr.iter().sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn l2_distance_avx2_f32(a: *const f32, b: *const f32) -> f32 {
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    for i in (0..16).step_by(2) {
        let va0 = _mm256_loadu_ps(a.add(i * 8));
        let vb0 = _mm256_loadu_ps(b.add(i * 8));
        let diff0 = _mm256_sub_ps(va0, vb0);
        sum0 = _mm256_fmadd_ps(diff0, diff0, sum0);

        let va1 = _mm256_loadu_ps(a.add((i + 1) * 8));
        let vb1 = _mm256_loadu_ps(b.add((i + 1) * 8));
        let diff1 = _mm256_sub_ps(va1, vb1);
        sum1 = _mm256_fmadd_ps(diff1, diff1, sum1);
    }
    let sum = _mm256_add_ps(sum0, sum1);
    let mut arr = [0.0f32; 8];
    _mm256_storeu_ps(arr.as_mut_ptr(), sum);
    arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7]
}
