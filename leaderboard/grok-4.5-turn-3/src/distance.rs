#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_distance_sq_128(a, b) as f64
}

/// L2 squared distance for exactly 128-dim float32 vectors.
#[inline(always)]
pub fn l2_distance_sq_128(a: &[f32], b: &[f32]) -> f32 {
    debug_assert!(a.len() >= 128 && b.len() >= 128);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return unsafe { l2_distance_sq_128_avx512(a.as_ptr(), b.as_ptr()) };
        }
        if is_x86_feature_detected!("avx2") {
            return unsafe { l2_distance_sq_128_avx2(a.as_ptr(), b.as_ptr()) };
        }
    }
    l2_distance_sq_128_scalar(a, b)
}

#[inline(always)]
pub fn l2_distance_sq_128_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let mut i = 0;
    while i < 128 {
        let d0 = a[i] - b[i];
        let d1 = a[i + 1] - b[i + 1];
        let d2 = a[i + 2] - b[i + 2];
        let d3 = a[i + 3] - b[i + 3];
        sum0 += d0 * d0;
        sum1 += d1 * d1;
        sum2 += d2 * d2;
        sum3 += d3 * d3;
        i += 4;
    }
    sum0 + sum1 + sum2 + sum3
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn l2_distance_sq_128_avx512(a: *const f32, b: *const f32) -> f32 {
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();

    {
        let d = _mm512_sub_ps(_mm512_loadu_ps(a), _mm512_loadu_ps(b));
        acc0 = _mm512_fmadd_ps(d, d, acc0);
    }
    {
        let d = _mm512_sub_ps(_mm512_loadu_ps(a.add(16)), _mm512_loadu_ps(b.add(16)));
        acc1 = _mm512_fmadd_ps(d, d, acc1);
    }
    {
        let d = _mm512_sub_ps(_mm512_loadu_ps(a.add(32)), _mm512_loadu_ps(b.add(32)));
        acc0 = _mm512_fmadd_ps(d, d, acc0);
    }
    {
        let d = _mm512_sub_ps(_mm512_loadu_ps(a.add(48)), _mm512_loadu_ps(b.add(48)));
        acc1 = _mm512_fmadd_ps(d, d, acc1);
    }
    {
        let d = _mm512_sub_ps(_mm512_loadu_ps(a.add(64)), _mm512_loadu_ps(b.add(64)));
        acc0 = _mm512_fmadd_ps(d, d, acc0);
    }
    {
        let d = _mm512_sub_ps(_mm512_loadu_ps(a.add(80)), _mm512_loadu_ps(b.add(80)));
        acc1 = _mm512_fmadd_ps(d, d, acc1);
    }
    {
        let d = _mm512_sub_ps(_mm512_loadu_ps(a.add(96)), _mm512_loadu_ps(b.add(96)));
        acc0 = _mm512_fmadd_ps(d, d, acc0);
    }
    {
        let d = _mm512_sub_ps(_mm512_loadu_ps(a.add(112)), _mm512_loadu_ps(b.add(112)));
        acc1 = _mm512_fmadd_ps(d, d, acc1);
    }

    acc0 = _mm512_add_ps(acc0, acc1);
    _mm512_reduce_add_ps(acc0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn l2_distance_sq_128_avx2(a: *const f32, b: *const f32) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut i = 0;
    while i < 128 {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);

        let d1 = _mm256_sub_ps(_mm256_loadu_ps(a.add(i + 8)), _mm256_loadu_ps(b.add(i + 8)));
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);

        let d2 = _mm256_sub_ps(_mm256_loadu_ps(a.add(i + 16)), _mm256_loadu_ps(b.add(i + 16)));
        acc2 = _mm256_fmadd_ps(d2, d2, acc2);

        let d3 = _mm256_sub_ps(_mm256_loadu_ps(a.add(i + 24)), _mm256_loadu_ps(b.add(i + 24)));
        acc3 = _mm256_fmadd_ps(d3, d3, acc3);

        i += 32;
    }

    acc0 = _mm256_add_ps(acc0, acc1);
    acc2 = _mm256_add_ps(acc2, acc3);
    acc0 = _mm256_add_ps(acc0, acc2);

    let hi = _mm256_extractf128_ps(acc0, 1);
    let lo = _mm256_castps256_ps128(acc0);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let result = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(result)
}
