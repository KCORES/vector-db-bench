#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let n = a.len();

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") && n >= 16 {
            return unsafe { l2_distance_avx512(a.as_ptr(), b.as_ptr(), n) };
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && n >= 8 {
            return unsafe { l2_distance_avx2(a.as_ptr(), b.as_ptr(), n) };
        }
    }

    l2_distance_scalar(a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn l2_distance_avx512(a: *const f32, b: *const f32, n: usize) -> f64 {
    let mut sum = _mm512_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let ai = _mm512_loadu_ps(a.add(i));
        let bi = _mm512_loadu_ps(b.add(i));
        let diff = _mm512_sub_ps(ai, bi);
        sum = _mm512_fmadd_ps(diff, diff, sum);
        i += 16;
    }
    let mut result = _mm512_reduce_add_ps(sum) as f64;
    while i < n {
        let diff = *a.add(i) - *b.add(i);
        result += (diff * diff) as f64;
        i += 1;
    }
    result
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn l2_distance_avx2(a: *const f32, b: *const f32, n: usize) -> f64 {
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 32 <= n {
        let ai0 = _mm256_loadu_ps(a.add(i));
        let bi0 = _mm256_loadu_ps(b.add(i));
        let diff0 = _mm256_sub_ps(ai0, bi0);
        sum0 = _mm256_fmadd_ps(diff0, diff0, sum0);

        let ai1 = _mm256_loadu_ps(a.add(i + 8));
        let bi1 = _mm256_loadu_ps(b.add(i + 8));
        let diff1 = _mm256_sub_ps(ai1, bi1);
        sum1 = _mm256_fmadd_ps(diff1, diff1, sum1);
        i += 16;
    }
    let mut s = _mm256_add_ps(sum0, sum1);
    // handle remaining 8-float chunks
    while i + 8 <= n {
        let ai = _mm256_loadu_ps(a.add(i));
        let bi = _mm256_loadu_ps(b.add(i));
        let diff = _mm256_sub_ps(ai, bi);
        s = _mm256_fmadd_ps(diff, diff, s);
        i += 8;
    }
    // horizontal sum
    let hi = _mm256_extractf128_ps(s, 1);
    let lo = _mm256_castps256_ps128(s);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let result = _mm_add_ss(sums, shuf2);
    let mut res = _mm_cvtss_f32(result) as f64;
    while i < n {
        let diff = *a.add(i) - *b.add(i);
        res += (diff * diff) as f64;
        i += 1;
    }
    res
}

fn l2_distance_scalar(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for i in 0..a.len() {
        let diff = a[i] as f64 - b[i] as f64;
        sum += diff * diff;
    }
    sum
}
