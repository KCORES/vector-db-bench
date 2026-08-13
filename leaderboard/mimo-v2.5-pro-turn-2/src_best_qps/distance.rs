/// Compute L2 (Euclidean) distance squared between two vectors.
#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return unsafe { l2_distance_avx512(a, b) };
        }
        if is_x86_feature_detected!("avx2") {
            return unsafe { l2_distance_avx2(a, b) };
        }
    }
    l2_distance_scalar(a, b)
}

#[inline(always)]
fn l2_distance_scalar(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0f32;
    let n = a.len();
    for i in 0..n {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum as f64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    use std::arch::x86_64::*;

    let n = a.len();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();

    let mut i = 0;
    while i + 32 <= n {
        let a0 = _mm512_loadu_ps(a.as_ptr().add(i));
        let b0 = _mm512_loadu_ps(b.as_ptr().add(i));
        let d0 = _mm512_sub_ps(a0, b0);
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);

        let a1 = _mm512_loadu_ps(a.as_ptr().add(i + 16));
        let b1 = _mm512_loadu_ps(b.as_ptr().add(i + 16));
        let d1 = _mm512_sub_ps(a1, b1);
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);

        i += 32;
    }

    let acc = _mm512_add_ps(acc0, acc1);

    // Horizontal sum of 16 floats in __m512
    let pd = _mm512_castps_pd(acc);
    let lo256 = _mm512_castps512_ps256(acc);
    let hi256 = _mm256_castpd_ps(_mm512_extractf64x4_pd(pd, 1));
    let sum256 = _mm256_add_ps(lo256, hi256);

    let lo128 = _mm256_castps256_ps128(sum256);
    let hi128 = _mm256_extractf128_ps(sum256, 1);
    let sum128 = _mm_add_ps(lo128, hi128);

    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf = _mm_movehl_ps(shuf, sums);
    let sums = _mm_add_ss(sums, shuf);
    let mut result = _mm_cvtss_f32(sums) as f64;

    // Handle remainder
    while i < n {
        let d = *a.get_unchecked(i) - *b.get_unchecked(i);
        result += (d * d) as f64;
        i += 1;
    }

    result
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn l2_distance_avx2(a: &[f32], b: &[f32]) -> f64 {
    use std::arch::x86_64::*;

    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    let mut i = 0;
    while i + 16 <= n {
        let a0 = _mm256_loadu_ps(a.as_ptr().add(i));
        let b0 = _mm256_loadu_ps(b.as_ptr().add(i));
        let d0 = _mm256_sub_ps(a0, b0);
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);

        let a1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
        let b1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
        let d1 = _mm256_sub_ps(a1, b1);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);

        i += 16;
    }

    let acc = _mm256_add_ps(acc0, acc1);

    // Horizontal sum of 8 floats
    let lo128 = _mm256_castps256_ps128(acc);
    let hi128 = _mm256_extractf128_ps(acc, 1);
    let sum128 = _mm_add_ps(lo128, hi128);

    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf = _mm_movehl_ps(shuf, sums);
    let sums = _mm_add_ss(sums, shuf);
    let mut result = _mm_cvtss_f32(sums) as f64;

    while i < n {
        let d = *a.get_unchecked(i) - *b.get_unchecked(i);
        result += (d * d) as f64;
        i += 1;
    }

    result
}
