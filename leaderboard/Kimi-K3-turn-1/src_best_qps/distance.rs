pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    (l2_distance_sq(a, b) as f64).sqrt()
}

#[inline]
pub fn l2_distance_sq(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());

    #[cfg(target_arch = "x86_64")]
    unsafe {
        if is_x86_feature_detected!("avx512f") {
            return l2_sq_avx512(a, b);
        }
        if is_x86_feature_detected!("avx2") {
            return l2_sq_avx2(a, b);
        }
    }

    l2_sq_scalar(a, b)
}

fn l2_sq_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = x - y;
        sum += d * d;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn l2_sq_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let chunks = a.len() / 16;
    let half = chunks / 2;
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;

    for _ in 0..half {
        let va = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i));
        let diff = _mm512_sub_ps(va, vb);
        acc0 = _mm512_fmadd_ps(diff, diff, acc0);
        i += 16;
    }
    for _ in half..chunks {
        let va = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i));
        let diff = _mm512_sub_ps(va, vb);
        acc1 = _mm512_fmadd_ps(diff, diff, acc1);
        i += 16;
    }
    let mut acc = _mm512_add_ps(acc0, acc1);
    let mut sum = _mm512_reduce_add_ps(acc);

    for j in i..a.len() {
        let d = a[j] - b[j];
        sum += d * d;
    }
    sum
}
 
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn l2_sq_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let chunks = a.len() / 16;
    let mut i = 0usize;
    for _ in 0..chunks {
        let va0 = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb0 = _mm256_loadu_ps(b.as_ptr().add(i));
        let d0 = _mm256_sub_ps(va0, vb0);
        acc0 = _mm256_add_ps(_mm256_mul_ps(d0, d0), acc0);

        let va1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
        let vb1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
        let d1 = _mm256_sub_ps(va1, vb1);
        acc1 = _mm256_add_ps(_mm256_mul_ps(d1, d1), acc1);

        i += 16;
    }

    let mut sum = hsum256(acc0) + hsum256(acc1);
    for j in i..a.len() {
        let d = a[j] - b[j];
        sum += d * d;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let sum = _mm_add_ps(lo, hi);
    let mut res = _mm_cvtss_f32(sum);
    let shuf = _mm_movehl_ps(sum, sum);
    res += _mm_cvtss_f32(shuf);
    let shuf2 = _mm_shuffle_ps(sum, sum, 0x55);
    res += _mm_cvtss_f32(shuf2);
    res
}
