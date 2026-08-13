pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for i in 0..a.len().min(b.len()) {
        let diff = (a[i] as f64) - (b[i] as f64);
        sum += diff * diff;
    }
    sum.sqrt()
}

#[inline]
pub(crate) fn squared_l2_scalar(a: *const f32, b: *const f32) -> f32 {
    unsafe {
        let mut sum = 0.0f32;
        for i in 0..128 {
            let diff = *a.add(i) - *b.add(i);
            sum += diff * diff;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn squared_l2_avx512(a: *const f32, b: *const f32) -> f32 {
    let mut sum = _mm512_setzero_ps();
    let mut i = 0;
    while i < 128 {
        let va = _mm512_loadu_ps(a.add(i));
        let vb = _mm512_loadu_ps(b.add(i));
        let diff = _mm512_sub_ps(va, vb);
        sum = _mm512_fmadd_ps(diff, diff, sum);
        i += 16;
    }
    _mm512_reduce_add_ps(sum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn squared_l2_avx2(a: *const f32, b: *const f32) -> f32 {
    let mut sum = _mm256_setzero_ps();
    let mut i = 0;
    while i < 128 {
        let va = _mm256_loadu_ps(a.add(i));
        let vb = _mm256_loadu_ps(b.add(i));
        let diff = _mm256_sub_ps(va, vb);
        sum = _mm256_fmadd_ps(diff, diff, sum);
        i += 8;
    }
    let low = _mm256_castps256_ps128(sum);
    let high = _mm256_extractf128_ps(sum, 1);
    let s = _mm_add_ps(low, high);
    let shuf = _mm_movehl_ps(s, s);
    let s2 = _mm_add_ps(s, shuf);
    let shuf2 = _mm_shuffle_ps(s2, s2, 0x55);
    let s3 = _mm_add_ss(s2, shuf2);
    _mm_cvtss_f32(s3)
}
