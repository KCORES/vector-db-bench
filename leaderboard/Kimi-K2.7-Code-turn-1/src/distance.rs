#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_distance_f32(a, b) as f64
}

#[inline]
pub fn l2_distance_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") {
        return unsafe { l2_distance_avx512(a, b) };
    }
    l2_distance_scalar(a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f32 {
    let chunks = a.len() / 16;
    let mut sum = _mm512_setzero_ps();

    for i in 0..chunks {
        let va = _mm512_loadu_ps(a.as_ptr().add(i * 16));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i * 16));
        let diff = _mm512_sub_ps(va, vb);
        sum = _mm512_fmadd_ps(diff, diff, sum);
    }

    let mut sum_arr = [0.0f32; 16];
    _mm512_storeu_ps(sum_arr.as_mut_ptr(), sum);
    let mut result = 0.0f32;
    for i in 0..16 {
        result += sum_arr[i];
    }

    for i in (chunks * 16)..a.len() {
        let d = a[i] - b[i];
        result += d * d;
    }

    result
}

#[inline]
fn l2_distance_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum
}
