//! L2 (Euclidean) distance computation with AVX-512 acceleration.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Public API: L2 distance between two vectors (sqrt of squared distance).
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            let sq = unsafe { l2_sq_avx512(a.as_ptr(), b.as_ptr(), n) };
            return sq.sqrt() as f64;
        }
    }
    (l2_sq_scalar(a, b, n) as f64).sqrt()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_sq_avx512(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let va = _mm512_loadu_ps(a.add(i));
        let vb = _mm512_loadu_ps(b.add(i));
        let d = _mm512_sub_ps(va, vb);
        acc = _mm512_fmadd_ps(d, d, acc);
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(acc);
    while i < n {
        let d = *a.add(i) - *b.add(i);
        sum += d * d;
        i += 1;
    }
    sum
}

pub fn l2_sq_scalar(a: &[f32], b: &[f32], n: usize) -> f32 {
    let mut s = 0f32;
    for i in 0..n {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}
