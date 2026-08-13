#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Compute squared L2 distance between two vectors using AVX-512.
#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return unsafe { l2_distance_avx512(a, b) };
        }
    }
    l2_distance_scalar(a, b)
}

#[inline]
pub fn l2_distance_scalar(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        sum += (d as f64) * (d as f64);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len();
    let mut acc = _mm512_setzero_ps();
    let mut i = 0;
    // Process 8 registers (128 floats) per iteration to maximize throughput.
    while i + 128 <= n {
        let va1 = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb1 = _mm512_loadu_ps(b.as_ptr().add(i));
        let va2 = _mm512_loadu_ps(a.as_ptr().add(i + 16));
        let vb2 = _mm512_loadu_ps(b.as_ptr().add(i + 16));
        let va3 = _mm512_loadu_ps(a.as_ptr().add(i + 32));
        let vb3 = _mm512_loadu_ps(b.as_ptr().add(i + 32));
        let va4 = _mm512_loadu_ps(a.as_ptr().add(i + 48));
        let vb4 = _mm512_loadu_ps(b.as_ptr().add(i + 48));
        let va5 = _mm512_loadu_ps(a.as_ptr().add(i + 64));
        let vb5 = _mm512_loadu_ps(b.as_ptr().add(i + 64));
        let va6 = _mm512_loadu_ps(a.as_ptr().add(i + 80));
        let vb6 = _mm512_loadu_ps(b.as_ptr().add(i + 80));
        let va7 = _mm512_loadu_ps(a.as_ptr().add(i + 96));
        let vb7 = _mm512_loadu_ps(b.as_ptr().add(i + 96));
        let va8 = _mm512_loadu_ps(a.as_ptr().add(i + 112));
        let vb8 = _mm512_loadu_ps(b.as_ptr().add(i + 112));
        let d1 = _mm512_sub_ps(va1, vb1);
        let d2 = _mm512_sub_ps(va2, vb2);
        let d3 = _mm512_sub_ps(va3, vb3);
        let d4 = _mm512_sub_ps(va4, vb4);
        let d5 = _mm512_sub_ps(va5, vb5);
        let d6 = _mm512_sub_ps(va6, vb6);
        let d7 = _mm512_sub_ps(va7, vb7);
        let d8 = _mm512_sub_ps(va8, vb8);
        acc = _mm512_fmadd_ps(d1, d1, acc);
        acc = _mm512_fmadd_ps(d2, d2, acc);
        acc = _mm512_fmadd_ps(d3, d3, acc);
        acc = _mm512_fmadd_ps(d4, d4, acc);
        acc = _mm512_fmadd_ps(d5, d5, acc);
        acc = _mm512_fmadd_ps(d6, d6, acc);
        acc = _mm512_fmadd_ps(d7, d7, acc);
        acc = _mm512_fmadd_ps(d8, d8, acc);
        i += 128;
    }
    while i + 16 <= n {
        let va = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i));
        let diff = _mm512_sub_ps(va, vb);
        acc = _mm512_fmadd_ps(diff, diff, acc);
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(acc);
    while i < n {
        let d = a[i] - b[i];
        sum += d * d;
        i += 1;
    }
    sum as f64
}
