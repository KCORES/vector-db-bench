#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Scalar fallback for non-AVX-512 paths. Returns squared distance.
fn l2_distance_sq_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum
}

/// Compute L2 squared distance between two vectors using AVX-512.
/// Returns squared distance (no sqrt — sufficient for ranking).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_sq_avx512(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut acc = _mm512_setzero_ps();
    let mut i = 0;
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
    sum
}

/// Public squared-distance function (used by ranking, monotonic with L2).
pub fn l2_distance_sq(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            unsafe { l2_distance_sq_avx512(a, b) }
        } else {
            l2_distance_sq_scalar(a, b)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        l2_distance_sq_scalar(a, b)
    }
}

/// Public L2 (Euclidean) distance function (sqrt of squared distance).
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    (l2_distance_sq(a, b) as f64).sqrt()
}
