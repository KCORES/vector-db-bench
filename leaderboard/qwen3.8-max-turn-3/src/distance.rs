#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// L2 (Euclidean) distance between two vectors.
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            let d = unsafe { l2_sqr_avx512(a.as_ptr(), b.as_ptr(), n) };
            return (d as f64).sqrt();
        }
    }
    (l2_sqr_scalar(a, b) as f64).sqrt()
}

#[inline]
pub fn l2_sqr_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0f32;
    let n = a.len().min(b.len());
    for i in 0..n {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

/// Squared L2 distance on raw pointers using AVX-512.
///
/// SAFETY: CPU must support AVX512F; both pointers must be valid for `n` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn l2_sqr_avx512(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        let a0 = _mm512_loadu_ps(a.add(i));
        let b0 = _mm512_loadu_ps(b.add(i));
        let d0 = _mm512_sub_ps(a0, b0);
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        let a1 = _mm512_loadu_ps(a.add(i + 16));
        let b1 = _mm512_loadu_ps(b.add(i + 16));
        let d1 = _mm512_sub_ps(a1, b1);
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);
        i += 32;
    }
    while i + 16 <= n {
        let a0 = _mm512_loadu_ps(a.add(i));
        let b0 = _mm512_loadu_ps(b.add(i));
        let d0 = _mm512_sub_ps(a0, b0);
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        i += 16;
    }
    let mut s = _mm512_reduce_add_ps(acc0) + _mm512_reduce_add_ps(acc1);
    while i < n {
        let d = *a.add(i) - *b.add(i);
        s += d * d;
        i += 1;
    }
    s
}

/// Prefetch a full 128-f32 vector (512 bytes = 8 cache lines) into L1/L2.
#[inline(always)]
pub fn prefetch_vec(p: *const f32) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        _mm_prefetch(p as *const i8, _MM_HINT_T0);
        _mm_prefetch(p.add(16) as *const i8, _MM_HINT_T0);
        _mm_prefetch(p.add(32) as *const i8, _MM_HINT_T0);
        _mm_prefetch(p.add(48) as *const i8, _MM_HINT_T0);
        _mm_prefetch(p.add(64) as *const i8, _MM_HINT_T0);
        _mm_prefetch(p.add(80) as *const i8, _MM_HINT_T0);
        _mm_prefetch(p.add(96) as *const i8, _MM_HINT_T0);
        _mm_prefetch(p.add(112) as *const i8, _MM_HINT_T0);
    }
}
