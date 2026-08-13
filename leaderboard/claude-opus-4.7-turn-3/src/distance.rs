// L2 squared distance between two 128-dim float32 vectors using AVX-512.

#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    (l2_sq(a, b) as f64).sqrt()
}

#[inline(always)]
pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if a.len() == 128 {
            return l2_sq_avx512_128(a.as_ptr(), b.as_ptr());
        }
        return l2_sq_avx512_var(a, b);
    }
    #[cfg(not(target_arch = "x86_64"))]
    l2_sq_scalar(a, b)
}

#[inline]
pub fn l2_sq_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

/// Specialized 128-dim L2 squared using AVX-512. Fully unrolled.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub unsafe fn l2_sq_avx512_128(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let va0 = _mm512_loadu_ps(a);
    let vb0 = _mm512_loadu_ps(b);
    let va1 = _mm512_loadu_ps(a.add(16));
    let vb1 = _mm512_loadu_ps(b.add(16));
    let va2 = _mm512_loadu_ps(a.add(32));
    let vb2 = _mm512_loadu_ps(b.add(32));
    let va3 = _mm512_loadu_ps(a.add(48));
    let vb3 = _mm512_loadu_ps(b.add(48));
    let va4 = _mm512_loadu_ps(a.add(64));
    let vb4 = _mm512_loadu_ps(b.add(64));
    let va5 = _mm512_loadu_ps(a.add(80));
    let vb5 = _mm512_loadu_ps(b.add(80));
    let va6 = _mm512_loadu_ps(a.add(96));
    let vb6 = _mm512_loadu_ps(b.add(96));
    let va7 = _mm512_loadu_ps(a.add(112));
    let vb7 = _mm512_loadu_ps(b.add(112));

    let d0 = _mm512_sub_ps(va0, vb0);
    let d1 = _mm512_sub_ps(va1, vb1);
    let d2 = _mm512_sub_ps(va2, vb2);
    let d3 = _mm512_sub_ps(va3, vb3);
    let d4 = _mm512_sub_ps(va4, vb4);
    let d5 = _mm512_sub_ps(va5, vb5);
    let d6 = _mm512_sub_ps(va6, vb6);
    let d7 = _mm512_sub_ps(va7, vb7);

    let mut acc0 = _mm512_mul_ps(d0, d0);
    let mut acc1 = _mm512_mul_ps(d1, d1);
    acc0 = _mm512_fmadd_ps(d2, d2, acc0);
    acc1 = _mm512_fmadd_ps(d3, d3, acc1);
    acc0 = _mm512_fmadd_ps(d4, d4, acc0);
    acc1 = _mm512_fmadd_ps(d5, d5, acc1);
    acc0 = _mm512_fmadd_ps(d6, d6, acc0);
    acc1 = _mm512_fmadd_ps(d7, d7, acc1);

    let acc = _mm512_add_ps(acc0, acc1);
    _mm512_reduce_add_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub unsafe fn l2_sq_avx512_var(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut i = 0;
    let mut acc = _mm512_setzero_ps();
    while i + 16 <= len {
        let va = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i));
        let d = _mm512_sub_ps(va, vb);
        acc = _mm512_fmadd_ps(d, d, acc);
        i += 16;
    }
    let mut s = _mm512_reduce_add_ps(acc);
    while i < len {
        let d = a[i] - b[i];
        s += d * d;
        i += 1;
    }
    s
}
