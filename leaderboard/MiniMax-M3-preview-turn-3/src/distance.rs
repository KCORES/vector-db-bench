/// L2 (Euclidean) distance between two 128-dimensional f32 vectors.
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_sq_f32(a, b) as f64
}

/// Squared L2 distance in f32. Always uses AVX-512 (CPU is known to support it).
#[inline(always)]
pub fn l2_sq_f32(a: &[f32], b: &[f32]) -> f32 {
    unsafe { l2_sq_avx512(a.as_ptr(), b.as_ptr()) }
}

/// Squared L2 distance in f32 using raw pointers (avoids slice overhead).
#[inline(always)]
pub fn l2_sq_ptr(a: *const f32, b: *const f32) -> f32 {
    unsafe { l2_sq_avx512(a, b) }
}

#[target_feature(enable = "avx512f")]
unsafe fn l2_sq_avx512(a: *const f32, b: *const f32) -> f32 {
    use core::arch::x86_64::*;
    // 128 dims / 16 = 8 AVX-512 iterations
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

    let mut acc = _mm512_mul_ps(d0, d0);
    acc = _mm512_fmadd_ps(d1, d1, acc);
    acc = _mm512_fmadd_ps(d2, d2, acc);
    acc = _mm512_fmadd_ps(d3, d3, acc);
    acc = _mm512_fmadd_ps(d4, d4, acc);
    acc = _mm512_fmadd_ps(d5, d5, acc);
    acc = _mm512_fmadd_ps(d6, d6, acc);
    acc = _mm512_fmadd_ps(d7, d7, acc);

    _mm512_reduce_add_ps(acc)
}
