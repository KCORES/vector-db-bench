// L2 squared distance helpers. The public `l2_distance` returns true L2 (sqrt).
// For search ranking we use the squared variant (monotonic) to avoid sqrt per vec.

#[inline(always)]
pub fn l2_sq_scalar(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub unsafe fn l2_sq_avx512_128(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    // 128 floats = 8 x 16-float AVX-512 vectors
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();

    let av0 = _mm512_loadu_ps(a);
    let bv0 = _mm512_loadu_ps(b);
    let d0 = _mm512_sub_ps(av0, bv0);
    acc0 = _mm512_fmadd_ps(d0, d0, acc0);

    let av1 = _mm512_loadu_ps(a.add(16));
    let bv1 = _mm512_loadu_ps(b.add(16));
    let d1 = _mm512_sub_ps(av1, bv1);
    acc1 = _mm512_fmadd_ps(d1, d1, acc1);

    let av2 = _mm512_loadu_ps(a.add(32));
    let bv2 = _mm512_loadu_ps(b.add(32));
    let d2 = _mm512_sub_ps(av2, bv2);
    acc2 = _mm512_fmadd_ps(d2, d2, acc2);

    let av3 = _mm512_loadu_ps(a.add(48));
    let bv3 = _mm512_loadu_ps(b.add(48));
    let d3 = _mm512_sub_ps(av3, bv3);
    acc3 = _mm512_fmadd_ps(d3, d3, acc3);

    let av4 = _mm512_loadu_ps(a.add(64));
    let bv4 = _mm512_loadu_ps(b.add(64));
    let d4 = _mm512_sub_ps(av4, bv4);
    acc0 = _mm512_fmadd_ps(d4, d4, acc0);

    let av5 = _mm512_loadu_ps(a.add(80));
    let bv5 = _mm512_loadu_ps(b.add(80));
    let d5 = _mm512_sub_ps(av5, bv5);
    acc1 = _mm512_fmadd_ps(d5, d5, acc1);

    let av6 = _mm512_loadu_ps(a.add(96));
    let bv6 = _mm512_loadu_ps(b.add(96));
    let d6 = _mm512_sub_ps(av6, bv6);
    acc2 = _mm512_fmadd_ps(d6, d6, acc2);

    let av7 = _mm512_loadu_ps(a.add(112));
    let bv7 = _mm512_loadu_ps(b.add(112));
    let d7 = _mm512_sub_ps(av7, bv7);
    acc3 = _mm512_fmadd_ps(d7, d7, acc3);

    let s01 = _mm512_add_ps(acc0, acc1);
    let s23 = _mm512_add_ps(acc2, acc3);
    let s = _mm512_add_ps(s01, s23);
    _mm512_reduce_add_ps(s)
}

/// Batched L2 squared: computes d0,d1,d2,d3 in parallel using more registers.
/// Query `q` is 128 floats; `b0..b3` each point to 128 floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub unsafe fn l2_sq_avx512_128_x4(
    q: *const f32,
    b0: *const f32,
    b1: *const f32,
    b2: *const f32,
    b3: *const f32,
) -> [f32; 4] {
    use std::arch::x86_64::*;

    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();

    // Process 128 dims in 8 chunks of 16
    let mut off = 0isize;
    for _ in 0..8 {
        let qv = _mm512_loadu_ps(q.offset(off));
        let v0 = _mm512_loadu_ps(b0.offset(off));
        let v1 = _mm512_loadu_ps(b1.offset(off));
        let v2 = _mm512_loadu_ps(b2.offset(off));
        let v3 = _mm512_loadu_ps(b3.offset(off));
        let d0 = _mm512_sub_ps(qv, v0);
        let d1 = _mm512_sub_ps(qv, v1);
        let d2 = _mm512_sub_ps(qv, v2);
        let d3 = _mm512_sub_ps(qv, v3);
        a0 = _mm512_fmadd_ps(d0, d0, a0);
        a1 = _mm512_fmadd_ps(d1, d1, a1);
        a2 = _mm512_fmadd_ps(d2, d2, a2);
        a3 = _mm512_fmadd_ps(d3, d3, a3);
        off += 16;
    }

    [
        _mm512_reduce_add_ps(a0),
        _mm512_reduce_add_ps(a1),
        _mm512_reduce_add_ps(a2),
        _mm512_reduce_add_ps(a3),
    ]
}

#[inline(always)]
pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if a.len() == 128 && b.len() == 128 && is_x86_feature_detected!("avx512f") {
            unsafe { return l2_sq_avx512_128(a.as_ptr(), b.as_ptr()); }
        }
    }
    l2_sq_scalar(a, b)
}

/// Fast-path assuming AVX-512 is available and length is exactly 128.
/// Caller guarantees alignment of lengths.
#[inline(always)]
pub unsafe fn l2_sq_128_avx512(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);
    #[cfg(target_arch = "x86_64")]
    {
        return l2_sq_avx512_128(a.as_ptr(), b.as_ptr());
    }
    #[allow(unreachable_code)]
    l2_sq_scalar(a, b)
}

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    (l2_sq(a, b) as f64).sqrt()
}
