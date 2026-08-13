#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    unsafe {
        l2_distance_avx512(a, b)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut sum = 0.0f64;
        for i in 0..a.len() {
            let d = (a[i] - b[i]) as f64;
            sum += d * d;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    let a0 = _mm512_loadu_ps(a_ptr);
    let a1 = _mm512_loadu_ps(a_ptr.add(16));
    let a2 = _mm512_loadu_ps(a_ptr.add(32));
    let a3 = _mm512_loadu_ps(a_ptr.add(48));
    let a4 = _mm512_loadu_ps(a_ptr.add(64));
    let a5 = _mm512_loadu_ps(a_ptr.add(80));
    let a6 = _mm512_loadu_ps(a_ptr.add(96));
    let a7 = _mm512_loadu_ps(a_ptr.add(112));

    let b0 = _mm512_loadu_ps(b_ptr);
    let b1 = _mm512_loadu_ps(b_ptr.add(16));
    let b2 = _mm512_loadu_ps(b_ptr.add(32));
    let b3 = _mm512_loadu_ps(b_ptr.add(48));
    let b4 = _mm512_loadu_ps(b_ptr.add(64));
    let b5 = _mm512_loadu_ps(b_ptr.add(80));
    let b6 = _mm512_loadu_ps(b_ptr.add(96));
    let b7 = _mm512_loadu_ps(b_ptr.add(112));

    let d0 = _mm512_sub_ps(a0, b0);
    let d1 = _mm512_sub_ps(a1, b1);
    let d2 = _mm512_sub_ps(a2, b2);
    let d3 = _mm512_sub_ps(a3, b3);
    let d4 = _mm512_sub_ps(a4, b4);
    let d5 = _mm512_sub_ps(a5, b5);
    let d6 = _mm512_sub_ps(a6, b6);
    let d7 = _mm512_sub_ps(a7, b7);

    let mut sum = _mm512_mul_ps(d0, d0);
    sum = _mm512_fmadd_ps(d1, d1, sum);
    sum = _mm512_fmadd_ps(d2, d2, sum);
    sum = _mm512_fmadd_ps(d3, d3, sum);
    sum = _mm512_fmadd_ps(d4, d4, sum);
    sum = _mm512_fmadd_ps(d5, d5, sum);
    sum = _mm512_fmadd_ps(d6, d6, sum);
    sum = _mm512_fmadd_ps(d7, d7, sum);

    _mm512_reduce_add_ps(sum) as f64
}
