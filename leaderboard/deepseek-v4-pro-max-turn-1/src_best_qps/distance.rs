use std::arch::x86_64::*;

/// Compute squared L2 distance between two 128-dimensional float32 vectors.
#[inline(never)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);
    unsafe { l2_distance_avx512(a, b) }
}

#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();

    let a_ptr = a.as_ptr() as *const f32;
    let b_ptr = b.as_ptr() as *const f32;

    for i in (0..128).step_by(32) {
        let a0 = _mm512_loadu_ps(a_ptr.add(i));
        let b0 = _mm512_loadu_ps(b_ptr.add(i));
        let a1 = _mm512_loadu_ps(a_ptr.add(i + 16));
        let b1 = _mm512_loadu_ps(b_ptr.add(i + 16));

        let diff0 = _mm512_sub_ps(a0, b0);
        let diff1 = _mm512_sub_ps(a1, b1);

        sum0 = _mm512_fmadd_ps(diff0, diff0, sum0);
        sum1 = _mm512_fmadd_ps(diff1, diff1, sum1);
    }

    let sum = _mm512_add_ps(sum0, sum1);
    _mm512_reduce_add_ps(sum) as f64
}
