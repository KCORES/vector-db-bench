use std::arch::x86_64::*;

/// Compute squared L2 distance. Non-inline version for search path.
#[inline(never)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    unsafe {
        let mut sum0 = _mm512_setzero_ps();
        let mut sum1 = _mm512_setzero_ps();
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        for i in (0..128).step_by(32) {
            let va0 = _mm512_loadu_ps(a_ptr.add(i));
            let vb0 = _mm512_loadu_ps(b_ptr.add(i));
            let va1 = _mm512_loadu_ps(a_ptr.add(i + 16));
            let vb1 = _mm512_loadu_ps(b_ptr.add(i + 16));
            let diff0 = _mm512_sub_ps(va0, vb0);
            let diff1 = _mm512_sub_ps(va1, vb1);
            sum0 = _mm512_fmadd_ps(diff0, diff0, sum0);
            sum1 = _mm512_fmadd_ps(diff1, diff1, sum1);
        }
        let sum = _mm512_add_ps(sum0, sum1);
        _mm512_reduce_add_ps(sum) as f64
    }
}

/// Plain Rust version for build phase - compiler can auto-vectorize
#[inline(always)]
pub fn l2_distance_plain(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0f32;
    for i in 0..128 {
        let diff = a[i] - b[i];
        sum += diff * diff;
    }
    sum as f64
}
