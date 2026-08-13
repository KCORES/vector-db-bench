use core::arch::x86_64::*;

/// Compute L2 squared distance between two 128-dimensional f32 vectors.
/// Uses AVX-512 via #[target_feature]. When called from another #[target_feature(enable = "avx512f")]
/// function, no xsave/xrstor overhead is incurred.
#[target_feature(enable = "avx512f")]
pub unsafe fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);

    // Process 8 groups of 16 floats each using AVX-512
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    let mut acc4 = _mm512_setzero_ps();
    let mut acc5 = _mm512_setzero_ps();
    let mut acc6 = _mm512_setzero_ps();
    let mut acc7 = _mm512_setzero_ps();

    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    let va0 = _mm512_loadu_ps(a_ptr.add(0));
    let vb0 = _mm512_loadu_ps(b_ptr.add(0));
    let diff0 = _mm512_sub_ps(va0, vb0);
    acc0 = _mm512_fmadd_ps(diff0, diff0, acc0);

    let va1 = _mm512_loadu_ps(a_ptr.add(16));
    let vb1 = _mm512_loadu_ps(b_ptr.add(16));
    let diff1 = _mm512_sub_ps(va1, vb1);
    acc1 = _mm512_fmadd_ps(diff1, diff1, acc1);

    let va2 = _mm512_loadu_ps(a_ptr.add(32));
    let vb2 = _mm512_loadu_ps(b_ptr.add(32));
    let diff2 = _mm512_sub_ps(va2, vb2);
    acc2 = _mm512_fmadd_ps(diff2, diff2, acc2);

    let va3 = _mm512_loadu_ps(a_ptr.add(48));
    let vb3 = _mm512_loadu_ps(b_ptr.add(48));
    let diff3 = _mm512_sub_ps(va3, vb3);
    acc3 = _mm512_fmadd_ps(diff3, diff3, acc3);

    let va4 = _mm512_loadu_ps(a_ptr.add(64));
    let vb4 = _mm512_loadu_ps(b_ptr.add(64));
    let diff4 = _mm512_sub_ps(va4, vb4);
    acc4 = _mm512_fmadd_ps(diff4, diff4, acc4);

    let va5 = _mm512_loadu_ps(a_ptr.add(80));
    let vb5 = _mm512_loadu_ps(b_ptr.add(80));
    let diff5 = _mm512_sub_ps(va5, vb5);
    acc5 = _mm512_fmadd_ps(diff5, diff5, acc5);

    let va6 = _mm512_loadu_ps(a_ptr.add(96));
    let vb6 = _mm512_loadu_ps(b_ptr.add(96));
    let diff6 = _mm512_sub_ps(va6, vb6);
    acc6 = _mm512_fmadd_ps(diff6, diff6, acc6);

    let va7 = _mm512_loadu_ps(a_ptr.add(112));
    let vb7 = _mm512_loadu_ps(b_ptr.add(112));
    let diff7 = _mm512_sub_ps(va7, vb7);
    acc7 = _mm512_fmadd_ps(diff7, diff7, acc7);

    // Combine all accumulators
    let sum01 = _mm512_add_ps(acc0, acc1);
    let sum23 = _mm512_add_ps(acc2, acc3);
    let sum45 = _mm512_add_ps(acc4, acc5);
    let sum67 = _mm512_add_ps(acc6, acc7);
    let sum0123 = _mm512_add_ps(sum01, sum23);
    let sum4567 = _mm512_add_ps(sum45, sum67);
    let total = _mm512_add_ps(sum0123, sum4567);

    // Horizontal sum of the 16 float lanes
    let result = _mm512_reduce_add_ps(total);
    result as f64
}
