use std::arch::x86_64::*;

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    (l2_distance_sq_f32(a, b) as f64).sqrt()
}

#[inline]
pub fn l2_distance_sq_f32(a: &[f32], b: &[f32]) -> f32 {
    unsafe { l2_sq_impl(a.as_ptr(), b.as_ptr(), a.len()) }
}

/// Compute L2 squared distance. Works with AVX2+FMA.
/// When called from a target_feature("avx2,fma") function, this gets inlined.
#[inline(always)]
pub unsafe fn l2_sq_impl(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();

    let mut i = 0usize;
    // Process 16 floats per iteration (2 registers)
    while i + 16 <= n {
        let va0 = _mm256_loadu_ps(a.add(i));
        let vb0 = _mm256_loadu_ps(b.add(i));
        let d0 = _mm256_sub_ps(va0, vb0);
        s0 = _mm256_fmadd_ps(d0, d0, s0);

        let va1 = _mm256_loadu_ps(a.add(i + 8));
        let vb1 = _mm256_loadu_ps(b.add(i + 8));
        let d1 = _mm256_sub_ps(va1, vb1);
        s1 = _mm256_fmadd_ps(d1, d1, s1);

        i += 16;
    }

    let sum = _mm256_add_ps(s0, s1);
    let hi = _mm256_extractf128_ps(sum, 1);
    let lo = _mm256_castps256_ps128(sum);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehdup_ps(s));
    let s = _mm_add_ss(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(s)
}
