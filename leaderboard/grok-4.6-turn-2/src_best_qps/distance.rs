#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_squared(a, b).sqrt() as f64
}

#[inline(always)]
pub fn l2_squared(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 128 && is_x86_feature_detected!("avx512f") {
        unsafe { l2_squared_avx512(a.as_ptr(), b.as_ptr()) }
    } else if n == 128 && is_x86_feature_detected!("avx2") {
        unsafe { l2_squared_avx2(a.as_ptr(), b.as_ptr()) }
    } else {
        l2_squared_scalar(a, b)
    }
}

#[inline(always)]
pub fn l2_squared_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= n {
        let d0 = a[i] - b[i];
        let d1 = a[i + 1] - b[i + 1];
        let d2 = a[i + 2] - b[i + 2];
        let d3 = a[i + 3] - b[i + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
        i += 4;
    }
    while i < n {
        let d = a[i] - b[i];
        s0 += d * d;
        i += 1;
    }
    s0 + s1 + s2 + s3
}

#[target_feature(enable = "avx512f")]
#[inline]
pub unsafe fn l2_squared_avx512(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let d0 = _mm512_sub_ps(_mm512_loadu_ps(a), _mm512_loadu_ps(b));
    let d1 = _mm512_sub_ps(_mm512_loadu_ps(a.add(16)), _mm512_loadu_ps(b.add(16)));
    let d2 = _mm512_sub_ps(_mm512_loadu_ps(a.add(32)), _mm512_loadu_ps(b.add(32)));
    let d3 = _mm512_sub_ps(_mm512_loadu_ps(a.add(48)), _mm512_loadu_ps(b.add(48)));
    let d4 = _mm512_sub_ps(_mm512_loadu_ps(a.add(64)), _mm512_loadu_ps(b.add(64)));
    let d5 = _mm512_sub_ps(_mm512_loadu_ps(a.add(80)), _mm512_loadu_ps(b.add(80)));
    let d6 = _mm512_sub_ps(_mm512_loadu_ps(a.add(96)), _mm512_loadu_ps(b.add(96)));
    let d7 = _mm512_sub_ps(_mm512_loadu_ps(a.add(112)), _mm512_loadu_ps(b.add(112)));
    let mut a0 = _mm512_mul_ps(d0, d0);
    let mut a1 = _mm512_mul_ps(d1, d1);
    let mut a2 = _mm512_mul_ps(d2, d2);
    let mut a3 = _mm512_mul_ps(d3, d3);
    a0 = _mm512_fmadd_ps(d4, d4, a0);
    a1 = _mm512_fmadd_ps(d5, d5, a1);
    a2 = _mm512_fmadd_ps(d6, d6, a2);
    a3 = _mm512_fmadd_ps(d7, d7, a3);
    a0 = _mm512_add_ps(a0, a1);
    a2 = _mm512_add_ps(a2, a3);
    a0 = _mm512_add_ps(a0, a2);
    _mm512_reduce_add_ps(a0)
}

#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn l2_squared_avx2(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    for i in 0..8 {
        let va0 = _mm256_loadu_ps(a.add(i * 16));
        let vb0 = _mm256_loadu_ps(b.add(i * 16));
        let va1 = _mm256_loadu_ps(a.add(i * 16 + 8));
        let vb1 = _mm256_loadu_ps(b.add(i * 16 + 8));
        let d0 = _mm256_sub_ps(va0, vb0);
        let d1 = _mm256_sub_ps(va1, vb1);
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(acc0, 1);
    let lo = _mm256_castps256_ps128(acc0);
    let sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum);
    let sums = _mm_add_ps(sum, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let sums2 = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(sums2)
}

/// Full L2^2 with query preloaded into 8 AVX-512 registers. 4 independent accs.
#[target_feature(enable = "avx512f")]
#[inline]
pub unsafe fn l2_squared_qregs(
    q0: std::arch::x86_64::__m512,
    q1: std::arch::x86_64::__m512,
    q2: std::arch::x86_64::__m512,
    q3: std::arch::x86_64::__m512,
    q4: std::arch::x86_64::__m512,
    q5: std::arch::x86_64::__m512,
    q6: std::arch::x86_64::__m512,
    q7: std::arch::x86_64::__m512,
    b: *const f32,
) -> f32 {
    use std::arch::x86_64::*;
    let d0 = _mm512_sub_ps(q0, _mm512_loadu_ps(b));
    let d1 = _mm512_sub_ps(q1, _mm512_loadu_ps(b.add(16)));
    let d2 = _mm512_sub_ps(q2, _mm512_loadu_ps(b.add(32)));
    let d3 = _mm512_sub_ps(q3, _mm512_loadu_ps(b.add(48)));
    let d4 = _mm512_sub_ps(q4, _mm512_loadu_ps(b.add(64)));
    let d5 = _mm512_sub_ps(q5, _mm512_loadu_ps(b.add(80)));
    let d6 = _mm512_sub_ps(q6, _mm512_loadu_ps(b.add(96)));
    let d7 = _mm512_sub_ps(q7, _mm512_loadu_ps(b.add(112)));
    let mut a0 = _mm512_mul_ps(d0, d0);
    let mut a1 = _mm512_mul_ps(d1, d1);
    let mut a2 = _mm512_mul_ps(d2, d2);
    let mut a3 = _mm512_mul_ps(d3, d3);
    a0 = _mm512_fmadd_ps(d4, d4, a0);
    a1 = _mm512_fmadd_ps(d5, d5, a1);
    a2 = _mm512_fmadd_ps(d6, d6, a2);
    a3 = _mm512_fmadd_ps(d7, d7, a3);
    a0 = _mm512_add_ps(a0, a1);
    a2 = _mm512_add_ps(a2, a3);
    _mm512_reduce_add_ps(_mm512_add_ps(a0, a2))
}

/// First 64 dims of L2^2 (for early reject).
#[target_feature(enable = "avx512f")]
#[inline]
pub unsafe fn l2_partial64_qregs(
    q0: std::arch::x86_64::__m512,
    q1: std::arch::x86_64::__m512,
    q2: std::arch::x86_64::__m512,
    q3: std::arch::x86_64::__m512,
    b: *const f32,
) -> f32 {
    use std::arch::x86_64::*;
    let d0 = _mm512_sub_ps(q0, _mm512_loadu_ps(b));
    let d1 = _mm512_sub_ps(q1, _mm512_loadu_ps(b.add(16)));
    let d2 = _mm512_sub_ps(q2, _mm512_loadu_ps(b.add(32)));
    let d3 = _mm512_sub_ps(q3, _mm512_loadu_ps(b.add(48)));
    let mut a0 = _mm512_mul_ps(d0, d0);
    let mut a1 = _mm512_mul_ps(d1, d1);
    a0 = _mm512_fmadd_ps(d2, d2, a0);
    a1 = _mm512_fmadd_ps(d3, d3, a1);
    _mm512_reduce_add_ps(_mm512_add_ps(a0, a1))
}

/// Remaining 64 dims of L2^2.
#[target_feature(enable = "avx512f")]
#[inline]
pub unsafe fn l2_tail64_qregs(
    q4: std::arch::x86_64::__m512,
    q5: std::arch::x86_64::__m512,
    q6: std::arch::x86_64::__m512,
    q7: std::arch::x86_64::__m512,
    b: *const f32,
) -> f32 {
    use std::arch::x86_64::*;
    let d4 = _mm512_sub_ps(q4, _mm512_loadu_ps(b.add(64)));
    let d5 = _mm512_sub_ps(q5, _mm512_loadu_ps(b.add(80)));
    let d6 = _mm512_sub_ps(q6, _mm512_loadu_ps(b.add(96)));
    let d7 = _mm512_sub_ps(q7, _mm512_loadu_ps(b.add(112)));
    let mut a0 = _mm512_mul_ps(d4, d4);
    let mut a1 = _mm512_mul_ps(d5, d5);
    a0 = _mm512_fmadd_ps(d6, d6, a0);
    a1 = _mm512_fmadd_ps(d7, d7, a1);
    _mm512_reduce_add_ps(_mm512_add_ps(a0, a1))
}
