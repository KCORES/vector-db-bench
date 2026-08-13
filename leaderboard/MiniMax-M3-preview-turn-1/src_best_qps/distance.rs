use std::arch::x86_64::*;

/// Compute squared L2 (Euclidean) distance between two f32 vectors.
/// Uses AVX-512 intrinsics when available for maximum throughput.
#[inline]
pub fn l2_distance_sq(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    debug_assert_eq!(len, b.len());

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            unsafe {
                return l2_distance_sq_avx512(a.as_ptr(), b.as_ptr(), len);
            }
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                return l2_distance_sq_avx2(a.as_ptr(), b.as_ptr(), len);
            }
        }
    }

    l2_distance_sq_scalar(a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_sq_avx512(a_ptr: *const f32, b_ptr: *const f32, len: usize) -> f32 {
    // Fast path: exactly 128 floats (the benchmark case)
    if len == 128 {
        let va0 = _mm512_loadu_ps(a_ptr);
        let vb0 = _mm512_loadu_ps(b_ptr);
        let va1 = _mm512_loadu_ps(a_ptr.add(16));
        let vb1 = _mm512_loadu_ps(b_ptr.add(16));
        let va2 = _mm512_loadu_ps(a_ptr.add(32));
        let vb2 = _mm512_loadu_ps(b_ptr.add(32));
        let va3 = _mm512_loadu_ps(a_ptr.add(48));
        let vb3 = _mm512_loadu_ps(b_ptr.add(48));
        let va4 = _mm512_loadu_ps(a_ptr.add(64));
        let vb4 = _mm512_loadu_ps(b_ptr.add(64));
        let va5 = _mm512_loadu_ps(a_ptr.add(80));
        let vb5 = _mm512_loadu_ps(b_ptr.add(80));
        let va6 = _mm512_loadu_ps(a_ptr.add(96));
        let vb6 = _mm512_loadu_ps(b_ptr.add(96));
        let va7 = _mm512_loadu_ps(a_ptr.add(112));
        let vb7 = _mm512_loadu_ps(b_ptr.add(112));

        let d0 = _mm512_sub_ps(va0, vb0);
        let d1 = _mm512_sub_ps(va1, vb1);
        let d2 = _mm512_sub_ps(va2, vb2);
        let d3 = _mm512_sub_ps(va3, vb3);
        let d4 = _mm512_sub_ps(va4, vb4);
        let d5 = _mm512_sub_ps(va5, vb5);
        let d6 = _mm512_sub_ps(va6, vb6);
        let d7 = _mm512_sub_ps(va7, vb7);

        let acc0 = _mm512_fmadd_ps(d0, d0, _mm512_setzero_ps());
        let acc1 = _mm512_fmadd_ps(d1, d1, _mm512_setzero_ps());
        let acc2 = _mm512_fmadd_ps(d2, d2, _mm512_setzero_ps());
        let acc3 = _mm512_fmadd_ps(d3, d3, _mm512_setzero_ps());
        let acc4 = _mm512_fmadd_ps(d4, d4, _mm512_setzero_ps());
        let acc5 = _mm512_fmadd_ps(d5, d5, _mm512_setzero_ps());
        let acc6 = _mm512_fmadd_ps(d6, d6, _mm512_setzero_ps());
        let acc7 = _mm512_fmadd_ps(d7, d7, _mm512_setzero_ps());

        // Reduction tree
        let sum01 = _mm512_add_ps(acc0, acc1);
        let sum23 = _mm512_add_ps(acc2, acc3);
        let sum45 = _mm512_add_ps(acc4, acc5);
        let sum67 = _mm512_add_ps(acc6, acc7);
        let sum0123 = _mm512_add_ps(sum01, sum23);
        let sum4567 = _mm512_add_ps(sum45, sum67);
        let total = _mm512_add_ps(sum0123, sum4567);

        // Horizontal sum via store+add
        let mut buf = [0.0f32; 16];
        _mm512_storeu_ps(buf.as_mut_ptr(), total);
        let mut sum: f32 = 0.0;
        for &x in &buf {
            sum += x;
        }
        return sum;
    }

    // General path: unroll 4x for ILP
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();

    let chunks4 = len / 64;
    for i in 0..chunks4 {
        let base = i * 64;
        let va0 = _mm512_loadu_ps(a_ptr.add(base));
        let vb0 = _mm512_loadu_ps(b_ptr.add(base));
        let va1 = _mm512_loadu_ps(a_ptr.add(base + 16));
        let vb1 = _mm512_loadu_ps(b_ptr.add(base + 16));
        let va2 = _mm512_loadu_ps(a_ptr.add(base + 32));
        let vb2 = _mm512_loadu_ps(b_ptr.add(base + 32));
        let va3 = _mm512_loadu_ps(a_ptr.add(base + 48));
        let vb3 = _mm512_loadu_ps(b_ptr.add(base + 48));

        let d0 = _mm512_sub_ps(va0, vb0);
        let d1 = _mm512_sub_ps(va1, vb1);
        let d2 = _mm512_sub_ps(va2, vb2);
        let d3 = _mm512_sub_ps(va3, vb3);

        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);
        acc2 = _mm512_fmadd_ps(d2, d2, acc2);
        acc3 = _mm512_fmadd_ps(d3, d3, acc3);
    }

    let processed = chunks4 * 64;
    let remaining = (len - processed) / 16;
    for i in 0..remaining {
        let base = processed + i * 16;
        let va = _mm512_loadu_ps(a_ptr.add(base));
        let vb = _mm512_loadu_ps(b_ptr.add(base));
        let d = _mm512_sub_ps(va, vb);
        acc0 = _mm512_fmadd_ps(d, d, acc0);
    }

    acc0 = _mm512_add_ps(acc0, acc1);
    acc2 = _mm512_add_ps(acc2, acc3);
    acc0 = _mm512_add_ps(acc0, acc2);

    let mut buf = [0.0f32; 16];
    _mm512_storeu_ps(buf.as_mut_ptr(), acc0);
    let mut sum: f32 = 0.0;
    for &x in &buf {
        sum += x;
    }

    let done = processed + remaining * 16;
    for i in done..len {
        let d = *a_ptr.add(i) - *b_ptr.add(i);
        sum += d * d;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn l2_distance_sq_avx2(a_ptr: *const f32, b_ptr: *const f32, len: usize) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let chunks4 = len / 32;

    for i in 0..chunks4 {
        let base = i * 32;
        let va0 = _mm256_loadu_ps(a_ptr.add(base));
        let vb0 = _mm256_loadu_ps(b_ptr.add(base));
        let va1 = _mm256_loadu_ps(a_ptr.add(base + 8));
        let vb1 = _mm256_loadu_ps(b_ptr.add(base + 8));
        let va2 = _mm256_loadu_ps(a_ptr.add(base + 16));
        let vb2 = _mm256_loadu_ps(b_ptr.add(base + 16));
        let va3 = _mm256_loadu_ps(a_ptr.add(base + 24));
        let vb3 = _mm256_loadu_ps(b_ptr.add(base + 24));
        let d0 = _mm256_sub_ps(va0, vb0);
        let d1 = _mm256_sub_ps(va1, vb1);
        let d2 = _mm256_sub_ps(va2, vb2);
        let d3 = _mm256_sub_ps(va3, vb3);
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
        acc2 = _mm256_fmadd_ps(d2, d2, acc2);
        acc3 = _mm256_fmadd_ps(d3, d3, acc3);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    acc2 = _mm256_add_ps(acc2, acc3);
    acc0 = _mm256_add_ps(acc0, acc2);

    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), acc0);
    let mut sum: f32 = buf.iter().sum();

    let done = chunks4 * 32;
    for i in done..len {
        let d = *a_ptr.add(i) - *b_ptr.add(i);
        sum += d * d;
    }
    sum
}

#[inline]
fn l2_distance_sq_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum
}

/// Compute L2 (Euclidean) distance between two f32 vectors.
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    (l2_distance_sq(a, b) as f64).sqrt()
}
