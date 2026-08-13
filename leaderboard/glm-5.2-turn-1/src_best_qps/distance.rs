use std::arch::x86_64::*;

/// Compute L2 (Euclidean) distance between two vectors.
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_distance_sq(a, b).sqrt() as f64
}

/// Compute squared L2 distance between two vectors (no sqrt).
#[inline]
pub fn l2_distance_sq(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    unsafe {
        if is_x86_feature_detected!("avx512f") {
            l2_distance_sq_avx512(a, b)
        } else {
            l2_distance_sq_scalar(a, b)
        }
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn l2_distance_sq_avx512(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();

    let mut i = 0isize;
    let aptr = a.as_ptr();
    let bptr = b.as_ptr();

    // Process 32 floats (2 AVX-512 registers) per iteration for ILP
    while i + 32 <= n as isize {
        let va0 = _mm512_loadu_ps(aptr.offset(i));
        let vb0 = _mm512_loadu_ps(bptr.offset(i));
        let d0 = _mm512_sub_ps(va0, vb0);
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);

        let va1 = _mm512_loadu_ps(aptr.offset(i + 16));
        let vb1 = _mm512_loadu_ps(bptr.offset(i + 16));
        let d1 = _mm512_sub_ps(va1, vb1);
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);

        i += 32;
    }

    // Handle remaining 16-float chunk
    while i + 16 <= n as isize {
        let va = _mm512_loadu_ps(aptr.offset(i));
        let vb = _mm512_loadu_ps(bptr.offset(i));
        let d = _mm512_sub_ps(va, vb);
        acc0 = _mm512_fmadd_ps(d, d, acc0);
        i += 16;
    }

    let sum = _mm512_add_ps(acc0, acc1);
    let mut result = _mm512_reduce_add_ps(sum);

    // Scalar tail
    while i < n as isize {
        let d = *aptr.offset(i) - *bptr.offset(i);
        result += d * d;
        i += 1;
    }

    result
}

#[inline]
fn l2_distance_sq_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}
