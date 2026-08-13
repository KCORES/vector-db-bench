#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// AVX-512 L2 distance for 128-dimensional float32 vectors.
/// Unrolled and tree-reduced for maximum throughput.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_avx512_128(a: *const f32, b: *const f32) -> f64 {
    let va0 = _mm512_loadu_ps(a);
    let vb0 = _mm512_loadu_ps(b);
    let acc0 = _mm512_mul_ps(_mm512_sub_ps(va0, vb0), _mm512_sub_ps(va0, vb0));

    let va1 = _mm512_loadu_ps(a.add(16));
    let vb1 = _mm512_loadu_ps(b.add(16));
    let acc1 = _mm512_mul_ps(_mm512_sub_ps(va1, vb1), _mm512_sub_ps(va1, vb1));

    let va2 = _mm512_loadu_ps(a.add(32));
    let vb2 = _mm512_loadu_ps(b.add(32));
    let acc2 = _mm512_mul_ps(_mm512_sub_ps(va2, vb2), _mm512_sub_ps(va2, vb2));

    let va3 = _mm512_loadu_ps(a.add(48));
    let vb3 = _mm512_loadu_ps(b.add(48));
    let acc3 = _mm512_mul_ps(_mm512_sub_ps(va3, vb3), _mm512_sub_ps(va3, vb3));

    let va4 = _mm512_loadu_ps(a.add(64));
    let vb4 = _mm512_loadu_ps(b.add(64));
    let acc4 = _mm512_mul_ps(_mm512_sub_ps(va4, vb4), _mm512_sub_ps(va4, vb4));

    let va5 = _mm512_loadu_ps(a.add(80));
    let vb5 = _mm512_loadu_ps(b.add(80));
    let acc5 = _mm512_mul_ps(_mm512_sub_ps(va5, vb5), _mm512_sub_ps(va5, vb5));

    let va6 = _mm512_loadu_ps(a.add(96));
    let vb6 = _mm512_loadu_ps(b.add(96));
    let acc6 = _mm512_mul_ps(_mm512_sub_ps(va6, vb6), _mm512_sub_ps(va6, vb6));

    let va7 = _mm512_loadu_ps(a.add(112));
    let vb7 = _mm512_loadu_ps(b.add(112));
    let acc7 = _mm512_mul_ps(_mm512_sub_ps(va7, vb7), _mm512_sub_ps(va7, vb7));

    // Tree reduction
    let s01 = _mm512_add_ps(acc0, acc1);
    let s23 = _mm512_add_ps(acc2, acc3);
    let s45 = _mm512_add_ps(acc4, acc5);
    let s67 = _mm512_add_ps(acc6, acc7);
    let s0123 = _mm512_add_ps(s01, s23);
    let s4567 = _mm512_add_ps(s45, s67);
    let sum = _mm512_add_ps(s0123, s4567);

    // Horizontal sum of 16 floats
    let mut arr = [0f32; 16];
    _mm512_storeu_ps(arr.as_mut_ptr(), sum);
    arr.iter().map(|v| *v as f64).sum()
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn l2_distance_avx512_128(_a: *const f32, _b: *const f32) -> f64 {
    unimplemented!("AVX-512 only available on x86_64")
}

/// Fallback L2 distance for non-128-dim vectors.
#[inline(always)]
fn l2_distance_fallback(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = *x - *y;
            (d * d) as f64
        })
        .sum()
}

/// Public entry point for L2 distance computation.
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());

    #[cfg(target_arch = "x86_64")]
    {
        if a.len() == 128 && is_x86_feature_detected!("avx512f") {
            unsafe {
                return l2_distance_avx512_128(a.as_ptr(), b.as_ptr());
            }
        }
    }

    l2_distance_fallback(a, b)
}

/// Unsafe version using raw pointers for maximum performance in hot loops.
/// Caller must ensure AVX-512 is available and lengths are 128.
#[inline]
pub unsafe fn l2_distance_raw(a: *const f32, b: *const f32) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        l2_distance_avx512_128(a, b)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        unimplemented!()
    }
}