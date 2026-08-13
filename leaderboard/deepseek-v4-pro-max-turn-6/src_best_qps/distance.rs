#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Compute squared L2 (Euclidean) distance between two 128-dimensional float32 vectors.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);
    unsafe { l2_distance_avx512(a, b) }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = x - y;
            (d * d) as f64
        })
        .sum()
}

/// AVX-512 optimized L2 distance: 128 f32 values.
/// 4x unrolled to maximize instruction-level parallelism.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    // Load 4 chunks of 16 f32s at once (64 f32s = 256 bytes per batch)
    let va0 = _mm512_loadu_ps(pa.add(0));
    let vb0 = _mm512_loadu_ps(pb.add(0));
    let va1 = _mm512_loadu_ps(pa.add(16));
    let vb1 = _mm512_loadu_ps(pb.add(16));
    let va2 = _mm512_loadu_ps(pa.add(32));
    let vb2 = _mm512_loadu_ps(pb.add(32));
    let va3 = _mm512_loadu_ps(pa.add(48));
    let vb3 = _mm512_loadu_ps(pb.add(48));

    let diff0 = _mm512_sub_ps(va0, vb0);
    let diff1 = _mm512_sub_ps(va1, vb1);
    let diff2 = _mm512_sub_ps(va2, vb2);
    let diff3 = _mm512_sub_ps(va3, vb3);

    let mut sum0 = _mm512_mul_ps(diff0, diff0);
    let mut sum1 = _mm512_mul_ps(diff1, diff1);
    let mut sum2 = _mm512_mul_ps(diff2, diff2);
    let mut sum3 = _mm512_mul_ps(diff3, diff3);

    // Next 64 f32s (indices 64..128)
    let va0 = _mm512_loadu_ps(pa.add(64));
    let vb0 = _mm512_loadu_ps(pb.add(64));
    let va1 = _mm512_loadu_ps(pa.add(80));
    let vb1 = _mm512_loadu_ps(pb.add(80));
    let va2 = _mm512_loadu_ps(pa.add(96));
    let vb2 = _mm512_loadu_ps(pb.add(96));
    let va3 = _mm512_loadu_ps(pa.add(112));
    let vb3 = _mm512_loadu_ps(pb.add(112));

    let diff0 = _mm512_sub_ps(va0, vb0);
    let diff1 = _mm512_sub_ps(va1, vb1);
    let diff2 = _mm512_sub_ps(va2, vb2);
    let diff3 = _mm512_sub_ps(va3, vb3);

    sum0 = _mm512_fmadd_ps(diff0, diff0, sum0);
    sum1 = _mm512_fmadd_ps(diff1, diff1, sum1);
    sum2 = _mm512_fmadd_ps(diff2, diff2, sum2);
    sum3 = _mm512_fmadd_ps(diff3, diff3, sum3);

    // Combine all 4 accumulators
    let sum01 = _mm512_add_ps(sum0, sum1);
    let sum23 = _mm512_add_ps(sum2, sum3);
    let sum = _mm512_add_ps(sum01, sum23);

    _mm512_reduce_add_ps(sum) as f64
}
