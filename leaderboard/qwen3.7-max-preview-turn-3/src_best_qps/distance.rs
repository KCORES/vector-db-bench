use std::arch::x86_64::*;

/// Compute L2 (squared) distance between two 128-dim f32 vectors using AVX-512.
/// Returns the squared L2 distance (avoids sqrt for comparison purposes).
#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);
    unsafe { l2_distance_avx512(a, b) }
}

/// Squared L2 distance — used internally where we know the dimension is 128.
#[inline]
pub fn l2_distance_sq(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);
    unsafe { l2_distance_sq_avx512(a, b) }
}

#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let sq = l2_distance_sq_avx512(a, b);
    (sq as f64).sqrt()
}

/// Compute squared L2 distance using AVX-512. Processes 128 floats = 8 registers of 16 floats.
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_sq_avx512(a: &[f32], b: &[f32]) -> f32 {
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    let mut sum2 = _mm512_setzero_ps();
    let mut sum3 = _mm512_setzero_ps();

    // Unroll by 4: process 64 floats per iteration, 2 iterations for 128 floats
    // Actually let's just do 8 iterations of 16 floats each, with 4-way unrolling
    macro_rules! step {
        ($sum:ident, $off:expr) => {
            let va = _mm512_loadu_ps(a_ptr.add($off));
            let vb = _mm512_loadu_ps(b_ptr.add($off));
            let diff = _mm512_sub_ps(va, vb);
            $sum = _mm512_fmadd_ps(diff, diff, $sum);
        };
    }

    step!(sum0, 0);
    step!(sum1, 16);
    step!(sum2, 32);
    step!(sum3, 48);
    step!(sum0, 64);
    step!(sum1, 80);
    step!(sum2, 96);
    step!(sum3, 112);

    let s01 = _mm512_add_ps(sum0, sum1);
    let s23 = _mm512_add_ps(sum2, sum3);
    let s = _mm512_add_ps(s01, s23);

    _mm512_reduce_add_ps(s)
}

/// Batch compute squared L2 distances from query to a slice of vectors stored contiguously.
/// `vectors` has length `n * 128`. Writes results to `out[0..n]`.
#[inline]
pub fn batch_l2_distance_sq(query: &[f32], vectors: &[f32], out: &mut [f32]) {
    debug_assert_eq!(query.len(), 128);
    debug_assert_eq!(vectors.len() % 128, 0);
    let n = vectors.len() / 128;
    debug_assert!(out.len() >= n);

    unsafe {
        for i in 0..n {
            out[i] = l2_distance_sq_avx512(query, &vectors[i * 128..(i + 1) * 128]);
        }
    }
}
