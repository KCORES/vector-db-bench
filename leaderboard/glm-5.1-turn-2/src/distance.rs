use std::arch::x86_64::*;

#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    let sq = l2_distance_sq(a, b);
    (sq as f64).sqrt()
}

#[inline]
pub fn l2_distance_sq(a: &[f32], b: &[f32]) -> f32 {
    if is_x86_feature_detected!("avx512f") {
        unsafe { l2_distance_sq_avx512(a, b) }
    } else {
        l2_distance_sq_scalar(a, b)
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn l2_distance_sq_avx512(a: &[f32], b: &[f32]) -> f32 {
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0;

    // Process 32 floats at a time (2 AVX-512 registers) for ILP
    while i + 32 <= n {
        let a0 = _mm512_loadu_ps(pa.add(i));
        let a1 = _mm512_loadu_ps(pa.add(i + 16));
        let b0 = _mm512_loadu_ps(pb.add(i));
        let b1 = _mm512_loadu_ps(pb.add(i + 16));
        let d0 = _mm512_sub_ps(a0, b0);
        let d1 = _mm512_sub_ps(a1, b1);
        sum0 = _mm512_fmadd_ps(d0, d0, sum0);
        sum1 = _mm512_fmadd_ps(d1, d1, sum1);
        i += 32;
    }
    sum0 = _mm512_add_ps(sum0, sum1);

    // Handle remaining 16 floats
    while i + 16 <= n {
        let av = _mm512_loadu_ps(pa.add(i));
        let bv = _mm512_loadu_ps(pb.add(i));
        let d = _mm512_sub_ps(av, bv);
        sum0 = _mm512_fmadd_ps(d, d, sum0);
        i += 16;
    }

    let mut result = _mm512_reduce_add_ps(sum0);
    while i < n {
        let d = *pa.add(i) - *pb.add(i);
        result += d * d;
        i += 1;
    }
    result
}

#[inline]
fn l2_distance_sq_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y) * (x - y))
        .sum()
}
