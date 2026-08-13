#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Compute L2 distance between two vectors.
#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if is_x86_feature_detected!("avx512f") {
            return l2_distance_avx512(a, b);
        }
    }
    l2_distance_scalar(a, b)
}

#[inline]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    let mut s0 = _mm512_setzero_ps();
    let mut s1 = _mm512_setzero_ps();
    let mut s2 = _mm512_setzero_ps();
    let mut s3 = _mm512_setzero_ps();

    let a0 = _mm512_loadu_ps(ap);
    let b0 = _mm512_loadu_ps(bp);
    let d0 = _mm512_sub_ps(a0, b0);
    s0 = _mm512_fmadd_ps(d0, d0, s0);

    let a1 = _mm512_loadu_ps(ap.add(16));
    let b1 = _mm512_loadu_ps(bp.add(16));
    let d1 = _mm512_sub_ps(a1, b1);
    s1 = _mm512_fmadd_ps(d1, d1, s1);

    let a2 = _mm512_loadu_ps(ap.add(32));
    let b2 = _mm512_loadu_ps(bp.add(32));
    let d2 = _mm512_sub_ps(a2, b2);
    s2 = _mm512_fmadd_ps(d2, d2, s2);

    let a3 = _mm512_loadu_ps(ap.add(48));
    let b3 = _mm512_loadu_ps(bp.add(48));
    let d3 = _mm512_sub_ps(a3, b3);
    s3 = _mm512_fmadd_ps(d3, d3, s3);

    let a4 = _mm512_loadu_ps(ap.add(64));
    let b4 = _mm512_loadu_ps(bp.add(64));
    let d4 = _mm512_sub_ps(a4, b4);
    s0 = _mm512_fmadd_ps(d4, d4, s0);

    let a5 = _mm512_loadu_ps(ap.add(80));
    let b5 = _mm512_loadu_ps(bp.add(80));
    let d5 = _mm512_sub_ps(a5, b5);
    s1 = _mm512_fmadd_ps(d5, d5, s1);

    let a6 = _mm512_loadu_ps(ap.add(96));
    let b6 = _mm512_loadu_ps(bp.add(96));
    let d6 = _mm512_sub_ps(a6, b6);
    s2 = _mm512_fmadd_ps(d6, d6, s2);

    let a7 = _mm512_loadu_ps(ap.add(112));
    let b7 = _mm512_loadu_ps(bp.add(112));
    let d7 = _mm512_sub_ps(a7, b7);
    s3 = _mm512_fmadd_ps(d7, d7, s3);

    let sum01 = _mm512_add_ps(s0, s1);
    let sum23 = _mm512_add_ps(s2, s3);
    let sum = _mm512_add_ps(sum01, sum23);
    _mm512_reduce_add_ps(sum) as f64
}

#[inline]
fn l2_distance_scalar(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| {
        let d = *x - *y;
        d * d
    }).sum::<f32>() as f64
}

/// Batch compute L2 distances from a single query to many vectors.
#[inline]
pub fn batch_l2_distance(query: &[f32], vectors: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if is_x86_feature_detected!("avx512f") {
            return batch_l2_distance_avx512(query, vectors, out);
        }
    }
    batch_l2_distance_scalar(query, vectors, out);
}

#[inline]
unsafe fn batch_l2_distance_avx512(query: &[f32], vectors: &[f32], out: &mut [f32]) {
    let n = out.len();
    if n == 0 {
        return;
    }

    let qp = query.as_ptr();
    let q0 = _mm512_loadu_ps(qp);
    let q1 = _mm512_loadu_ps(qp.add(16));
    let q2 = _mm512_loadu_ps(qp.add(32));
    let q3 = _mm512_loadu_ps(qp.add(48));
    let q4 = _mm512_loadu_ps(qp.add(64));
    let q5 = _mm512_loadu_ps(qp.add(80));
    let q6 = _mm512_loadu_ps(qp.add(96));
    let q7 = _mm512_loadu_ps(qp.add(112));

    let vp = vectors.as_ptr();
    let mut i = 0;

    // Process two vectors per iteration to hide FMA latency.
    while i + 1 < n {
        let v0 = vp.add(i * 128);
        let v1 = vp.add((i + 1) * 128);

        let mut s0a = _mm512_setzero_ps();
        let mut s0b = _mm512_setzero_ps();

        let a0 = _mm512_loadu_ps(v0);
        let b0 = _mm512_loadu_ps(v1);
        let d0a = _mm512_sub_ps(a0, q0);
        let d0b = _mm512_sub_ps(b0, q0);
        s0a = _mm512_fmadd_ps(d0a, d0a, s0a);
        s0b = _mm512_fmadd_ps(d0b, d0b, s0b);

        let a1 = _mm512_loadu_ps(v0.add(16));
        let b1 = _mm512_loadu_ps(v1.add(16));
        let d1a = _mm512_sub_ps(a1, q1);
        let d1b = _mm512_sub_ps(b1, q1);
        s0a = _mm512_fmadd_ps(d1a, d1a, s0a);
        s0b = _mm512_fmadd_ps(d1b, d1b, s0b);

        let a2 = _mm512_loadu_ps(v0.add(32));
        let b2 = _mm512_loadu_ps(v1.add(32));
        let d2a = _mm512_sub_ps(a2, q2);
        let d2b = _mm512_sub_ps(b2, q2);
        s0a = _mm512_fmadd_ps(d2a, d2a, s0a);
        s0b = _mm512_fmadd_ps(d2b, d2b, s0b);

        let a3 = _mm512_loadu_ps(v0.add(48));
        let b3 = _mm512_loadu_ps(v1.add(48));
        let d3a = _mm512_sub_ps(a3, q3);
        let d3b = _mm512_sub_ps(b3, q3);
        s0a = _mm512_fmadd_ps(d3a, d3a, s0a);
        s0b = _mm512_fmadd_ps(d3b, d3b, s0b);

        let a4 = _mm512_loadu_ps(v0.add(64));
        let b4 = _mm512_loadu_ps(v1.add(64));
        let d4a = _mm512_sub_ps(a4, q4);
        let d4b = _mm512_sub_ps(b4, q4);
        s0a = _mm512_fmadd_ps(d4a, d4a, s0a);
        s0b = _mm512_fmadd_ps(d4b, d4b, s0b);

        let a5 = _mm512_loadu_ps(v0.add(80));
        let b5 = _mm512_loadu_ps(v1.add(80));
        let d5a = _mm512_sub_ps(a5, q5);
        let d5b = _mm512_sub_ps(b5, q5);
        s0a = _mm512_fmadd_ps(d5a, d5a, s0a);
        s0b = _mm512_fmadd_ps(d5b, d5b, s0b);

        let a6 = _mm512_loadu_ps(v0.add(96));
        let b6 = _mm512_loadu_ps(v1.add(96));
        let d6a = _mm512_sub_ps(a6, q6);
        let d6b = _mm512_sub_ps(b6, q6);
        s0a = _mm512_fmadd_ps(d6a, d6a, s0a);
        s0b = _mm512_fmadd_ps(d6b, d6b, s0b);

        let a7 = _mm512_loadu_ps(v0.add(112));
        let b7 = _mm512_loadu_ps(v1.add(112));
        let d7a = _mm512_sub_ps(a7, q7);
        let d7b = _mm512_sub_ps(b7, q7);
        s0a = _mm512_fmadd_ps(d7a, d7a, s0a);
        s0b = _mm512_fmadd_ps(d7b, d7b, s0b);

        out[i] = _mm512_reduce_add_ps(s0a);
        out[i + 1] = _mm512_reduce_add_ps(s0b);
        i += 2;
    }

    if i < n {
        let v = vp.add(i * 128);
        let mut s = _mm512_setzero_ps();

        let a0 = _mm512_loadu_ps(v);
        let d0 = _mm512_sub_ps(a0, q0);
        s = _mm512_fmadd_ps(d0, d0, s);

        let a1 = _mm512_loadu_ps(v.add(16));
        let d1 = _mm512_sub_ps(a1, q1);
        s = _mm512_fmadd_ps(d1, d1, s);

        let a2 = _mm512_loadu_ps(v.add(32));
        let d2 = _mm512_sub_ps(a2, q2);
        s = _mm512_fmadd_ps(d2, d2, s);

        let a3 = _mm512_loadu_ps(v.add(48));
        let d3 = _mm512_sub_ps(a3, q3);
        s = _mm512_fmadd_ps(d3, d3, s);

        let a4 = _mm512_loadu_ps(v.add(64));
        let d4 = _mm512_sub_ps(a4, q4);
        s = _mm512_fmadd_ps(d4, d4, s);

        let a5 = _mm512_loadu_ps(v.add(80));
        let d5 = _mm512_sub_ps(a5, q5);
        s = _mm512_fmadd_ps(d5, d5, s);

        let a6 = _mm512_loadu_ps(v.add(96));
        let d6 = _mm512_sub_ps(a6, q6);
        s = _mm512_fmadd_ps(d6, d6, s);

        let a7 = _mm512_loadu_ps(v.add(112));
        let d7 = _mm512_sub_ps(a7, q7);
        s = _mm512_fmadd_ps(d7, d7, s);

        out[i] = _mm512_reduce_add_ps(s);
    }
}

#[inline]
fn batch_l2_distance_scalar(query: &[f32], vectors: &[f32], out: &mut [f32]) {
    let dims = query.len();
    for (i, chunk) in vectors.chunks_exact(dims).enumerate() {
        out[i] = query.iter().zip(chunk.iter()).map(|(a, b)| {
            let d = *a - *b;
            d * d
        }).sum();
    }
}
