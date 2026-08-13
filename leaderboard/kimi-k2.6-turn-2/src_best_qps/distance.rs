#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Compute L2 distance between two vectors.
/// For internal use where f64 is expected by the API.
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
    // 128 dims = 8 chunks of 16 f32 values
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();

    let ap = a.as_ptr();
    let bp = b.as_ptr();

    let a0 = _mm512_loadu_ps(ap);
    let b0 = _mm512_loadu_ps(bp);
    let d0 = _mm512_sub_ps(a0, b0);
    acc0 = _mm512_fmadd_ps(d0, d0, acc0);

    let a1 = _mm512_loadu_ps(ap.add(16));
    let b1 = _mm512_loadu_ps(bp.add(16));
    let d1 = _mm512_sub_ps(a1, b1);
    acc1 = _mm512_fmadd_ps(d1, d1, acc1);

    let a2 = _mm512_loadu_ps(ap.add(32));
    let b2 = _mm512_loadu_ps(bp.add(32));
    let d2 = _mm512_sub_ps(a2, b2);
    acc2 = _mm512_fmadd_ps(d2, d2, acc2);

    let a3 = _mm512_loadu_ps(ap.add(48));
    let b3 = _mm512_loadu_ps(bp.add(48));
    let d3 = _mm512_sub_ps(a3, b3);
    acc3 = _mm512_fmadd_ps(d3, d3, acc3);

    let a4 = _mm512_loadu_ps(ap.add(64));
    let b4 = _mm512_loadu_ps(bp.add(64));
    let d4 = _mm512_sub_ps(a4, b4);
    acc0 = _mm512_fmadd_ps(d4, d4, acc0);

    let a5 = _mm512_loadu_ps(ap.add(80));
    let b5 = _mm512_loadu_ps(bp.add(80));
    let d5 = _mm512_sub_ps(a5, b5);
    acc1 = _mm512_fmadd_ps(d5, d5, acc1);

    let a6 = _mm512_loadu_ps(ap.add(96));
    let b6 = _mm512_loadu_ps(bp.add(96));
    let d6 = _mm512_sub_ps(a6, b6);
    acc2 = _mm512_fmadd_ps(d6, d6, acc2);

    let a7 = _mm512_loadu_ps(ap.add(112));
    let b7 = _mm512_loadu_ps(bp.add(112));
    let d7 = _mm512_sub_ps(a7, b7);
    acc3 = _mm512_fmadd_ps(d7, d7, acc3);

    let sum01 = _mm512_add_ps(acc0, acc1);
    let sum23 = _mm512_add_ps(acc2, acc3);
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
/// `vectors` must be contiguous: `n_vectors * query.len()` elements.
/// Results are written into `out`.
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
    let q = [
        _mm512_loadu_ps(qp),
        _mm512_loadu_ps(qp.add(16)),
        _mm512_loadu_ps(qp.add(32)),
        _mm512_loadu_ps(qp.add(48)),
        _mm512_loadu_ps(qp.add(64)),
        _mm512_loadu_ps(qp.add(80)),
        _mm512_loadu_ps(qp.add(96)),
        _mm512_loadu_ps(qp.add(112)),
    ];

    let vp = vectors.as_ptr();
    let mut i = 0;

    // Process pairs of vectors to hide FMA latency
    while i + 1 < n {
        let mut s0 = _mm512_setzero_ps();
        let mut s1 = _mm512_setzero_ps();

        let v0p = vp.add(i * 128);
        let v1p = vp.add((i + 1) * 128);

        let a0 = _mm512_loadu_ps(v0p);
        let b0 = _mm512_loadu_ps(v1p);
        let d0 = _mm512_sub_ps(a0, q[0]);
        let d1 = _mm512_sub_ps(b0, q[0]);
        s0 = _mm512_fmadd_ps(d0, d0, s0);
        s1 = _mm512_fmadd_ps(d1, d1, s1);

        let a1 = _mm512_loadu_ps(v0p.add(16));
        let b1 = _mm512_loadu_ps(v1p.add(16));
        let d2 = _mm512_sub_ps(a1, q[1]);
        let d3 = _mm512_sub_ps(b1, q[1]);
        s0 = _mm512_fmadd_ps(d2, d2, s0);
        s1 = _mm512_fmadd_ps(d3, d3, s1);

        let a2 = _mm512_loadu_ps(v0p.add(32));
        let b2 = _mm512_loadu_ps(v1p.add(32));
        let d4 = _mm512_sub_ps(a2, q[2]);
        let d5 = _mm512_sub_ps(b2, q[2]);
        s0 = _mm512_fmadd_ps(d4, d4, s0);
        s1 = _mm512_fmadd_ps(d5, d5, s1);

        let a3 = _mm512_loadu_ps(v0p.add(48));
        let b3 = _mm512_loadu_ps(v1p.add(48));
        let d6 = _mm512_sub_ps(a3, q[3]);
        let d7 = _mm512_sub_ps(b3, q[3]);
        s0 = _mm512_fmadd_ps(d6, d6, s0);
        s1 = _mm512_fmadd_ps(d7, d7, s1);

        let a4 = _mm512_loadu_ps(v0p.add(64));
        let b4 = _mm512_loadu_ps(v1p.add(64));
        let d8 = _mm512_sub_ps(a4, q[4]);
        let d9 = _mm512_sub_ps(b4, q[4]);
        s0 = _mm512_fmadd_ps(d8, d8, s0);
        s1 = _mm512_fmadd_ps(d9, d9, s1);

        let a5 = _mm512_loadu_ps(v0p.add(80));
        let b5 = _mm512_loadu_ps(v1p.add(80));
        let d10 = _mm512_sub_ps(a5, q[5]);
        let d11 = _mm512_sub_ps(b5, q[5]);
        s0 = _mm512_fmadd_ps(d10, d10, s0);
        s1 = _mm512_fmadd_ps(d11, d11, s1);

        let a6 = _mm512_loadu_ps(v0p.add(96));
        let b6 = _mm512_loadu_ps(v1p.add(96));
        let d12 = _mm512_sub_ps(a6, q[6]);
        let d13 = _mm512_sub_ps(b6, q[6]);
        s0 = _mm512_fmadd_ps(d12, d12, s0);
        s1 = _mm512_fmadd_ps(d13, d13, s1);

        let a7 = _mm512_loadu_ps(v0p.add(112));
        let b7 = _mm512_loadu_ps(v1p.add(112));
        let d14 = _mm512_sub_ps(a7, q[7]);
        let d15 = _mm512_sub_ps(b7, q[7]);
        s0 = _mm512_fmadd_ps(d14, d14, s0);
        s1 = _mm512_fmadd_ps(d15, d15, s1);

        out[i] = _mm512_reduce_add_ps(s0);
        out[i + 1] = _mm512_reduce_add_ps(s1);
        i += 2;
    }

    if i < n {
        let mut s = _mm512_setzero_ps();
        let vp = vp.add(i * 128);

        let a0 = _mm512_loadu_ps(vp);
        let d0 = _mm512_sub_ps(a0, q[0]);
        s = _mm512_fmadd_ps(d0, d0, s);

        let a1 = _mm512_loadu_ps(vp.add(16));
        let d1 = _mm512_sub_ps(a1, q[1]);
        s = _mm512_fmadd_ps(d1, d1, s);

        let a2 = _mm512_loadu_ps(vp.add(32));
        let d2 = _mm512_sub_ps(a2, q[2]);
        s = _mm512_fmadd_ps(d2, d2, s);

        let a3 = _mm512_loadu_ps(vp.add(48));
        let d3 = _mm512_sub_ps(a3, q[3]);
        s = _mm512_fmadd_ps(d3, d3, s);

        let a4 = _mm512_loadu_ps(vp.add(64));
        let d4 = _mm512_sub_ps(a4, q[4]);
        s = _mm512_fmadd_ps(d4, d4, s);

        let a5 = _mm512_loadu_ps(vp.add(80));
        let d5 = _mm512_sub_ps(a5, q[5]);
        s = _mm512_fmadd_ps(d5, d5, s);

        let a6 = _mm512_loadu_ps(vp.add(96));
        let d6 = _mm512_sub_ps(a6, q[6]);
        s = _mm512_fmadd_ps(d6, d6, s);

        let a7 = _mm512_loadu_ps(vp.add(112));
        let d7 = _mm512_sub_ps(a7, q[7]);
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
