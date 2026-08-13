// L2 distance helpers optimized for 128-dim float32 vectors.

#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    (l2_sq_distance_f32(a, b) as f64).sqrt()
}

#[inline]
pub fn l2_sq_distance_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if a.len() == 128 && is_x86_feature_detected!("avx512f") {
            unsafe { return l2_sq_avx512_128(a.as_ptr(), b.as_ptr()); }
        }
        if is_x86_feature_detected!("avx2") {
            unsafe { return l2_sq_avx2(a, b); }
        }
    }
    l2_sq_scalar(a, b)
}

/// Write L2² distances from `q` to each of `m` vectors in `base` (128 floats each) into `out`.
#[inline]
pub fn l2_sq_batch_into(q: &[f32], base: &[f32], m: usize, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if q.len() == 128 && is_x86_feature_detected!("avx512f") {
            unsafe {
                l2_sq_batch_avx512_128(q.as_ptr(), base.as_ptr(), m, out.as_mut_ptr());
                return;
            }
        }
    }
    for i in 0..m {
        let v = &base[i * 128..(i + 1) * 128];
        out[i] = l2_sq_scalar(q, v);
    }
}

#[inline]
fn l2_sq_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_sq_avx512_128(pa: *const f32, pb: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm512_setzero_ps();
    let va0 = _mm512_loadu_ps(pa);
    let vb0 = _mm512_loadu_ps(pb);
    let d0 = _mm512_sub_ps(va0, vb0);
    acc = _mm512_fmadd_ps(d0, d0, acc);
    let va1 = _mm512_loadu_ps(pa.add(16));
    let vb1 = _mm512_loadu_ps(pb.add(16));
    let d1 = _mm512_sub_ps(va1, vb1);
    acc = _mm512_fmadd_ps(d1, d1, acc);
    let va2 = _mm512_loadu_ps(pa.add(32));
    let vb2 = _mm512_loadu_ps(pb.add(32));
    let d2 = _mm512_sub_ps(va2, vb2);
    acc = _mm512_fmadd_ps(d2, d2, acc);
    let va3 = _mm512_loadu_ps(pa.add(48));
    let vb3 = _mm512_loadu_ps(pb.add(48));
    let d3 = _mm512_sub_ps(va3, vb3);
    acc = _mm512_fmadd_ps(d3, d3, acc);
    let va4 = _mm512_loadu_ps(pa.add(64));
    let vb4 = _mm512_loadu_ps(pb.add(64));
    let d4 = _mm512_sub_ps(va4, vb4);
    acc = _mm512_fmadd_ps(d4, d4, acc);
    let va5 = _mm512_loadu_ps(pa.add(80));
    let vb5 = _mm512_loadu_ps(pb.add(80));
    let d5 = _mm512_sub_ps(va5, vb5);
    acc = _mm512_fmadd_ps(d5, d5, acc);
    let va6 = _mm512_loadu_ps(pa.add(96));
    let vb6 = _mm512_loadu_ps(pb.add(96));
    let d6 = _mm512_sub_ps(va6, vb6);
    acc = _mm512_fmadd_ps(d6, d6, acc);
    let va7 = _mm512_loadu_ps(pa.add(112));
    let vb7 = _mm512_loadu_ps(pb.add(112));
    let d7 = _mm512_sub_ps(va7, vb7);
    acc = _mm512_fmadd_ps(d7, d7, acc);
    _mm512_reduce_add_ps(acc)
}

/// Batched L2² distances with query in registers, 4-way unrolled for ILP.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_sq_batch_avx512_128(
    q: *const f32,
    base: *const f32,
    m: usize,
    out: *mut f32,
) {
    use std::arch::x86_64::*;

    let q0 = _mm512_loadu_ps(q);
    let q1 = _mm512_loadu_ps(q.add(16));
    let q2 = _mm512_loadu_ps(q.add(32));
    let q3 = _mm512_loadu_ps(q.add(48));
    let q4 = _mm512_loadu_ps(q.add(64));
    let q5 = _mm512_loadu_ps(q.add(80));
    let q6 = _mm512_loadu_ps(q.add(96));
    let q7 = _mm512_loadu_ps(q.add(112));

    let mut i = 0usize;
    // 4-at-a-time
    while i + 4 <= m {
        let p0 = base.add(i * 128);
        let p1 = base.add((i + 1) * 128);
        let p2 = base.add((i + 2) * 128);
        let p3 = base.add((i + 3) * 128);

        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();

        // Block 0
        let d = _mm512_sub_ps(q0, _mm512_loadu_ps(p0));
        a0 = _mm512_fmadd_ps(d, d, a0);
        let d = _mm512_sub_ps(q0, _mm512_loadu_ps(p1));
        a1 = _mm512_fmadd_ps(d, d, a1);
        let d = _mm512_sub_ps(q0, _mm512_loadu_ps(p2));
        a2 = _mm512_fmadd_ps(d, d, a2);
        let d = _mm512_sub_ps(q0, _mm512_loadu_ps(p3));
        a3 = _mm512_fmadd_ps(d, d, a3);

        let d = _mm512_sub_ps(q1, _mm512_loadu_ps(p0.add(16)));
        a0 = _mm512_fmadd_ps(d, d, a0);
        let d = _mm512_sub_ps(q1, _mm512_loadu_ps(p1.add(16)));
        a1 = _mm512_fmadd_ps(d, d, a1);
        let d = _mm512_sub_ps(q1, _mm512_loadu_ps(p2.add(16)));
        a2 = _mm512_fmadd_ps(d, d, a2);
        let d = _mm512_sub_ps(q1, _mm512_loadu_ps(p3.add(16)));
        a3 = _mm512_fmadd_ps(d, d, a3);

        let d = _mm512_sub_ps(q2, _mm512_loadu_ps(p0.add(32)));
        a0 = _mm512_fmadd_ps(d, d, a0);
        let d = _mm512_sub_ps(q2, _mm512_loadu_ps(p1.add(32)));
        a1 = _mm512_fmadd_ps(d, d, a1);
        let d = _mm512_sub_ps(q2, _mm512_loadu_ps(p2.add(32)));
        a2 = _mm512_fmadd_ps(d, d, a2);
        let d = _mm512_sub_ps(q2, _mm512_loadu_ps(p3.add(32)));
        a3 = _mm512_fmadd_ps(d, d, a3);

        let d = _mm512_sub_ps(q3, _mm512_loadu_ps(p0.add(48)));
        a0 = _mm512_fmadd_ps(d, d, a0);
        let d = _mm512_sub_ps(q3, _mm512_loadu_ps(p1.add(48)));
        a1 = _mm512_fmadd_ps(d, d, a1);
        let d = _mm512_sub_ps(q3, _mm512_loadu_ps(p2.add(48)));
        a2 = _mm512_fmadd_ps(d, d, a2);
        let d = _mm512_sub_ps(q3, _mm512_loadu_ps(p3.add(48)));
        a3 = _mm512_fmadd_ps(d, d, a3);

        let d = _mm512_sub_ps(q4, _mm512_loadu_ps(p0.add(64)));
        a0 = _mm512_fmadd_ps(d, d, a0);
        let d = _mm512_sub_ps(q4, _mm512_loadu_ps(p1.add(64)));
        a1 = _mm512_fmadd_ps(d, d, a1);
        let d = _mm512_sub_ps(q4, _mm512_loadu_ps(p2.add(64)));
        a2 = _mm512_fmadd_ps(d, d, a2);
        let d = _mm512_sub_ps(q4, _mm512_loadu_ps(p3.add(64)));
        a3 = _mm512_fmadd_ps(d, d, a3);

        let d = _mm512_sub_ps(q5, _mm512_loadu_ps(p0.add(80)));
        a0 = _mm512_fmadd_ps(d, d, a0);
        let d = _mm512_sub_ps(q5, _mm512_loadu_ps(p1.add(80)));
        a1 = _mm512_fmadd_ps(d, d, a1);
        let d = _mm512_sub_ps(q5, _mm512_loadu_ps(p2.add(80)));
        a2 = _mm512_fmadd_ps(d, d, a2);
        let d = _mm512_sub_ps(q5, _mm512_loadu_ps(p3.add(80)));
        a3 = _mm512_fmadd_ps(d, d, a3);

        let d = _mm512_sub_ps(q6, _mm512_loadu_ps(p0.add(96)));
        a0 = _mm512_fmadd_ps(d, d, a0);
        let d = _mm512_sub_ps(q6, _mm512_loadu_ps(p1.add(96)));
        a1 = _mm512_fmadd_ps(d, d, a1);
        let d = _mm512_sub_ps(q6, _mm512_loadu_ps(p2.add(96)));
        a2 = _mm512_fmadd_ps(d, d, a2);
        let d = _mm512_sub_ps(q6, _mm512_loadu_ps(p3.add(96)));
        a3 = _mm512_fmadd_ps(d, d, a3);

        let d = _mm512_sub_ps(q7, _mm512_loadu_ps(p0.add(112)));
        a0 = _mm512_fmadd_ps(d, d, a0);
        let d = _mm512_sub_ps(q7, _mm512_loadu_ps(p1.add(112)));
        a1 = _mm512_fmadd_ps(d, d, a1);
        let d = _mm512_sub_ps(q7, _mm512_loadu_ps(p2.add(112)));
        a2 = _mm512_fmadd_ps(d, d, a2);
        let d = _mm512_sub_ps(q7, _mm512_loadu_ps(p3.add(112)));
        a3 = _mm512_fmadd_ps(d, d, a3);

        *out.add(i) = _mm512_reduce_add_ps(a0);
        *out.add(i + 1) = _mm512_reduce_add_ps(a1);
        *out.add(i + 2) = _mm512_reduce_add_ps(a2);
        *out.add(i + 3) = _mm512_reduce_add_ps(a3);
        i += 4;
    }
    while i < m {
        *out.add(i) = l2_sq_avx512_128(q, base.add(i * 128));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn l2_sq_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(pa.add(i));
        let vb = _mm256_loadu_ps(pb.add(i));
        let d = _mm256_sub_ps(va, vb);
        acc = _mm256_fmadd_ps(d, d, acc);
        i += 8;
    }
    let mut tmp = [0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut s = tmp.iter().sum::<f32>();
    while i < n {
        let d = *pa.add(i) - *pb.add(i);
        s += d * d;
        i += 1;
    }
    s
}
