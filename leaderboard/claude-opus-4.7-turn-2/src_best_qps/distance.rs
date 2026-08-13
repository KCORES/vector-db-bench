// L2 squared distance optimized for 128-dim float32 vectors.
// Returns true L2 (Euclidean) distance as f64, matching reference semantics.

#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    (l2_sq_distance_f32(a, b) as f64).sqrt()
}

#[inline]
pub fn l2_sq_distance_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            unsafe { return l2_sq_avx512(a, b); }
        }
        if is_x86_feature_detected!("avx2") {
            unsafe { return l2_sq_avx2(a, b); }
        }
    }
    l2_sq_scalar(a, b)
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
unsafe fn l2_sq_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    debug_assert_eq!(a.len(), 128);
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    // Process 128 floats = 8 chunks of 16
    let mut acc = _mm512_setzero_ps();
    // Unroll fully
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
    // horizontal sum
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
