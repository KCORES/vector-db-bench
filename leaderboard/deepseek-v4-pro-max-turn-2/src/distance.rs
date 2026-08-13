/// Compute L2 (Euclidean) distance between two 128-dimensional float32 vectors.
#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_squared(a, b).sqrt()
}

/// Compute squared L2 distance between two 128-dim float32 vectors.
/// Uses AVX-512 with runtime detection.
#[inline]
pub fn l2_squared(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return unsafe { l2_squared_avx512(a, b) };
        }
    }

    l2_squared_scalar(a, b)
}

/// Compute squared L2 distances from one query to multiple vectors at once.
/// The vectors slice must be a flat array of N * 128 floats.
/// Returns N distances.
#[inline]
pub fn l2_squared_batch(query: &[f32], vectors_flat: &[f32], n: usize) -> Vec<f64> {
    debug_assert_eq!(query.len(), 128);
    debug_assert_eq!(vectors_flat.len(), n * 128);

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return unsafe { l2_squared_batch_avx512(query, vectors_flat, n) };
        }
    }

    // Scalar fallback
    let mut results = Vec::with_capacity(n);
    for i in 0..n {
        let start = i * 128;
        results.push(l2_squared_scalar(query, &vectors_flat[start..start + 128]));
    }
    results
}

#[inline]
fn l2_squared_scalar(a: &[f32], b: &[f32]) -> f64 {
    let mut sum: f64 = 0.0;
    for i in 0..128 {
        let d = a[i] as f64 - b[i] as f64;
        sum += d * d;
    }
    sum
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn l2_squared_avx512(a: &[f32], b: &[f32]) -> f64 {
    use std::arch::x86_64::*;

    let mut sum = _mm512_setzero_ps();

    let mut i = 0;
    while i < 128 {
        let va = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i));
        let diff = _mm512_sub_ps(va, vb);
        sum = _mm512_fmadd_ps(diff, diff, sum);
        i += 16;
    }

    _mm512_reduce_add_ps(sum) as f64
}

/// Process 4 vectors at once, keeping the query in registers.
/// vectors_flat: slice of n*128 floats (n vectors concatenated)
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn l2_squared_batch_avx512(query: &[f32], vectors_flat: &[f32], n: usize) -> Vec<f64> {
    use std::arch::x86_64::*;

    let mut results = Vec::with_capacity(n);
    let query_ptr = query.as_ptr();

    // Process 4 vectors at a time for better register reuse
    let mut idx = 0;
    while idx + 4 <= n {
        let v0 = vectors_flat.as_ptr().add(idx * 128);
        let v1 = vectors_flat.as_ptr().add((idx + 1) * 128);
        let v2 = vectors_flat.as_ptr().add((idx + 2) * 128);
        let v3 = vectors_flat.as_ptr().add((idx + 3) * 128);

        let mut sum0 = _mm512_setzero_ps();
        let mut sum1 = _mm512_setzero_ps();
        let mut sum2 = _mm512_setzero_ps();
        let mut sum3 = _mm512_setzero_ps();

        for i in (0..128).step_by(16) {
            let q = _mm512_loadu_ps(query_ptr.add(i));

            let d0 = _mm512_sub_ps(q, _mm512_loadu_ps(v0.add(i)));
            sum0 = _mm512_fmadd_ps(d0, d0, sum0);

            let d1 = _mm512_sub_ps(q, _mm512_loadu_ps(v1.add(i)));
            sum1 = _mm512_fmadd_ps(d1, d1, sum1);

            let d2 = _mm512_sub_ps(q, _mm512_loadu_ps(v2.add(i)));
            sum2 = _mm512_fmadd_ps(d2, d2, sum2);

            let d3 = _mm512_sub_ps(q, _mm512_loadu_ps(v3.add(i)));
            sum3 = _mm512_fmadd_ps(d3, d3, sum3);
        }

        results.push(_mm512_reduce_add_ps(sum0) as f64);
        results.push(_mm512_reduce_add_ps(sum1) as f64);
        results.push(_mm512_reduce_add_ps(sum2) as f64);
        results.push(_mm512_reduce_add_ps(sum3) as f64);

        idx += 4;
    }

    // Handle remaining vectors
    for i in idx..n {
        results.push(l2_squared_avx512(query, &vectors_flat[i * 128..(i + 1) * 128]));
    }

    results
}
