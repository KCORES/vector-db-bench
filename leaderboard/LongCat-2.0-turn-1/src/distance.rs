#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// AVX-512 L2 squared distance with loop unrolling for dim=128
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    // Process 128 dimensions = 8 AVX-512 registers
    // Use 4 accumulators for ILP
    let va0 = _mm512_loadu_ps(a_ptr);
    let vb0 = _mm512_loadu_ps(b_ptr);
    let d0 = _mm512_sub_ps(va0, vb0);
    let mut zsum0 = _mm512_mul_ps(d0, d0);

    let va1 = _mm512_loadu_ps(a_ptr.add(16));
    let vb1 = _mm512_loadu_ps(b_ptr.add(16));
    let d1 = _mm512_sub_ps(va1, vb1);
    let mut zsum1 = _mm512_mul_ps(d1, d1);

    let va2 = _mm512_loadu_ps(a_ptr.add(32));
    let vb2 = _mm512_loadu_ps(b_ptr.add(32));
    let d2 = _mm512_sub_ps(va2, vb2);
    let mut zsum2 = _mm512_mul_ps(d2, d2);

    let va3 = _mm512_loadu_ps(a_ptr.add(48));
    let vb3 = _mm512_loadu_ps(b_ptr.add(48));
    let d3 = _mm512_sub_ps(va3, vb3);
    let mut zsum3 = _mm512_mul_ps(d3, d3);

    let va4 = _mm512_loadu_ps(a_ptr.add(64));
    let vb4 = _mm512_loadu_ps(b_ptr.add(64));
    let d4 = _mm512_sub_ps(va4, vb4);
    zsum0 = _mm512_add_ps(zsum0, _mm512_mul_ps(d4, d4));

    let va5 = _mm512_loadu_ps(a_ptr.add(80));
    let vb5 = _mm512_loadu_ps(b_ptr.add(80));
    let d5 = _mm512_sub_ps(va5, vb5);
    zsum1 = _mm512_add_ps(zsum1, _mm512_mul_ps(d5, d5));

    let va6 = _mm512_loadu_ps(a_ptr.add(96));
    let vb6 = _mm512_loadu_ps(b_ptr.add(96));
    let d6 = _mm512_sub_ps(va6, vb6);
    zsum2 = _mm512_add_ps(zsum2, _mm512_mul_ps(d6, d6));

    let va7 = _mm512_loadu_ps(a_ptr.add(112));
    let vb7 = _mm512_loadu_ps(b_ptr.add(112));
    let d7 = _mm512_sub_ps(va7, vb7);
    zsum3 = _mm512_add_ps(zsum3, _mm512_mul_ps(d7, d7));

    // Combine accumulators
    let zsum = _mm512_add_ps(_mm512_add_ps(zsum0, zsum1), _mm512_add_ps(zsum2, zsum3));

    // Horizontal sum
    let mut vals = [0.0f32; 16];
    _mm512_storeu_ps(vals.as_mut_ptr(), zsum);
    vals.iter().map(|v| *v as f64).sum()
}

#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_avx512_batch(a: &[f32], b: &[f32], n: usize, out: &mut [f64]) {
    for i in 0..n {
        let offset = i * 128;
        out[i] = l2_distance_avx512(&a[offset..offset+128], b);
    }
}

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        unsafe { l2_distance_avx512(a, b) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        a.iter().zip(b.iter()).map(|(x, y)| {
            let diff = *x - *y;
            (diff * diff) as f64
        }).sum()
    }
}