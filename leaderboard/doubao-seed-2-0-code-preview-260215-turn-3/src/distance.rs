
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub fn l2_distance_squared(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            unsafe { l2_distance_squared_avx512(a, b) }
        } else if is_x86_feature_detected!("avx2") {
            unsafe { l2_distance_squared_avx2(a, b) }
        } else {
            l2_distance_squared_scalar(a, b)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        l2_distance_squared_scalar(a, b)
    }
}

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_distance_squared(a, b).sqrt()
}

fn l2_distance_squared_scalar(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) as f64 * (x - y) as f64)
        .sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_squared_avx512(a: &[f32], b: &[f32]) -> f64 {
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    let mut sum2 = _mm512_setzero_ps();
    let mut sum3 = _mm512_setzero_ps();

    let mut a_ptr = a.as_ptr();
    let mut b_ptr = b.as_ptr();
    let len = a.len().min(b.len());
    let chunks = len / 64;
    let remainder = len % 64;

    for _ in 0..chunks {
        // Prefetch next lines
        _mm_prefetch(a_ptr.add(128) as *const i8, _MM_HINT_T0);
        _mm_prefetch(b_ptr.add(128) as *const i8, _MM_HINT_T0);

        let a0 = _mm512_loadu_ps(a_ptr);
        let a1 = _mm512_loadu_ps(a_ptr.add(16));
        let a2 = _mm512_loadu_ps(a_ptr.add(32));
        let a3 = _mm512_loadu_ps(a_ptr.add(48));

        let b0 = _mm512_loadu_ps(b_ptr);
        let b1 = _mm512_loadu_ps(b_ptr.add(16));
        let b2 = _mm512_loadu_ps(b_ptr.add(32));
        let b3 = _mm512_loadu_ps(b_ptr.add(48));

        let d0 = _mm512_sub_ps(a0, b0);
        let d1 = _mm512_sub_ps(a1, b1);
        let d2 = _mm512_sub_ps(a2, b2);
        let d3 = _mm512_sub_ps(a3, b3);

        let s0 = _mm512_mul_ps(d0, d0);
        let s1 = _mm512_mul_ps(d1, d1);
        let s2 = _mm512_mul_ps(d2, d2);
        let s3 = _mm512_mul_ps(d3, d3);

        sum0 = _mm512_add_ps(sum0, s0);
        sum1 = _mm512_add_ps(sum1, s1);
        sum2 = _mm512_add_ps(sum2, s2);
        sum3 = _mm512_add_ps(sum3, s3);

        a_ptr = a_ptr.add(64);
        b_ptr = b_ptr.add(64);
    }

    sum0 = _mm512_add_ps(sum0, sum1);
    sum2 = _mm512_add_ps(sum2, sum3);
    sum0 = _mm512_add_ps(sum0, sum2);

    let mut total = _mm512_reduce_add_ps(sum0) as f64;

    for i in 0..remainder {
        let x = *a_ptr.add(i);
        let y = *b_ptr.add(i);
        let diff = (x - y) as f64;
        total += diff * diff;
    }

    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn l2_distance_squared_avx2(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = _mm256_setzero_ps();
    let chunks = a.chunks_exact(8);
    let remainder = chunks.remainder();
    for (a_chunk, b_chunk) in chunks.zip(b.chunks_exact(8)) {
        let a_vec = _mm256_loadu_ps(a_chunk.as_ptr());
        let b_vec = _mm256_loadu_ps(b_chunk.as_ptr());
        let diff = _mm256_sub_ps(a_vec, b_vec);
        let sq = _mm256_mul_ps(diff, diff);
        sum = _mm256_add_ps(sum, sq);
    }
    let mut hi = _mm256_extractf128_ps(sum, 1);
    let mut lo = _mm256_castps256_ps128(sum);
    lo = _mm_add_ps(lo, hi);
    hi = _mm_movehl_ps(hi, lo);
    lo = _mm_add_ps(lo, hi);
    hi = _mm_shuffle_ps(lo, lo, 0x55);
    lo = _mm_add_ss(lo, hi);
    let mut total = _mm_cvtss_f32(lo) as f64;
    for (x, y) in remainder.iter().zip(b.chunks_exact(8).remainder()) {
        let diff = (x - y) as f64;
        total += diff * diff;
    }
    total
}
