#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let len = a.len();
    let mut zsum = _mm512_setzero_ps();
    let chunks = len / 16;
    for i in 0..chunks {
        let va = _mm512_loadu_ps(a.as_ptr().add(i * 16));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i * 16));
        let diff = _mm512_sub_ps(va, vb);
        let sq = _mm512_mul_ps(diff, diff);
        zsum = _mm512_add_ps(zsum, sq);
    }
    let mut vals = [0.0f32; 16];
    _mm512_storeu_ps(vals.as_mut_ptr(), zsum);
    let mut sum = 0.0f64;
    for v in vals.iter() {
        sum += *v as f64;
    }
    let remainder_start = chunks * 16;
    for i in remainder_start..len {
        let diff = a[i] - b[i];
        sum += (diff * diff) as f64;
    }
    sum
}

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if a.len() >= 16 {
            unsafe { l2_distance_avx512(a, b) }
        } else {
            l2_distance_scalar(a, b)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        l2_distance_scalar(a, b)
    }
}

fn l2_distance_scalar(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b.iter())
        .map(|(x, y)| {
            let diff = *x - *y;
            (diff * diff) as f64
        })
        .sum()
}