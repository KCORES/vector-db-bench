use std::arch::x86_64::*;

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    // Runtime feature detection for best SIMD implementation
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx512f") {
            return unsafe { l2_distance_avx512(a, b) };
        } else if is_x86_feature_detected!("avx2") {
            return unsafe { l2_distance_avx2(a, b) };
        }
    }
    
    // Fallback scalar implementation
    l2_distance_scalar(a, b)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let len = a.len();
    let mut sum = _mm512_setzero_ps();
    
    let mut i = 0;
    while i + 16 <= len {
        let a_vec = _mm512_loadu_ps(a.as_ptr().add(i));
        let b_vec = _mm512_loadu_ps(b.as_ptr().add(i));
        let diff = _mm512_sub_ps(a_vec, b_vec);
        sum = _mm512_fmadd_ps(diff, diff, sum);
        i += 16;
    }
    
    // Handle remaining elements
    let mut remainder_sum = 0.0f32;
    while i < len {
        let diff = a[i] - b[i];
        remainder_sum += diff * diff;
        i += 1;
    }
    
    // Horizontal sum using _mm512_reduce_add_ps
    let total = _mm512_reduce_add_ps(sum);
    let total = total + remainder_sum;
    (total as f64).sqrt()
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn l2_distance_avx2(a: &[f32], b: &[f32]) -> f64 {
    let len = a.len();
    let mut sum = _mm256_setzero_ps();
    
    let mut i = 0;
    while i + 8 <= len {
        let a_vec = _mm256_loadu_ps(a.as_ptr().add(i));
        let b_vec = _mm256_loadu_ps(b.as_ptr().add(i));
        let diff = _mm256_sub_ps(a_vec, b_vec);
        sum = _mm256_fmadd_ps(diff, diff, sum);
        i += 8;
    }
    
    // Handle remaining elements
    let mut remainder_sum = 0.0f32;
    while i < len {
        let diff = a[i] - b[i];
        remainder_sum += diff * diff;
        i += 1;
    }
    
    // Horizontal sum of AVX2 vector
    let hi = _mm256_extractf128_ps(sum, 1);
    let lo = _mm256_castps256_ps128(sum);
    let sum128 = _mm_add_ps(lo, hi);
    let sum64 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
    let sum32 = _mm_add_ss(sum64, _mm_shuffle_ps(sum64, sum64, 1));
    let total = _mm_cvtss_f32(sum32);
    let total = total + remainder_sum;
    (total as f64).sqrt()
}

fn l2_distance_scalar(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let diff = x - y;
            (diff * diff) as f64
        })
        .sum::<f64>()
        .sqrt()
}
