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
    // Process 16 floats at a time (full AVX-512 register)
    while i + 16 <= len {
        let a_vec = _mm512_loadu_ps(a.as_ptr().add(i));
        let b_vec = _mm512_loadu_ps(b.as_ptr().add(i));
        let diff = _mm512_sub_ps(a_vec, b_vec);
        // Use fmadd: sum = diff * diff + sum
        sum = _mm512_fmadd_ps(diff, diff, sum);
        i += 16;
    }
    
    // Handle remaining elements (less than 16)
    let mut remainder_sum = 0.0f32;
    while i < len {
        let diff = a.get_unchecked(i) - b.get_unchecked(i);
        remainder_sum += diff * diff;
        i += 1;
    }
    
    // Horizontal sum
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
    // Process 8 floats at a time (full AVX2 register)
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
    
    // Horizontal sum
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
    // Unrolled scalar version
    let len = a.len();
    let mut sum = 0.0f64;
    
    let mut i = 0;
    // Process 8 elements at a time with loop unrolling
    while i + 8 <= len {
        let d0 = a[i] - b[i];
        let d1 = a[i+1] - b[i+1];
        let d2 = a[i+2] - b[i+2];
        let d3 = a[i+3] - b[i+3];
        let d4 = a[i+4] - b[i+4];
        let d5 = a[i+5] - b[i+5];
        let d6 = a[i+6] - b[i+6];
        let d7 = a[i+7] - b[i+7];
        sum += (d0 as f64 * d0 as f64) + (d1 as f64 * d1 as f64) + 
               (d2 as f64 * d2 as f64) + (d3 as f64 * d3 as f64) +
               (d4 as f64 * d4 as f64) + (d5 as f64 * d5 as f64) +
               (d6 as f64 * d6 as f64) + (d7 as f64 * d7 as f64);
        i += 8;
    }
    
    // Handle remaining elements
    while i < len {
        let diff = a[i] - b[i];
        sum += diff as f64 * diff as f64;
        i += 1;
    }
    
    sum.sqrt()
}
