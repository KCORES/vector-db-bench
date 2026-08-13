#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use std::arch::x86_64::*;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_squared_avx512(a: &[f32], b: &[f32]) -> f64 {
    let len = a.len();
    let chunks = len / 16;
    let remainder = len % 16;
    
    let mut sum = _mm512_setzero_ps();
    
    for i in 0..chunks {
        let offset = i * 16;
        let va = _mm512_loadu_ps(a.as_ptr().add(offset));
        let vb = _mm512_loadu_ps(b.as_ptr().add(offset));
        let diff = _mm512_sub_ps(va, vb);
        sum = _mm512_fmadd_ps(diff, diff, sum);
    }
    
    // Reduce sum
    let sum_array: [f32; 16] = std::mem::transmute(sum);
    let mut total: f64 = sum_array.iter().map(|&x| x as f64).sum();
    
    // Handle remainder
    let offset = chunks * 16;
    for i in 0..remainder {
        let diff = a[offset + i] as f64 - b[offset + i] as f64;
        total += diff * diff;
    }
    
    total
}

fn l2_distance_squared_fallback(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for i in 0..a.len() {
        let diff = a[i] as f64 - b[i] as f64;
        sum += diff * diff;
    }
    sum
}

pub fn l2_distance_squared(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx512f") {
            unsafe { l2_distance_squared_avx512(a, b) }
        } else {
            l2_distance_squared_fallback(a, b)
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        l2_distance_squared_fallback(a, b)
    }
}

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_distance_squared(a, b).sqrt()
}
