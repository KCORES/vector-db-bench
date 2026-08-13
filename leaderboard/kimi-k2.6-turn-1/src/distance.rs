use std::arch::x86_64::*;
use std::sync::atomic::{AtomicU8, Ordering};

const MODE_AVX512: u8 = 2;
const MODE_AVX2: u8 = 1;
const MODE_SCALAR: u8 = 0;

static MODE: AtomicU8 = AtomicU8::new(255);

fn get_mode() -> u8 {
    let mode = MODE.load(Ordering::Relaxed);
    if mode != 255 {
        return mode;
    }
    let detected = if is_x86_feature_detected!("avx512f") {
        MODE_AVX512
    } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        MODE_AVX2
    } else {
        MODE_SCALAR
    };
    MODE.store(detected, Ordering::Relaxed);
    detected
}

#[inline(always)]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    
    // 128 floats = 8 AVX-512 registers, unroll by 2
    for i in (0..64).step_by(32) {
        let va0 = _mm512_loadu_ps(a_ptr.add(i));
        let vb0 = _mm512_loadu_ps(b_ptr.add(i));
        let diff0 = _mm512_sub_ps(va0, vb0);
        sum0 = _mm512_fmadd_ps(diff0, diff0, sum0);
        
        let va1 = _mm512_loadu_ps(a_ptr.add(i + 16));
        let vb1 = _mm512_loadu_ps(b_ptr.add(i + 16));
        let diff1 = _mm512_sub_ps(va1, vb1);
        sum1 = _mm512_fmadd_ps(diff1, diff1, sum1);
    }
    
    for i in (64..128).step_by(32) {
        let va0 = _mm512_loadu_ps(a_ptr.add(i));
        let vb0 = _mm512_loadu_ps(b_ptr.add(i));
        let diff0 = _mm512_sub_ps(va0, vb0);
        sum0 = _mm512_fmadd_ps(diff0, diff0, sum0);
        
        let va1 = _mm512_loadu_ps(a_ptr.add(i + 16));
        let vb1 = _mm512_loadu_ps(b_ptr.add(i + 16));
        let diff1 = _mm512_sub_ps(va1, vb1);
        sum1 = _mm512_fmadd_ps(diff1, diff1, sum1);
    }
    
    _mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1)) as f64
}

#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn l2_distance_avx2(a: &[f32], b: &[f32]) -> f64 {
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut sum2 = _mm256_setzero_ps();
    let mut sum3 = _mm256_setzero_ps();
    
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    
    for i in (0..128).step_by(32) {
        let va0 = _mm256_loadu_ps(a_ptr.add(i));
        let vb0 = _mm256_loadu_ps(b_ptr.add(i));
        let diff0 = _mm256_sub_ps(va0, vb0);
        sum0 = _mm256_fmadd_ps(diff0, diff0, sum0);
        
        let va1 = _mm256_loadu_ps(a_ptr.add(i + 8));
        let vb1 = _mm256_loadu_ps(b_ptr.add(i + 8));
        let diff1 = _mm256_sub_ps(va1, vb1);
        sum1 = _mm256_fmadd_ps(diff1, diff1, sum1);
        
        let va2 = _mm256_loadu_ps(a_ptr.add(i + 16));
        let vb2 = _mm256_loadu_ps(b_ptr.add(i + 16));
        let diff2 = _mm256_sub_ps(va2, vb2);
        sum2 = _mm256_fmadd_ps(diff2, diff2, sum2);
        
        let va3 = _mm256_loadu_ps(a_ptr.add(i + 24));
        let vb3 = _mm256_loadu_ps(b_ptr.add(i + 24));
        let diff3 = _mm256_sub_ps(va3, vb3);
        sum3 = _mm256_fmadd_ps(diff3, diff3, sum3);
    }
    
    let total = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
    let lo = _mm256_castps256_ps128(total);
    let hi = _mm256_extractf128_ps(total, 1);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2)) as f64
}

#[inline(always)]
fn l2_distance_scalar(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b.iter())
        .map(|(x, y)| {
            let diff = *x - *y;
            (diff * diff) as f64
        })
        .sum()
}

#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    match get_mode() {
        MODE_AVX512 => unsafe { l2_distance_avx512(a, b) },
        MODE_AVX2 => unsafe { l2_distance_avx2(a, b) },
        _ => l2_distance_scalar(a, b),
    }
}
