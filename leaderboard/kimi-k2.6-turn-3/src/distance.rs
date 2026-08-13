use std::arch::x86_64::*;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Once;

static INIT: Once = Once::new();
static FEATURE_LEVEL: AtomicU8 = AtomicU8::new(0);

const FEATURE_SCALAR: u8 = 0;
const FEATURE_AVX2: u8 = 1;
const FEATURE_AVX512: u8 = 2;

fn init_features() {
    let level = if is_x86_feature_detected!("avx512f") {
        FEATURE_AVX512
    } else if is_x86_feature_detected!("avx2") {
        FEATURE_AVX2
    } else {
        FEATURE_SCALAR
    };
    FEATURE_LEVEL.store(level, Ordering::Relaxed);
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    let mut sum2 = _mm512_setzero_ps();
    let mut sum3 = _mm512_setzero_ps();
    
    let a0 = _mm512_loadu_ps(a_ptr);
    let b0 = _mm512_loadu_ps(b_ptr);
    let diff0 = _mm512_sub_ps(a0, b0);
    sum0 = _mm512_fmadd_ps(diff0, diff0, sum0);
    
    let a1 = _mm512_loadu_ps(a_ptr.add(16));
    let b1 = _mm512_loadu_ps(b_ptr.add(16));
    let diff1 = _mm512_sub_ps(a1, b1);
    sum1 = _mm512_fmadd_ps(diff1, diff1, sum1);
    
    let a2 = _mm512_loadu_ps(a_ptr.add(32));
    let b2 = _mm512_loadu_ps(b_ptr.add(32));
    let diff2 = _mm512_sub_ps(a2, b2);
    sum2 = _mm512_fmadd_ps(diff2, diff2, sum2);
    
    let a3 = _mm512_loadu_ps(a_ptr.add(48));
    let b3 = _mm512_loadu_ps(b_ptr.add(48));
    let diff3 = _mm512_sub_ps(a3, b3);
    sum3 = _mm512_fmadd_ps(diff3, diff3, sum3);
    
    let a4 = _mm512_loadu_ps(a_ptr.add(64));
    let b4 = _mm512_loadu_ps(b_ptr.add(64));
    let diff4 = _mm512_sub_ps(a4, b4);
    sum0 = _mm512_fmadd_ps(diff4, diff4, sum0);
    
    let a5 = _mm512_loadu_ps(a_ptr.add(80));
    let b5 = _mm512_loadu_ps(b_ptr.add(80));
    let diff5 = _mm512_sub_ps(a5, b5);
    sum1 = _mm512_fmadd_ps(diff5, diff5, sum1);
    
    let a6 = _mm512_loadu_ps(a_ptr.add(96));
    let b6 = _mm512_loadu_ps(b_ptr.add(96));
    let diff6 = _mm512_sub_ps(a6, b6);
    sum2 = _mm512_fmadd_ps(diff6, diff6, sum2);
    
    let a7 = _mm512_loadu_ps(a_ptr.add(112));
    let b7 = _mm512_loadu_ps(b_ptr.add(112));
    let diff7 = _mm512_sub_ps(a7, b7);
    sum3 = _mm512_fmadd_ps(diff7, diff7, sum3);
    
    let sum01 = _mm512_add_ps(sum0, sum1);
    let sum23 = _mm512_add_ps(sum2, sum3);
    let sum = _mm512_add_ps(sum01, sum23);
    
    // Manual reduction
    let lo = _mm512_castps512_ps256(sum);
    let hi = _mm512_extractf32x8_ps(sum, 1);
    let sum256 = _mm256_add_ps(lo, hi);
    
    let lo128 = _mm256_castps256_ps128(sum256);
    let hi128 = _mm256_extractf128_ps(sum256, 1);
    let sum128 = _mm_add_ps(lo128, hi128);
    
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let final_sum = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(final_sum)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn l2_distance_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut sum2 = _mm256_setzero_ps();
    let mut sum3 = _mm256_setzero_ps();
    
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    
    for i in (0..128).step_by(32) {
        let a0 = _mm256_loadu_ps(a_ptr.add(i));
        let b0 = _mm256_loadu_ps(b_ptr.add(i));
        let diff0 = _mm256_sub_ps(a0, b0);
        sum0 = _mm256_fmadd_ps(diff0, diff0, sum0);
        
        let a1 = _mm256_loadu_ps(a_ptr.add(i + 8));
        let b1 = _mm256_loadu_ps(b_ptr.add(i + 8));
        let diff1 = _mm256_sub_ps(a1, b1);
        sum1 = _mm256_fmadd_ps(diff1, diff1, sum1);
        
        let a2 = _mm256_loadu_ps(a_ptr.add(i + 16));
        let b2 = _mm256_loadu_ps(b_ptr.add(i + 16));
        let diff2 = _mm256_sub_ps(a2, b2);
        sum2 = _mm256_fmadd_ps(diff2, diff2, sum2);
        
        let a3 = _mm256_loadu_ps(a_ptr.add(i + 24));
        let b3 = _mm256_loadu_ps(b_ptr.add(i + 24));
        let diff3 = _mm256_sub_ps(a3, b3);
        sum3 = _mm256_fmadd_ps(diff3, diff3, sum3);
    }
    
    let sum01 = _mm256_add_ps(sum0, sum1);
    let sum23 = _mm256_add_ps(sum2, sum3);
    let sum = _mm256_add_ps(sum01, sum23);
    
    let hsum = _mm256_hadd_ps(sum, sum);
    let hsum2 = _mm256_hadd_ps(hsum, hsum);
    
    let lo = _mm256_castps256_ps128(hsum2);
    let hi = _mm256_extractf128_ps(hsum2, 1);
    let res = _mm_add_ps(lo, hi);
    _mm_cvtss_f32(res)
}

#[inline]
fn l2_distance_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..128 {
        let diff = a[i] - b[i];
        sum += diff * diff;
    }
    sum
}

#[inline]
pub fn l2_distance_f32(a: &[f32], b: &[f32]) -> f32 {
    INIT.call_once(init_features);
    
    match FEATURE_LEVEL.load(Ordering::Relaxed) {
        FEATURE_AVX512 => unsafe { l2_distance_f32_avx512(a, b) },
        FEATURE_AVX2 => unsafe { l2_distance_f32_avx2(a, b) },
        _ => l2_distance_f32_scalar(a, b),
    }
}

#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_distance_f32(a, b) as f64
}
