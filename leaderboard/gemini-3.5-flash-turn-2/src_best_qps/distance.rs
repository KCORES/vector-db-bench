use std::arch::x86_64::*;

#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx512f") {
            return unsafe { l2_distance_avx512(a, b) };
        } else if is_x86_feature_detected!("avx") {
            return unsafe { l2_distance_avx(a, b) };
        }
    }
    l2_distance_scalar(a, b)
}

#[target_feature(enable = "avx512f")]
pub unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    // To prevent dependency on sum_reg or diffs, we can compute elements as follows:
    // Let's use 8 registers for diffs and do sub, mul, and sums.
    let va0 = _mm512_loadu_ps(a_ptr);
    let vb0 = _mm512_loadu_ps(b_ptr);
    let diff0 = _mm512_sub_ps(va0, vb0);
    
    let va1 = _mm512_loadu_ps(a_ptr.add(16));
    let vb1 = _mm512_loadu_ps(b_ptr.add(16));
    let diff1 = _mm512_sub_ps(va1, vb1);

    let va2 = _mm512_loadu_ps(a_ptr.add(32));
    let vb2 = _mm512_loadu_ps(b_ptr.add(32));
    let diff2 = _mm512_sub_ps(va2, vb2);

    let va3 = _mm512_loadu_ps(a_ptr.add(48));
    let vb3 = _mm512_loadu_ps(b_ptr.add(48));
    let diff3 = _mm512_sub_ps(va3, vb3);

    let va4 = _mm512_loadu_ps(a_ptr.add(64));
    let vb4 = _mm512_loadu_ps(b_ptr.add(64));
    let diff4 = _mm512_sub_ps(va4, vb4);

    let va5 = _mm512_loadu_ps(a_ptr.add(80));
    let vb5 = _mm512_loadu_ps(b_ptr.add(80));
    let diff5 = _mm512_sub_ps(va5, vb5);

    let va6 = _mm512_loadu_ps(a_ptr.add(96));
    let vb6 = _mm512_loadu_ps(b_ptr.add(96));
    let diff6 = _mm512_sub_ps(va6, vb6);

    let va7 = _mm512_loadu_ps(a_ptr.add(112));
    let vb7 = _mm512_loadu_ps(b_ptr.add(112));
    let diff7 = _mm512_sub_ps(va7, vb7);

    // Grouping multiplications together to optimize execution ports
    let prod0 = _mm512_mul_ps(diff0, diff0);
    let prod1 = _mm512_mul_ps(diff1, diff1);
    let prod2 = _mm512_mul_ps(diff2, diff2);
    let prod3 = _mm512_mul_ps(diff3, diff3);
    let prod4 = _mm512_mul_ps(diff4, diff4);
    let prod5 = _mm512_mul_ps(diff5, diff5);
    let prod6 = _mm512_mul_ps(diff6, diff6);
    let prod7 = _mm512_mul_ps(diff7, diff7);

    // Tree reduction for minimum instruction latency dependency chain
    let sum01 = _mm512_add_ps(prod0, prod1);
    let sum23 = _mm512_add_ps(prod2, prod3);
    let sum45 = _mm512_add_ps(prod4, prod5);
    let sum67 = _mm512_add_ps(prod6, prod7);

    let sum03 = _mm512_add_ps(sum01, sum23);
    let sum47 = _mm512_add_ps(sum45, sum67);

    let sum_reg = _mm512_add_ps(sum03, sum47);
    
    let sum = _mm512_reduce_add_ps(sum_reg);
    (sum as f64).sqrt()
}

#[target_feature(enable = "avx512f")]
pub unsafe fn l2_distance_avx512_squared(a: &[f32], b: &[f32]) -> f32 {
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    let va0 = _mm512_loadu_ps(a_ptr);
    let vb0 = _mm512_loadu_ps(b_ptr);
    let diff0 = _mm512_sub_ps(va0, vb0);
    
    let va1 = _mm512_loadu_ps(a_ptr.add(16));
    let vb1 = _mm512_loadu_ps(b_ptr.add(16));
    let diff1 = _mm512_sub_ps(va1, vb1);

    let va2 = _mm512_loadu_ps(a_ptr.add(32));
    let vb2 = _mm512_loadu_ps(b_ptr.add(32));
    let diff2 = _mm512_sub_ps(va2, vb2);

    let va3 = _mm512_loadu_ps(a_ptr.add(48));
    let vb3 = _mm512_loadu_ps(b_ptr.add(48));
    let diff3 = _mm512_sub_ps(va3, vb3);

    let va4 = _mm512_loadu_ps(a_ptr.add(64));
    let vb4 = _mm512_loadu_ps(b_ptr.add(64));
    let diff4 = _mm512_sub_ps(va4, vb4);

    let va5 = _mm512_loadu_ps(a_ptr.add(80));
    let vb5 = _mm512_loadu_ps(b_ptr.add(80));
    let diff5 = _mm512_sub_ps(va5, vb5);

    let va6 = _mm512_loadu_ps(a_ptr.add(96));
    let vb6 = _mm512_loadu_ps(b_ptr.add(96));
    let diff6 = _mm512_sub_ps(va6, vb6);

    let va7 = _mm512_loadu_ps(a_ptr.add(112));
    let vb7 = _mm512_loadu_ps(b_ptr.add(112));
    let diff7 = _mm512_sub_ps(va7, vb7);

    // Direct sum accumulation
    let mut sum_reg = _mm512_mul_ps(diff0, diff0);
    sum_reg = _mm512_fmadd_ps(diff1, diff1, sum_reg);
    sum_reg = _mm512_fmadd_ps(diff2, diff2, sum_reg);
    sum_reg = _mm512_fmadd_ps(diff3, diff3, sum_reg);
    sum_reg = _mm512_fmadd_ps(diff4, diff4, sum_reg);
    sum_reg = _mm512_fmadd_ps(diff5, diff5, sum_reg);
    sum_reg = _mm512_fmadd_ps(diff6, diff6, sum_reg);
    sum_reg = _mm512_fmadd_ps(diff7, diff7, sum_reg);
    
    _mm512_reduce_add_ps(sum_reg)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn l2_distance_avx(a: &[f32], b: &[f32]) -> f64 {
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    
    let va0 = _mm256_loadu_ps(a_ptr);
    let vb0 = _mm256_loadu_ps(b_ptr);
    let diff0 = _mm256_sub_ps(va0, vb0);
    let mut sum_reg = _mm256_mul_ps(diff0, diff0);
    
    for i in 1..16 {
        let va = _mm256_loadu_ps(a_ptr.add(i * 8));
        let vb = _mm256_loadu_ps(b_ptr.add(i * 8));
        let diff = _mm256_sub_ps(va, vb);
        sum_reg = _mm256_fmadd_ps(diff, diff, sum_reg);
    }
    
    let mut val = [0.0f32; 8];
    _mm256_storeu_ps(val.as_mut_ptr(), sum_reg);
    let sum: f32 = val.iter().sum();
    (sum as f64).sqrt()
}

#[inline(always)]
fn l2_distance_scalar(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        let diff = x - y;
        sum += diff * diff;
    }
    (sum as f64).sqrt()
}
