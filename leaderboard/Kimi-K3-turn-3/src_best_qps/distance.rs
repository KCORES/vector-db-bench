pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") && a.len() >= 128 && b.len() >= 128 {
        return unsafe { avx512_l2_sq_128(a, b) as f64 };
    }
    l2_distance_scalar(a, b)
}

fn l2_distance_scalar(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = (*x as f64) - (*y as f64);
            d * d
        })
        .sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn l2_sq_128(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    for i in 0..4 {
        let va0 = _mm512_loadu_ps(ap.add(i * 16));
        let vb0 = _mm512_loadu_ps(bp.add(i * 16));
        let diff0 = _mm512_sub_ps(va0, vb0);
        acc0 = _mm512_fmadd_ps(diff0, diff0, acc0);

        let va1 = _mm512_loadu_ps(ap.add((i + 4) * 16));
        let vb1 = _mm512_loadu_ps(bp.add((i + 4) * 16));
        let diff1 = _mm512_sub_ps(va1, vb1);
        acc1 = _mm512_fmadd_ps(diff1, diff1, acc1);
    }
    let acc = _mm512_add_ps(acc0, acc1);
    _mm512_reduce_add_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn dot_128(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    for i in 0..4 {
        let va0 = _mm512_loadu_ps(ap.add(i * 16));
        let vb0 = _mm512_loadu_ps(bp.add(i * 16));
        acc0 = _mm512_fmadd_ps(va0, vb0, acc0);

        let va1 = _mm512_loadu_ps(ap.add((i + 4) * 16));
        let vb1 = _mm512_loadu_ps(bp.add((i + 4) * 16));
        acc1 = _mm512_fmadd_ps(va1, vb1, acc1);
    }
    let acc = _mm512_add_ps(acc0, acc1);
    _mm512_reduce_add_ps(acc)
}

#[cfg(target_arch = "x86_64")]
unsafe fn avx512_l2_sq_128(a: &[f32], b: &[f32]) -> f32 {
    l2_sq_128(a, b)
}
