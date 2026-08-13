const DIM: usize = 128;

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if a.len() == DIM && std::is_x86_feature_detected!("avx512f") {
            let d = unsafe { l2_squared_128_avx512(a.as_ptr(), b.as_ptr()) };
            return (d as f64).sqrt();
        }
    }

    let mut sum = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y) as f64;
        sum += d * d;
    }
    sum.sqrt()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_squared_128_avx512(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;

    let mut acc = _mm512_setzero_ps();
    for off in (0..DIM).step_by(16) {
        let va = _mm512_loadu_ps(a.add(off));
        let vb = _mm512_loadu_ps(b.add(off));
        let d = _mm512_sub_ps(va, vb);
        acc = _mm512_add_ps(acc, _mm512_mul_ps(d, d));
    }
    _mm512_reduce_add_ps(acc)
}
