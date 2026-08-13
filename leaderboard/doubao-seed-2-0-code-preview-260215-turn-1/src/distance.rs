use std::arch::x86_64::*;

#[inline(always)]
pub fn l2_distance_squared(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), 128);

    unsafe {
        let mut sum = _mm512_setzero_ps();
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        // 128 floats = 8 x 512-bit registers (each holds 16 f32)
        for i in 0..8 {
            let a_chunk = _mm512_loadu_ps(a_ptr.add(i * 16));
            let b_chunk = _mm512_loadu_ps(b_ptr.add(i * 16));
            let diff = _mm512_sub_ps(a_chunk, b_chunk);
            let squared = _mm512_mul_ps(diff, diff);
            sum = _mm512_add_ps(sum, squared);
        }

        // Sum the 16 f32 elements in sum: split into two 256-bit chunks, convert to f64, add, then sum the array
        let sum_low = _mm512_extractf32x8_ps(sum, 0);
        let sum_high = _mm512_extractf32x8_ps(sum, 1);
        let sum_low_f64 = _mm512_cvtps_pd(sum_low);
        let sum_high_f64 = _mm512_cvtps_pd(sum_high);
        let sum_f64 = _mm512_add_pd(sum_low_f64, sum_high_f64);
        
        let mut sum_arr = [0.0f64; 8];
        _mm512_storeu_pd(sum_arr.as_mut_ptr(), sum_f64);
        sum_arr.iter().sum()
    }
}

#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_distance_squared(a, b).sqrt()
}
