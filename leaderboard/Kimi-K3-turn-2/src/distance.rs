use std::arch::x86_64::*;

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    if std::is_x86_feature_detected!("avx512f") {
        unsafe { l2_distance_avx512(a, b) }
    } else if std::is_x86_feature_detected!("avx2") {
        unsafe { l2_distance_avx2(a, b) }
    } else {
        l2_distance_scalar(a, b)
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = _mm512_setzero_ps();
    let mut i = 0;
    while i + 16 <= a.len() {
        let va = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i));
        let diff = _mm512_sub_ps(va, vb);
        sum = _mm512_fmadd_ps(diff, diff, sum);
        i += 16;
    }
    let mut arr: [f32; 16] = [0.0; 16];
    _mm512_storeu_ps(arr.as_mut_ptr(), sum);
    let mut s: f32 = arr.iter().sum();
    while i < a.len() {
        let d = a[i] - b[i];
        s += d * d;
        i += 1;
    }
    s as f64
}

#[target_feature(enable = "avx2")]
unsafe fn l2_distance_avx2(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= a.len() {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        let diff = _mm256_sub_ps(va, vb);
        sum = _mm256_fmadd_ps(diff, diff, sum);
        i += 8;
    }
    let mut arr: [f32; 8] = [0.0; 8];
    _mm256_storeu_ps(arr.as_mut_ptr(), sum);
    let mut s: f32 = arr.iter().sum();
    while i < a.len() {
        let d = a[i] - b[i];
        s += d * d;
        i += 1;
    }
    s as f64
}

fn l2_distance_scalar(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = *x - *y;
            (d * d) as f64
        })
        .sum()
}
