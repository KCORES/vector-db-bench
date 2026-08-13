#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Compute L2 (Euclidean) distance between two vectors. Returns f64.
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_distance_sq(a, b).sqrt() as f64
}

/// Compute squared L2 distance between two vectors. Returns f32 for SIMD performance.
#[inline]
pub fn l2_distance_sq(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return unsafe { l2_distance_sq_avx512(a, b) };
        }
    }
    l2_distance_sq_scalar(a, b)
}

#[inline]
fn l2_distance_sq_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..a.len().min(b.len()) {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn l2_distance_sq_avx512(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    let mut i = 0;
    while i + 32 <= len {
        let a0 = _mm512_loadu_ps(pa.add(i));
        let b0 = _mm512_loadu_ps(pb.add(i));
        let d0 = _mm512_sub_ps(a0, b0);
        sum0 = _mm512_fmadd_ps(d0, d0, sum0);
        let a1 = _mm512_loadu_ps(pa.add(i + 16));
        let b1 = _mm512_loadu_ps(pb.add(i + 16));
        let d1 = _mm512_sub_ps(a1, b1);
        sum1 = _mm512_fmadd_ps(d1, d1, sum1);
        i += 32;
    }
    if i + 16 <= len {
        let a0 = _mm512_loadu_ps(pa.add(i));
        let b0 = _mm512_loadu_ps(pb.add(i));
        let d0 = _mm512_sub_ps(a0, b0);
        sum0 = _mm512_fmadd_ps(d0, d0, sum0);
        i += 16;
    }
    let total = _mm512_add_ps(sum0, sum1);
    let mut result = _mm512_reduce_add_ps(total);
    while i < len {
        let d = *pa.add(i) - *pb.add(i);
        result += d * d;
        i += 1;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_l2_distance() {
        let a = vec![1.0f32, 2.0, 3.0];
        let b = vec![4.0f32, 5.0, 6.0];
        let d = l2_distance(&a, &b);
        assert!((d - (27.0f64).sqrt()).abs() < 1e-6);
    }

    #[test]
    fn test_l2_distance_sq() {
        let a = vec![1.0f32, 2.0, 3.0];
        let b = vec![4.0f32, 5.0, 6.0];
        let d = l2_distance_sq(&a, &b);
        assert!((d - 27.0f32).abs() < 1e-5);
    }
}
