#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Public API: true Euclidean (L2) distance as f64.
#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    (l2_sq(a, b) as f64).sqrt()
}

/// Squared L2 distance in f32 (used internally, avoids sqrt).
#[inline]
pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            if a.len() == 128 {
                return unsafe { l2_sq_avx512_128(a.as_ptr(), b.as_ptr()) };
            }
            return unsafe { l2_sq_avx512(a, b) };
        }
    }
    l2_sq_scalar(a, b)
}

/// Dot product in f32 (used for k-means assignment trick).
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            if a.len() == 128 {
                return unsafe { dot_avx512_128(a.as_ptr(), b.as_ptr()) };
            }
            return unsafe { dot_avx512(a, b) };
        }
    }
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
fn l2_sq_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0f32;
    for i in 0..a.len().min(b.len()) {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_sq_avx512_128(a: *const f32, b: *const f32) -> f32 {
    let d0 = _mm512_sub_ps(_mm512_loadu_ps(a), _mm512_loadu_ps(b));
    let d1 = _mm512_sub_ps(_mm512_loadu_ps(a.add(16)), _mm512_loadu_ps(b.add(16)));
    let d2 = _mm512_sub_ps(_mm512_loadu_ps(a.add(32)), _mm512_loadu_ps(b.add(32)));
    let d3 = _mm512_sub_ps(_mm512_loadu_ps(a.add(48)), _mm512_loadu_ps(b.add(48)));
    let mut acc0 = _mm512_mul_ps(d0, d0);
    let mut acc1 = _mm512_mul_ps(d1, d1);
    let mut acc2 = _mm512_mul_ps(d2, d2);
    let mut acc3 = _mm512_mul_ps(d3, d3);
    let d4 = _mm512_sub_ps(_mm512_loadu_ps(a.add(64)), _mm512_loadu_ps(b.add(64)));
    let d5 = _mm512_sub_ps(_mm512_loadu_ps(a.add(80)), _mm512_loadu_ps(b.add(80)));
    let d6 = _mm512_sub_ps(_mm512_loadu_ps(a.add(96)), _mm512_loadu_ps(b.add(96)));
    let d7 = _mm512_sub_ps(_mm512_loadu_ps(a.add(112)), _mm512_loadu_ps(b.add(112)));
    acc0 = _mm512_fmadd_ps(d4, d4, acc0);
    acc1 = _mm512_fmadd_ps(d5, d5, acc1);
    acc2 = _mm512_fmadd_ps(d6, d6, acc2);
    acc3 = _mm512_fmadd_ps(d7, d7, acc3);
    let s = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    _mm512_reduce_add_ps(s)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_sq_avx512(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = _mm512_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let d = _mm512_sub_ps(
            _mm512_loadu_ps(a.as_ptr().add(i)),
            _mm512_loadu_ps(b.as_ptr().add(i)),
        );
        acc = _mm512_fmadd_ps(d, d, acc);
        i += 16;
    }
    let mut s = _mm512_reduce_add_ps(acc);
    while i < n {
        let d = a[i] - b[i];
        s += d * d;
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_avx512_128(a: *const f32, b: *const f32) -> f32 {
    let mut acc0 = _mm512_mul_ps(_mm512_loadu_ps(a), _mm512_loadu_ps(b));
    let mut acc1 = _mm512_mul_ps(_mm512_loadu_ps(a.add(16)), _mm512_loadu_ps(b.add(16)));
    let mut acc2 = _mm512_mul_ps(_mm512_loadu_ps(a.add(32)), _mm512_loadu_ps(b.add(32)));
    let mut acc3 = _mm512_mul_ps(_mm512_loadu_ps(a.add(48)), _mm512_loadu_ps(b.add(48)));
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(64)), _mm512_loadu_ps(b.add(64)), acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(80)), _mm512_loadu_ps(b.add(80)), acc1);
    acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(96)), _mm512_loadu_ps(b.add(96)), acc2);
    acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(112)), _mm512_loadu_ps(b.add(112)), acc3);
    let s = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    _mm512_reduce_add_ps(s)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_avx512(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = _mm512_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        acc = _mm512_fmadd_ps(
            _mm512_loadu_ps(a.as_ptr().add(i)),
            _mm512_loadu_ps(b.as_ptr().add(i)),
            acc,
        );
        i += 16;
    }
    let mut s = _mm512_reduce_add_ps(acc);
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}
