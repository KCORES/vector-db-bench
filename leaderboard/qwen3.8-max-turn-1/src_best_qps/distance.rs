//! L2 distance kernels: scalar fallback + AVX-512 path for 128-dim vectors.
//!
//! A 128-dim f32 vector is exactly 8 AVX-512 (512-bit) registers, which makes
//! the AVX-512 path very efficient.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use std::sync::OnceLock;

pub const DIM: usize = 128;

/// Cached AVX-512F availability.
pub fn has_avx512() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            is_x86_feature_detected!("avx512f")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// Euclidean (L2) distance between two vectors.
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_squared(a, b).sqrt()
}

/// Squared L2 distance between two vectors.
pub fn l2_squared(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if n == DIM && has_avx512() {
            return unsafe { l2sq128_avx512(a.as_ptr(), b.as_ptr()) as f64 };
        }
    }
    l2sq_scalar(a, b, n) as f64
}

/// Portable scalar squared-distance over the first `n` lanes.
#[inline]
pub(crate) fn l2sq_scalar(a: &[f32], b: &[f32], n: usize) -> f32 {
    let mut s = 0f32;
    for i in 0..n {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

/// Squared L2 between two 128-dim vectors using AVX-512.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn l2sq128_avx512(a: *const f32, b: *const f32) -> f32 {
    let mut acc = _mm512_setzero_ps();
    for i in 0..(DIM / 16) {
        let va = _mm512_loadu_ps(a.add(i * 16));
        let vb = _mm512_loadu_ps(b.add(i * 16));
        let d = _mm512_sub_ps(va, vb);
        acc = _mm512_fmadd_ps(d, d, acc);
    }
    _mm512_reduce_add_ps(acc)
}
