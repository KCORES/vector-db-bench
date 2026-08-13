#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Compute squared L2 distance between two 128-dimensional vectors using AVX-512 (unsafe, no bounds checks)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn l2_squared_ptr(a: *const f32, b: *const f32) -> f32 {
    let mut sum = _mm512_setzero_ps();

    // Manually unrolled loop for 8 chunks of 16 f32s each (8*16=128)
    let a_vec = _mm512_loadu_ps(a.add(0 * 16));
    let b_vec = _mm512_loadu_ps(b.add(0 * 16));
    let diff = _mm512_sub_ps(a_vec, b_vec);
    sum = _mm512_add_ps(sum, _mm512_mul_ps(diff, diff));

    let a_vec = _mm512_loadu_ps(a.add(1 * 16));
    let b_vec = _mm512_loadu_ps(b.add(1 * 16));
    let diff = _mm512_sub_ps(a_vec, b_vec);
    sum = _mm512_add_ps(sum, _mm512_mul_ps(diff, diff));

    let a_vec = _mm512_loadu_ps(a.add(2 * 16));
    let b_vec = _mm512_loadu_ps(b.add(2 * 16));
    let diff = _mm512_sub_ps(a_vec, b_vec);
    sum = _mm512_add_ps(sum, _mm512_mul_ps(diff, diff));

    let a_vec = _mm512_loadu_ps(a.add(3 * 16));
    let b_vec = _mm512_loadu_ps(b.add(3 * 16));
    let diff = _mm512_sub_ps(a_vec, b_vec);
    sum = _mm512_add_ps(sum, _mm512_mul_ps(diff, diff));

    let a_vec = _mm512_loadu_ps(a.add(4 * 16));
    let b_vec = _mm512_loadu_ps(b.add(4 * 16));
    let diff = _mm512_sub_ps(a_vec, b_vec);
    sum = _mm512_add_ps(sum, _mm512_mul_ps(diff, diff));

    let a_vec = _mm512_loadu_ps(a.add(5 * 16));
    let b_vec = _mm512_loadu_ps(b.add(5 * 16));
    let diff = _mm512_sub_ps(a_vec, b_vec);
    sum = _mm512_add_ps(sum, _mm512_mul_ps(diff, diff));

    let a_vec = _mm512_loadu_ps(a.add(6 * 16));
    let b_vec = _mm512_loadu_ps(b.add(6 * 16));
    let diff = _mm512_sub_ps(a_vec, b_vec);
    sum = _mm512_add_ps(sum, _mm512_mul_ps(diff, diff));

    let a_vec = _mm512_loadu_ps(a.add(7 * 16));
    let b_vec = _mm512_loadu_ps(b.add(7 * 16));
    let diff = _mm512_sub_ps(a_vec, b_vec);
    sum = _mm512_add_ps(sum, _mm512_mul_ps(diff, diff));

    _mm512_reduce_add_ps(sum)
}

/// Compute squared L2 distance between two slices (safe, with bounds checks)
pub fn l2_squared(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);
    unsafe { l2_squared_ptr(a.as_ptr(), b.as_ptr()) }
}

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_squared(a, b).sqrt() as f64
}
