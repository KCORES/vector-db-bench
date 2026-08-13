//! Highly optimized L2-squared distance for 128-d float32 vectors.
//! Feature detection is done ONCE at startup; hot path has zero branches for CPU features.

use std::sync::OnceLock;

/// Function pointer to the best available implementation, selected once.
static L2_SQ: OnceLock<fn(&[f32], &[f32]) -> f32> = OnceLock::new();

#[inline(always)]
pub fn l2_distance_sq(a: &[f32], b: &[f32]) -> f32 {
    let f = L2_SQ.get_or_init(select_impl);
    f(a, b)
}

#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    (l2_distance_sq(a, b) as f64).sqrt()
}

fn select_impl() -> fn(&[f32], &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            eprintln!("[distance] using AVX-512");
            return avx512_wrap;
        }
        if is_x86_feature_detected!("avx2") {
            eprintln!("[distance] using AVX2+FMA");
            return avx2_wrap;
        }
    }
    eprintln!("[distance] using scalar");
    scalar_128
}

#[cfg(target_arch = "x86_64")]
fn avx512_wrap(a: &[f32], b: &[f32]) -> f32 {
    unsafe { l2_sq_avx512_128(a.as_ptr(), b.as_ptr()) }
}

#[cfg(target_arch = "x86_64")]
fn avx2_wrap(a: &[f32], b: &[f32]) -> f32 {
    unsafe { l2_sq_avx2_128(a.as_ptr(), b.as_ptr()) }
}

#[inline(always)]
fn scalar_128(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    // safety: callers guarantee len >= 128
    let a = &a[..128];
    let b = &b[..128];
    let mut i = 0;
    while i < 128 {
        let d0 = a[i] - b[i];
        let d1 = a[i + 1] - b[i + 1];
        let d2 = a[i + 2] - b[i + 2];
        let d3 = a[i + 3] - b[i + 3];
        sum += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        i += 4;
    }
    sum
}

/// 128 floats = exactly 8 × 16-wide AVX-512 lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_sq_avx512_128(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;

    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();

    // First 64 floats
    {
        let d0 = _mm512_sub_ps(_mm512_loadu_ps(a), _mm512_loadu_ps(b));
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        let d1 = _mm512_sub_ps(_mm512_loadu_ps(a.add(16)), _mm512_loadu_ps(b.add(16)));
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);
        let d2 = _mm512_sub_ps(_mm512_loadu_ps(a.add(32)), _mm512_loadu_ps(b.add(32)));
        acc2 = _mm512_fmadd_ps(d2, d2, acc2);
        let d3 = _mm512_sub_ps(_mm512_loadu_ps(a.add(48)), _mm512_loadu_ps(b.add(48)));
        acc3 = _mm512_fmadd_ps(d3, d3, acc3);
    }
    // Second 64 floats
    {
        let d0 = _mm512_sub_ps(_mm512_loadu_ps(a.add(64)), _mm512_loadu_ps(b.add(64)));
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        let d1 = _mm512_sub_ps(_mm512_loadu_ps(a.add(80)), _mm512_loadu_ps(b.add(80)));
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);
        let d2 = _mm512_sub_ps(_mm512_loadu_ps(a.add(96)), _mm512_loadu_ps(b.add(96)));
        acc2 = _mm512_fmadd_ps(d2, d2, acc2);
        let d3 = _mm512_sub_ps(_mm512_loadu_ps(a.add(112)), _mm512_loadu_ps(b.add(112)));
        acc3 = _mm512_fmadd_ps(d3, d3, acc3);
    }

    acc0 = _mm512_add_ps(acc0, acc1);
    acc2 = _mm512_add_ps(acc2, acc3);
    acc0 = _mm512_add_ps(acc0, acc2);
    _mm512_reduce_add_ps(acc0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn l2_sq_avx2_128(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut off = 0usize;
    while off < 128 {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(a.add(off)), _mm256_loadu_ps(b.add(off)));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        let d1 = _mm256_sub_ps(
            _mm256_loadu_ps(a.add(off + 8)),
            _mm256_loadu_ps(b.add(off + 8)),
        );
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
        let d2 = _mm256_sub_ps(
            _mm256_loadu_ps(a.add(off + 16)),
            _mm256_loadu_ps(b.add(off + 16)),
        );
        acc2 = _mm256_fmadd_ps(d2, d2, acc2);
        let d3 = _mm256_sub_ps(
            _mm256_loadu_ps(a.add(off + 24)),
            _mm256_loadu_ps(b.add(off + 24)),
        );
        acc3 = _mm256_fmadd_ps(d3, d3, acc3);
        off += 32;
    }

    acc0 = _mm256_add_ps(acc0, acc1);
    acc2 = _mm256_add_ps(acc2, acc3);
    acc0 = _mm256_add_ps(acc0, acc2);

    let hi = _mm256_extractf128_ps(acc0, 1);
    let lo = _mm256_castps256_ps128(acc0);
    let s = _mm_add_ps(lo, hi);
    let sh = _mm_movehdup_ps(s);
    let s2 = _mm_add_ps(s, sh);
    let sh2 = _mm_movehl_ps(s2, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, sh2))
}
