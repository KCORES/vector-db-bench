use std::sync::atomic::{AtomicU8, Ordering};

/// 0=uninit, 1=avx512, 2=avx2, 3=scalar
static SIMD_MODE: AtomicU8 = AtomicU8::new(0);

#[inline(always)]
fn simd_mode() -> u8 {
    let m = SIMD_MODE.load(Ordering::Relaxed);
    if m != 0 {
        return m;
    }
    let mode = {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f") {
                1u8
            } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                2u8
            } else {
                3u8
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            3u8
        }
    };
    SIMD_MODE.store(mode, Ordering::Relaxed);
    mode
}

#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    (l2_distance_sq(a, b) as f64).sqrt()
}

#[inline(always)]
pub fn l2_distance_sq(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    if a.len() == 128 {
        return l2_sq_128(a.as_ptr(), b.as_ptr());
    }
    l2_sq_generic(a, b)
}

#[inline(always)]
pub fn l2_sq_128(a: *const f32, b: *const f32) -> f32 {
    match simd_mode() {
        1 => unsafe { l2_sq_128_avx512(a, b) },
        2 => unsafe { l2_sq_128_avx2(a, b) },
        _ => unsafe {
            l2_sq_generic(
                std::slice::from_raw_parts(a, 128),
                std::slice::from_raw_parts(b, 128),
            )
        },
    }
}

#[inline(always)]
fn l2_sq_generic(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= n {
        let d0 = a[i] - b[i];
        let d1 = a[i + 1] - b[i + 1];
        let d2 = a[i + 2] - b[i + 2];
        let d3 = a[i + 3] - b[i + 3];
        sum0 += d0 * d0;
        sum1 += d1 * d1;
        sum2 += d2 * d2;
        sum3 += d3 * d3;
        i += 4;
    }
    let mut sum = sum0 + sum1 + sum2 + sum3;
    while i < n {
        let d = a[i] - b[i];
        sum += d * d;
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn l2_sq_128_avx2(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    // 4 iters * 32 floats
    for base in [0usize, 32, 64, 96] {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(a.add(base)), _mm256_loadu_ps(b.add(base)));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        let d1 = _mm256_sub_ps(_mm256_loadu_ps(a.add(base + 8)), _mm256_loadu_ps(b.add(base + 8)));
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
        let d2 = _mm256_sub_ps(_mm256_loadu_ps(a.add(base + 16)), _mm256_loadu_ps(b.add(base + 16)));
        acc2 = _mm256_fmadd_ps(d2, d2, acc2);
        let d3 = _mm256_sub_ps(_mm256_loadu_ps(a.add(base + 24)), _mm256_loadu_ps(b.add(base + 24)));
        acc3 = _mm256_fmadd_ps(d3, d3, acc3);
    }

    let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn l2_sq_128_avx512(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();

    // 128 floats = 8 ZMM; process 4 at a time twice
    for base in [0usize, 64] {
        let d0 = _mm512_sub_ps(_mm512_loadu_ps(a.add(base)), _mm512_loadu_ps(b.add(base)));
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        let d1 = _mm512_sub_ps(
            _mm512_loadu_ps(a.add(base + 16)),
            _mm512_loadu_ps(b.add(base + 16)),
        );
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);
        let d2 = _mm512_sub_ps(
            _mm512_loadu_ps(a.add(base + 32)),
            _mm512_loadu_ps(b.add(base + 32)),
        );
        acc2 = _mm512_fmadd_ps(d2, d2, acc2);
        let d3 = _mm512_sub_ps(
            _mm512_loadu_ps(a.add(base + 48)),
            _mm512_loadu_ps(b.add(base + 48)),
        );
        acc3 = _mm512_fmadd_ps(d3, d3, acc3);
    }

    let acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    _mm512_reduce_add_ps(acc)
}

#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn l2_sq_128_avx2(_a: *const f32, _b: *const f32) -> f32 {
    0.0
}
#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn l2_sq_128_avx512(_a: *const f32, _b: *const f32) -> f32 {
    0.0
}
