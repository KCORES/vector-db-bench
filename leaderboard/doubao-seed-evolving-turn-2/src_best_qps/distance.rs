#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return unsafe { l2_distance_avx512(a, b) };
        }
        if is_x86_feature_detected!("avx2") {
            return unsafe { l2_distance_avx2(a, b) };
        }
    }
    l2_distance_scalar(a, b)
}

#[inline(always)]
fn l2_distance_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut sum = 0.0f32;
    let mut i = 0;
    while i < n {
        let d = a[i] - b[i];
        sum += d * d;
        i += 1;
    }
    sum
}

#[target_feature(enable = "avx512f")]
#[cfg(target_arch = "x86_64")]
pub unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    // 128 = 2*64; unroll 4x16 per iter, so for 128 it's 2 iters of 64, total 8 loads per side.
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();

    let mut i = 0;
    while i + 64 <= n {
        let a0 = _mm512_loadu_ps(ap.add(i));
        let b0 = _mm512_loadu_ps(bp.add(i));
        let d0 = _mm512_sub_ps(a0, b0);
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);

        let a1 = _mm512_loadu_ps(ap.add(i + 16));
        let b1 = _mm512_loadu_ps(bp.add(i + 16));
        let d1 = _mm512_sub_ps(a1, b1);
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);

        let a2 = _mm512_loadu_ps(ap.add(i + 32));
        let b2 = _mm512_loadu_ps(bp.add(i + 32));
        let d2 = _mm512_sub_ps(a2, b2);
        acc2 = _mm512_fmadd_ps(d2, d2, acc2);

        let a3 = _mm512_loadu_ps(ap.add(i + 48));
        let b3 = _mm512_loadu_ps(bp.add(i + 48));
        let d3 = _mm512_sub_ps(a3, b3);
        acc3 = _mm512_fmadd_ps(d3, d3, acc3);

        i += 64;
    }

    while i + 16 <= n {
        let a0 = _mm512_loadu_ps(ap.add(i));
        let b0 = _mm512_loadu_ps(bp.add(i));
        let d0 = _mm512_sub_ps(a0, b0);
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        i += 16;
    }

    acc0 = _mm512_add_ps(acc0, acc1);
    acc2 = _mm512_add_ps(acc2, acc3);
    acc0 = _mm512_add_ps(acc0, acc2);
    let mut sum = _mm512_reduce_add_ps(acc0);

    while i < n {
        let d = *ap.add(i) - *bp.add(i);
        sum += d * d;
        i += 1;
    }

    sum
}

#[target_feature(enable = "avx2,fma")]
#[cfg(target_arch = "x86_64")]
pub unsafe fn l2_distance_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut i = 0;
    while i + 32 <= n {
        let a0 = _mm256_loadu_ps(ap.add(i));
        let b0 = _mm256_loadu_ps(bp.add(i));
        let d0 = _mm256_sub_ps(a0, b0);
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);

        let a1 = _mm256_loadu_ps(ap.add(i + 8));
        let b1 = _mm256_loadu_ps(bp.add(i + 8));
        let d1 = _mm256_sub_ps(a1, b1);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);

        let a2 = _mm256_loadu_ps(ap.add(i + 16));
        let b2 = _mm256_loadu_ps(bp.add(i + 16));
        let d2 = _mm256_sub_ps(a2, b2);
        acc2 = _mm256_fmadd_ps(d2, d2, acc2);

        let a3 = _mm256_loadu_ps(ap.add(i + 24));
        let b3 = _mm256_loadu_ps(bp.add(i + 24));
        let d3 = _mm256_sub_ps(a3, b3);
        acc3 = _mm256_fmadd_ps(d3, d3, acc3);

        i += 32;
    }

    while i + 8 <= n {
        let a0 = _mm256_loadu_ps(ap.add(i));
        let b0 = _mm256_loadu_ps(bp.add(i));
        let d0 = _mm256_sub_ps(a0, b0);
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        i += 8;
    }

    acc0 = _mm256_add_ps(acc0, acc1);
    acc2 = _mm256_add_ps(acc2, acc3);
    acc0 = _mm256_add_ps(acc0, acc2);
    let mut arr = [0.0f32; 8];
    _mm256_storeu_ps(arr.as_mut_ptr(), acc0);
    let mut sum = arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7];

    while i < n {
        let d = *ap.add(i) - *bp.add(i);
        sum += d * d;
        i += 1;
    }
    sum
}
