use std::sync::OnceLock;

static DIST_FN: OnceLock<unsafe fn(&[f32], &[f32]) -> f32> = OnceLock::new();

/// Compute L2 (Euclidean) distance between two vectors (for API).
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    let f = get_dist_sq_fn();
    let sq = unsafe { f(a, b) };
    (sq.max(0.0) as f64).sqrt()
}

/// Get the best available squared-distance function (cached after first call).
pub fn get_dist_sq_fn() -> unsafe fn(&[f32], &[f32]) -> f32 {
    *DIST_FN.get_or_init(select_dist_fn)
}

fn select_dist_fn() -> unsafe fn(&[f32], &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return dist_sq_avx512;
        }
    }
    dist_sq_scalar
}

/// AVX-512 squared L2 distance — public so it can be inlined into
/// other #[target_feature(enable = "avx512f")] functions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub unsafe fn dist_sq_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc = _mm512_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let va = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i));
        let diff = _mm512_sub_ps(va, vb);
        acc = _mm512_fmadd_ps(diff, diff, acc);
        i += 16;
    }
    let mut result = _mm512_reduce_add_ps(acc);
    while i < n {
        let d = *a.get_unchecked(i) - *b.get_unchecked(i);
        result += d * d;
        i += 1;
    }
    result
}

pub unsafe fn dist_sq_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut sum = 0.0f32;
    for i in 0..n {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum
}
