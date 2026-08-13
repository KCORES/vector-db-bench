use std::arch::x86_64::*;

/// Function pointer type for distance computation
type DistFunc = unsafe fn(&[f32], &[f32]) -> f64;

/// Select the best distance function at startup
fn select_dist_func() -> DistFunc {
    if std::is_x86_feature_detected!("avx512f") {
        avx512_l2_sq
    } else if std::is_x86_feature_detected!("avx2") {
        avx2_l2_sq
    } else {
        scalar_l2_sq
    }
}

/// Get the distance function pointer (cached after first call)
fn dist_func() -> DistFunc {
    use std::sync::OnceLock;
    static FUNC: OnceLock<DistFunc> = OnceLock::new();
    *FUNC.get_or_init(select_dist_func)
}

/// Public API: compute squared L2 distance
#[inline(always)]
pub fn l2_distance_sq(a: &[f32], b: &[f32]) -> f64 {
    unsafe { dist_func()(a, b) }
}

#[target_feature(enable = "avx512f")]
unsafe fn avx512_l2_sq(a: &[f32], b: &[f32]) -> f64 {
    let len = a.len();
    let mut sum = _mm512_setzero_ps();
    let mut i = 0;

    while i + 16 <= len {
        let va = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i));
        let diff = _mm512_sub_ps(va, vb);
        sum = _mm512_fmadd_ps(diff, diff, sum);
        i += 16;
    }

    let sum256 = _mm256_add_ps(
        _mm512_castps512_ps256(sum),
        _mm512_extractf32x8_ps::<1>(sum),
    );
    let sum128 = _mm_add_ps(
        _mm256_castps256_ps128(sum256),
        _mm256_extractf128_ps::<1>(sum256),
    );
    let sum64 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
    let sum32 = _mm_add_ss(sum64, _mm_shuffle_ps::<1>(sum64, sum64));
    let mut total = _mm_cvtss_f32(sum32) as f64;

    while i < len {
        let diff = a[i] - b[i];
        total += (diff * diff) as f64;
        i += 1;
    }

    total
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_l2_sq(a: &[f32], b: &[f32]) -> f64 {
    let len = a.len();
    let mut sum = _mm256_setzero_ps();
    let mut i = 0;

    while i + 8 <= len {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        let diff = _mm256_sub_ps(va, vb);
        sum = _mm256_fmadd_ps(diff, diff, sum);
        i += 8;
    }

    let sum128 = _mm_add_ps(
        _mm256_castps256_ps128(sum),
        _mm256_extractf128_ps::<1>(sum),
    );
    let sum64 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
    let sum32 = _mm_add_ss(sum64, _mm_shuffle_ps::<1>(sum64, sum64));
    let mut total = _mm_cvtss_f32(sum32) as f64;

    while i < len {
        let diff = a[i] - b[i];
        total += (diff * diff) as f64;
        i += 1;
    }

    total
}

fn scalar_l2_sq(a: &[f32], b: &[f32]) -> f64 {
    let mut sum: f64 = 0.0;
    for i in 0..a.len() {
        let diff = a[i] - b[i];
        sum += (diff * diff) as f64;
    }
    sum
}

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_distance_sq(a, b).sqrt()
}
