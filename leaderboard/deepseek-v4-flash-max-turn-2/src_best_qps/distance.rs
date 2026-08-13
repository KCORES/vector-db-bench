use std::arch::x86_64::*;

/// Check once at startup whether AVX-512F is available
fn is_avx512_available() -> bool {
    static AVX512_AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVX512_AVAILABLE.get_or_init(|| std::is_x86_feature_detected!("avx512f"))
}

/// Compute L2 squared distance (without sqrt) between two 128-dimensional float32 vectors
/// using AVX-512. Both pointers must be valid and point to at least 128 floats.
/// Returns the squared L2 distance as f32 (before sqrt).
#[target_feature(enable = "avx512f")]
pub unsafe fn l2_squared_avx512(a: *const f32, b: *const f32) -> f32 {
    let mut sum = _mm512_setzero_ps();

    // Load query once into registers (16 floats per register, 8 registers)
    let q0 = _mm512_loadu_ps(a.add(0));
    let q1 = _mm512_loadu_ps(a.add(16));
    let q2 = _mm512_loadu_ps(a.add(32));
    let q3 = _mm512_loadu_ps(a.add(48));
    let q4 = _mm512_loadu_ps(a.add(64));
    let q5 = _mm512_loadu_ps(a.add(80));
    let q6 = _mm512_loadu_ps(a.add(96));
    let q7 = _mm512_loadu_ps(a.add(112));

    // For each base vector chunk, compute diff and FMA
    let b0 = _mm512_loadu_ps(b.add(0));
    let d0 = _mm512_sub_ps(q0, b0);
    sum = _mm512_fmadd_ps(d0, d0, sum);

    let b1 = _mm512_loadu_ps(b.add(16));
    let d1 = _mm512_sub_ps(q1, b1);
    sum = _mm512_fmadd_ps(d1, d1, sum);

    let b2 = _mm512_loadu_ps(b.add(32));
    let d2 = _mm512_sub_ps(q2, b2);
    sum = _mm512_fmadd_ps(d2, d2, sum);

    let b3 = _mm512_loadu_ps(b.add(48));
    let d3 = _mm512_sub_ps(q3, b3);
    sum = _mm512_fmadd_ps(d3, d3, sum);

    let b4 = _mm512_loadu_ps(b.add(64));
    let d4 = _mm512_sub_ps(q4, b4);
    sum = _mm512_fmadd_ps(d4, d4, sum);

    let b5 = _mm512_loadu_ps(b.add(80));
    let d5 = _mm512_sub_ps(q5, b5);
    sum = _mm512_fmadd_ps(d5, d5, sum);

    let b6 = _mm512_loadu_ps(b.add(96));
    let d6 = _mm512_sub_ps(q6, b6);
    sum = _mm512_fmadd_ps(d6, d6, sum);

    let b7 = _mm512_loadu_ps(b.add(112));
    let d7 = _mm512_sub_ps(q7, b7);
    sum = _mm512_fmadd_ps(d7, d7, sum);

    // Horizontal sum
    _mm512_reduce_add_ps(sum)
}

/// Compute L2 distance using AVX-512.
#[target_feature(enable = "avx512f")]
pub unsafe fn l2_distance_avx512(query: &[f32; 128], base: &[f32; 128]) -> f64 {
    let sq = l2_squared_avx512(query.as_ptr(), base.as_ptr());
    (sq as f64).sqrt()
}

/// Fallback L2 squared distance without sqrt.
#[inline(always)]
pub fn l2_squared_fallback(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let mut sum: f32 = 0.0;
    let mut i = 0;
    while i + 8 <= len {
        let d0 = a[i] - b[i];
        let d1 = a[i+1] - b[i+1];
        let d2 = a[i+2] - b[i+2];
        let d3 = a[i+3] - b[i+3];
        let d4 = a[i+4] - b[i+4];
        let d5 = a[i+5] - b[i+5];
        let d6 = a[i+6] - b[i+6];
        let d7 = a[i+7] - b[i+7];
        sum = sum + d0*d0 + d1*d1 + d2*d2 + d3*d3 
                  + d4*d4 + d5*d5 + d6*d6 + d7*d7;
        i += 8;
    }
    while i < len {
        let d = a[i] - b[i];
        sum = sum + d*d;
        i += 1;
    }
    sum
}

/// Compute L2 distance between two vectors (public API).
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    if a.len() >= 128 && is_avx512_available() {
        unsafe {
            let query_arr: &[f32; 128] = &*(a.as_ptr() as *const [f32; 128]);
            let base_arr: &[f32; 128] = &*(b.as_ptr() as *const [f32; 128]);
            return l2_distance_avx512(query_arr, base_arr);
        }
    }
    let sq = l2_squared_fallback(a, b);
    (sq as f64).sqrt()
}
