#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Compute L2 (Euclidean) distance between two vectors.
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    let sq = l2_distance_sq(a, b);
    (sq as f64).sqrt()
}

/// Compute squared L2 distance in f32.
#[inline(always)]
pub fn l2_distance_sq(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        unsafe { l2_distance_sq_avx512(a.as_ptr(), b.as_ptr(), a.len()) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        a.iter().zip(b.iter()).map(|(x, y)| { let d = x - y; d * d }).sum()
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_sq_avx512(a: *const f32, b: *const f32, n: usize) -> f32 {
    let chunks = n / 16;
    let mut sum = _mm512_setzero_ps();
    for i in 0..chunks {
        let va = _mm512_loadu_ps(a.add(i * 16));
        let vb = _mm512_loadu_ps(b.add(i * 16));
        let diff = _mm512_sub_ps(va, vb);
        sum = _mm512_fmadd_ps(diff, diff, sum);
    }
    let mut result = _mm512_reduce_add_ps(sum);
    for i in (chunks * 16)..n {
        let d = *a.add(i) - *b.add(i);
        result += d * d;
    }
    result
}

/// Find the nearest centroid for a given vector.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn find_nearest_centroid_128(
    vector: *const f32,
    centroids: *const f32,
    n_centroids: usize,
) -> (f32, usize) {
    let v0 = _mm512_loadu_ps(vector);
    let v1 = _mm512_loadu_ps(vector.add(16));
    let v2 = _mm512_loadu_ps(vector.add(32));
    let v3 = _mm512_loadu_ps(vector.add(48));
    let v4 = _mm512_loadu_ps(vector.add(64));
    let v5 = _mm512_loadu_ps(vector.add(80));
    let v6 = _mm512_loadu_ps(vector.add(96));
    let v7 = _mm512_loadu_ps(vector.add(112));

    let mut min_dist = f32::MAX;
    let mut min_idx = 0usize;

    for c in 0..n_centroids {
        let base = centroids.add(c * 128);
        let d0 = _mm512_sub_ps(_mm512_loadu_ps(base), v0);
        let d1 = _mm512_sub_ps(_mm512_loadu_ps(base.add(16)), v1);
        let d2 = _mm512_sub_ps(_mm512_loadu_ps(base.add(32)), v2);
        let d3 = _mm512_sub_ps(_mm512_loadu_ps(base.add(48)), v3);
        let d4 = _mm512_sub_ps(_mm512_loadu_ps(base.add(64)), v4);
        let d5 = _mm512_sub_ps(_mm512_loadu_ps(base.add(80)), v5);
        let d6 = _mm512_sub_ps(_mm512_loadu_ps(base.add(96)), v6);
        let d7 = _mm512_sub_ps(_mm512_loadu_ps(base.add(112)), v7);

        let mut sum = _mm512_setzero_ps();
        sum = _mm512_fmadd_ps(d0, d0, sum);
        sum = _mm512_fmadd_ps(d1, d1, sum);
        sum = _mm512_fmadd_ps(d2, d2, sum);
        sum = _mm512_fmadd_ps(d3, d3, sum);
        sum = _mm512_fmadd_ps(d4, d4, sum);
        sum = _mm512_fmadd_ps(d5, d5, sum);
        sum = _mm512_fmadd_ps(d6, d6, sum);
        sum = _mm512_fmadd_ps(d7, d7, sum);

        let dist = _mm512_reduce_add_ps(sum);
        if dist < min_dist {
            min_dist = dist;
            min_idx = c;
        }
    }

    (min_dist, min_idx)
}

/// Find the top-n nearest centroids.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn find_top_n_centroids_128(
    query: *const f32,
    centroids: *const f32,
    n_centroids: usize,
    top_n: usize,
) -> Vec<(f32, usize)> {
    let mut dists: Vec<(f32, usize)> = Vec::with_capacity(n_centroids);

    let q0 = _mm512_loadu_ps(query);
    let q1 = _mm512_loadu_ps(query.add(16));
    let q2 = _mm512_loadu_ps(query.add(32));
    let q3 = _mm512_loadu_ps(query.add(48));
    let q4 = _mm512_loadu_ps(query.add(64));
    let q5 = _mm512_loadu_ps(query.add(80));
    let q6 = _mm512_loadu_ps(query.add(96));
    let q7 = _mm512_loadu_ps(query.add(112));

    for c in 0..n_centroids {
        let base = centroids.add(c * 128);
        let d0 = _mm512_sub_ps(_mm512_loadu_ps(base), q0);
        let d1 = _mm512_sub_ps(_mm512_loadu_ps(base.add(16)), q1);
        let d2 = _mm512_sub_ps(_mm512_loadu_ps(base.add(32)), q2);
        let d3 = _mm512_sub_ps(_mm512_loadu_ps(base.add(48)), q3);
        let d4 = _mm512_sub_ps(_mm512_loadu_ps(base.add(64)), q4);
        let d5 = _mm512_sub_ps(_mm512_loadu_ps(base.add(80)), q5);
        let d6 = _mm512_sub_ps(_mm512_loadu_ps(base.add(96)), q6);
        let d7 = _mm512_sub_ps(_mm512_loadu_ps(base.add(112)), q7);

        let mut sum = _mm512_setzero_ps();
        sum = _mm512_fmadd_ps(d0, d0, sum);
        sum = _mm512_fmadd_ps(d1, d1, sum);
        sum = _mm512_fmadd_ps(d2, d2, sum);
        sum = _mm512_fmadd_ps(d3, d3, sum);
        sum = _mm512_fmadd_ps(d4, d4, sum);
        sum = _mm512_fmadd_ps(d5, d5, sum);
        sum = _mm512_fmadd_ps(d6, d6, sum);
        sum = _mm512_fmadd_ps(d7, d7, sum);

        dists.push((_mm512_reduce_add_ps(sum), c));
    }

    dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    dists.truncate(top_n);
    dists
}

/// Scan a cluster of f32 128-dim vectors with callback.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn scan_cluster_128<F: FnMut(f32, usize)>(
    query: *const f32,
    data: *const f32,
    n: usize,
    mut callback: F,
) {
    let q0 = _mm512_loadu_ps(query);
    let q1 = _mm512_loadu_ps(query.add(16));
    let q2 = _mm512_loadu_ps(query.add(32));
    let q3 = _mm512_loadu_ps(query.add(48));
    let q4 = _mm512_loadu_ps(query.add(64));
    let q5 = _mm512_loadu_ps(query.add(80));
    let q6 = _mm512_loadu_ps(query.add(96));
    let q7 = _mm512_loadu_ps(query.add(112));

    for i in 0..n {
        let base = data.add(i * 128);

        if i + 4 < n {
            _mm_prefetch(base.add(512) as *const i8, _MM_HINT_T0);
        }

        let d0 = _mm512_sub_ps(_mm512_loadu_ps(base), q0);
        let d1 = _mm512_sub_ps(_mm512_loadu_ps(base.add(16)), q1);
        let d2 = _mm512_sub_ps(_mm512_loadu_ps(base.add(32)), q2);
        let d3 = _mm512_sub_ps(_mm512_loadu_ps(base.add(48)), q3);
        let d4 = _mm512_sub_ps(_mm512_loadu_ps(base.add(64)), q4);
        let d5 = _mm512_sub_ps(_mm512_loadu_ps(base.add(80)), q5);
        let d6 = _mm512_sub_ps(_mm512_loadu_ps(base.add(96)), q6);
        let d7 = _mm512_sub_ps(_mm512_loadu_ps(base.add(112)), q7);

        let mut sum = _mm512_setzero_ps();
        sum = _mm512_fmadd_ps(d0, d0, sum);
        sum = _mm512_fmadd_ps(d1, d1, sum);
        sum = _mm512_fmadd_ps(d2, d2, sum);
        sum = _mm512_fmadd_ps(d3, d3, sum);
        sum = _mm512_fmadd_ps(d4, d4, sum);
        sum = _mm512_fmadd_ps(d5, d5, sum);
        sum = _mm512_fmadd_ps(d6, d6, sum);
        sum = _mm512_fmadd_ps(d7, d7, sum);

        callback(_mm512_reduce_add_ps(sum), i);
    }
}

/// Scan a cluster of f16 128-dim vectors (stored as u16 bit patterns).
/// Loads f16, converts to f32, computes distance.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn scan_cluster_f16_128<F: FnMut(f32, usize)>(
    query: *const f32,
    data: *const u16,  // f16 bit patterns, n * 128 u16 values
    n: usize,
    mut callback: F,
) {
    let q0 = _mm512_loadu_ps(query);
    let q1 = _mm512_loadu_ps(query.add(16));
    let q2 = _mm512_loadu_ps(query.add(32));
    let q3 = _mm512_loadu_ps(query.add(48));
    let q4 = _mm512_loadu_ps(query.add(64));
    let q5 = _mm512_loadu_ps(query.add(80));
    let q6 = _mm512_loadu_ps(query.add(96));
    let q7 = _mm512_loadu_ps(query.add(112));

    for i in 0..n {
        let base = data.add(i * 128);

        // Prefetch ahead
        if i + 8 < n {
            _mm_prefetch(base.add(1024) as *const i8, _MM_HINT_T0);
        }

        // Load 16 f16 values (32 bytes) and convert to f32
        let h0 = _mm256_loadu_si256(base as *const __m256i);
        let v0 = _mm512_cvtph_ps(h0);
        let h1 = _mm256_loadu_si256(base.add(16) as *const __m256i);
        let v1 = _mm512_cvtph_ps(h1);
        let h2 = _mm256_loadu_si256(base.add(32) as *const __m256i);
        let v2 = _mm512_cvtph_ps(h2);
        let h3 = _mm256_loadu_si256(base.add(48) as *const __m256i);
        let v3 = _mm512_cvtph_ps(h3);
        let h4 = _mm256_loadu_si256(base.add(64) as *const __m256i);
        let v4 = _mm512_cvtph_ps(h4);
        let h5 = _mm256_loadu_si256(base.add(80) as *const __m256i);
        let v5 = _mm512_cvtph_ps(h5);
        let h6 = _mm256_loadu_si256(base.add(96) as *const __m256i);
        let v6 = _mm512_cvtph_ps(h6);
        let h7 = _mm256_loadu_si256(base.add(112) as *const __m256i);
        let v7 = _mm512_cvtph_ps(h7);

        let d0 = _mm512_sub_ps(v0, q0);
        let d1 = _mm512_sub_ps(v1, q1);
        let d2 = _mm512_sub_ps(v2, q2);
        let d3 = _mm512_sub_ps(v3, q3);
        let d4 = _mm512_sub_ps(v4, q4);
        let d5 = _mm512_sub_ps(v5, q5);
        let d6 = _mm512_sub_ps(v6, q6);
        let d7 = _mm512_sub_ps(v7, q7);

        let mut sum = _mm512_setzero_ps();
        sum = _mm512_fmadd_ps(d0, d0, sum);
        sum = _mm512_fmadd_ps(d1, d1, sum);
        sum = _mm512_fmadd_ps(d2, d2, sum);
        sum = _mm512_fmadd_ps(d3, d3, sum);
        sum = _mm512_fmadd_ps(d4, d4, sum);
        sum = _mm512_fmadd_ps(d5, d5, sum);
        sum = _mm512_fmadd_ps(d6, d6, sum);
        sum = _mm512_fmadd_ps(d7, d7, sum);

        callback(_mm512_reduce_add_ps(sum), i);
    }
}

/// Convert f32 vectors to f16 (stored as u16 bit patterns).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn convert_f32_to_f16(src: *const f32, dst: *mut u16, n_floats: usize) {
    let chunks = n_floats / 16;
    for i in 0..chunks {
        let v = _mm512_loadu_ps(src.add(i * 16));
        let h = _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_si256(dst.add(i * 16) as *mut __m256i, h);
    }
    // Handle remaining (shouldn't happen for 128-dim vectors)
    for i in (chunks * 16)..n_floats {
        let val = *src.add(i);
        let h = _mm_cvtps_ph(_mm_set_ss(val), _MM_FROUND_TO_NEAREST_INT);
        *dst.add(i) = _mm_extract_epi16(h, 0) as u16;
    }
}
