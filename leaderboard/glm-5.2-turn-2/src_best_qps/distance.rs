use std::arch::x86_64::*;

/// Compute L2 (Euclidean) distance between two vectors.
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_dist_sq(a, b).sqrt() as f64
}

/// Compute squared L2 distance (f32), dispatching to best SIMD.
#[inline]
pub fn l2_dist_sq(a: &[f32], b: &[f32]) -> f32 {
    unsafe {
        if std::arch::is_x86_feature_detected!("avx512f") {
            l2_dist_sq_avx512(a, b)
        } else if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            l2_dist_sq_avx2(a, b)
        } else {
            l2_dist_sq_scalar(a, b)
        }
    }
}

/// Find the index of the nearest centroid (for k-means assignment).
pub fn find_nearest_centroid(query: &[f32], centroids: &[f32], nlist: usize, dim: usize) -> usize {
    unsafe {
        if std::arch::is_x86_feature_detected!("avx512f") {
            find_nearest_centroid_avx512(query, centroids, nlist, dim).1
        } else {
            find_nearest_centroid_scalar(query, centroids, nlist, dim).1
        }
    }
}

/// Find the nprobe nearest centroids, returning indices sorted by distance.
pub fn find_nearest_centroids(
    query: &[f32],
    centroids: &[f32],
    nlist: usize,
    dim: usize,
    nprobe: usize,
) -> Vec<usize> {
    let np = nprobe.min(nlist);
    let mut dists: Vec<(f32, usize)> = unsafe {
        if std::arch::is_x86_feature_detected!("avx512f") {
            find_nearest_centroids_avx512(query, centroids, nlist, dim)
        } else {
            (0..nlist)
                .map(|c| {
                    let v = &centroids[c * dim..(c + 1) * dim];
                    (l2_dist_sq_scalar(query, v), c)
                })
                .collect()
        }
    };
    if dists.len() > np {
        dists.select_nth_unstable_by(np, |a, b| a.0.total_cmp(&b.0));
        dists.truncate(np);
    }
    dists.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    dists.into_iter().map(|(_, c)| c).collect()
}

/// Scan a contiguous range of uint8-quantized vectors, pushing (dist_sq, index) pairs.
pub fn scan_u8(
    query_q: &[u8],
    data: &[u8],
    start: usize,
    end: usize,
    dim: usize,
    out: &mut Vec<(i32, usize)>,
) {
    unsafe {
        if std::arch::is_x86_feature_detected!("avx512bw") {
            scan_u8_avx512(query_q, data, start, end, dim, out);
        } else {
            for i in start..end {
                let v = data.get_unchecked(i * dim..(i + 1) * dim);
                let mut s = 0i32;
                for j in 0..dim {
                    let d = query_q[j] as i32 - v[j] as i32;
                    s += d * d;
                }
                out.push((s, i));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// AVX-512 f32 implementations
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn l2_dist_sq_avx512(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut acc = _mm512_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let va = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i));
        let diff = _mm512_sub_ps(va, vb);
        acc = _mm512_fmadd_ps(diff, diff, acc);
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(acc);
    while i < n {
        let d = *a.get_unchecked(i) - *b.get_unchecked(i);
        sum += d * d;
        i += 1;
    }
    sum
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn find_nearest_centroid_avx512(
    query: &[f32],
    centroids: &[f32],
    nlist: usize,
    dim: usize,
) -> (f32, usize) {
    let mut best_dist = f32::INFINITY;
    let mut best_idx = 0usize;
    for c in 0..nlist {
        let centroid = centroids.get_unchecked(c * dim..(c + 1) * dim);
        let mut acc = _mm512_setzero_ps();
        let mut i = 0;
        while i + 16 <= dim {
            let va = _mm512_loadu_ps(query.as_ptr().add(i));
            let vb = _mm512_loadu_ps(centroid.as_ptr().add(i));
            let diff = _mm512_sub_ps(va, vb);
            acc = _mm512_fmadd_ps(diff, diff, acc);
            i += 16;
        }
        let dist = _mm512_reduce_add_ps(acc);
        if dist < best_dist {
            best_dist = dist;
            best_idx = c;
        }
    }
    (best_dist, best_idx)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn find_nearest_centroids_avx512(
    query: &[f32],
    centroids: &[f32],
    nlist: usize,
    dim: usize,
) -> Vec<(f32, usize)> {
    let mut dists = Vec::with_capacity(nlist);
    for c in 0..nlist {
        let centroid = centroids.get_unchecked(c * dim..(c + 1) * dim);
        let mut acc = _mm512_setzero_ps();
        let mut i = 0;
        while i + 16 <= dim {
            let va = _mm512_loadu_ps(query.as_ptr().add(i));
            let vb = _mm512_loadu_ps(centroid.as_ptr().add(i));
            let diff = _mm512_sub_ps(va, vb);
            acc = _mm512_fmadd_ps(diff, diff, acc);
            i += 16;
        }
        let dist = _mm512_reduce_add_ps(acc);
        dists.push((dist, c));
    }
    dists
}

// ---------------------------------------------------------------------------
// AVX-512BW uint8 scan
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn scan_u8_avx512(
    query_q: &[u8],
    data: &[u8],
    start: usize,
    end: usize,
    dim: usize,
    out: &mut Vec<(i32, usize)>,
) {
    let zero = _mm512_setzero_si512();
    let q = query_q.as_ptr();
    for i in start..end {
        let v = data.as_ptr().add(i * dim);
        let mut acc = _mm512_setzero_si512();
        let mut j = 0;
        while j + 64 <= dim {
            let va = _mm512_castps_si512(_mm512_loadu_ps(q.add(j) as *const f32));
            let vb = _mm512_castps_si512(_mm512_loadu_ps(v.add(j) as *const f32));
            let a_lo = _mm512_unpacklo_epi8(va, zero);
            let a_hi = _mm512_unpackhi_epi8(va, zero);
            let b_lo = _mm512_unpacklo_epi8(vb, zero);
            let b_hi = _mm512_unpackhi_epi8(vb, zero);
            let d_lo = _mm512_sub_epi16(a_lo, b_lo);
            let d_hi = _mm512_sub_epi16(a_hi, b_hi);
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(d_lo, d_lo));
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(d_hi, d_hi));
            j += 64;
        }
        let dist = _mm512_reduce_add_epi32(acc);
        out.push((dist, i));
    }
}

// ---------------------------------------------------------------------------
// Scalar / fallback implementations
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn l2_dist_sq_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        let diff = _mm256_sub_ps(va, vb);
        acc = _mm256_fmadd_ps(diff, diff, acc);
        i += 8;
    }
    let mut tmp = [0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut sum: f32 = tmp.iter().sum();
    while i < n {
        let d = *a.get_unchecked(i) - *b.get_unchecked(i);
        sum += d * d;
        i += 1;
    }
    sum
}

#[inline]
fn l2_dist_sq_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum
}

fn find_nearest_centroid_scalar(
    query: &[f32],
    centroids: &[f32],
    nlist: usize,
    dim: usize,
) -> (f32, usize) {
    let mut best_dist = f32::INFINITY;
    let mut best_idx = 0usize;
    for c in 0..nlist {
        let centroid = &centroids[c * dim..(c + 1) * dim];
        let d = l2_dist_sq_scalar(query, centroid);
        if d < best_dist {
            best_dist = d;
            best_idx = c;
        }
    }
    (best_dist, best_idx)
}
