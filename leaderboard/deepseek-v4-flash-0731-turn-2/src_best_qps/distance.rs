// Distance computation and top-k scan helpers.
//
// The hot path uses the identity:  ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a·b
// We precompute ||b||^2 for every stored vector. For a query a, ||a||^2 is
// constant across all candidates, so ranking by (||b||^2 - 2 a·b) is identical
// to ranking by true squared L2 distance. The scalar ranking key is stored and
// converted to a real distance at the end.

use std::arch::x86_64::*;

pub const DIM: usize = 128;

/// Reference scalar L2 distance (used by correctness tooling / fallback).
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x as f64 - y as f64;
        sum += d * d;
    }
    sum.sqrt()
}

/// Insert `(key, id)` into a sorted (by key ascending) top-k list, keeping at
/// most `k` entries. `top` must already be sorted ascending by key.
#[inline(always)]
fn update_top(top: &mut Vec<(f32, u64)>, key: f32, id: u64, k: usize) {
    if top.len() < k {
        let pos = top.partition_point(|&(d, _)| d < key);
        top.insert(pos, (key, id));
    } else {
        // Full: worst entry is the last one (largest key).
        if key < top[k - 1].0 {
            let pos = top.partition_point(|&(d, _)| d < key);
            top.insert(pos, (key, id));
            top.pop();
        }
    }
}

/// Scan `count` stored vectors (flat, DIM floats each) against `query`,
/// updating `top` (kept sorted ascending by key, at most `k` entries).
///
/// # Safety
/// `data` must point to at least `count*DIM` floats, `ids`/`norms` to at least
/// `count` elements, and `query` to at least `DIM` floats.
pub unsafe fn scan_into(
    data: *const f32,
    ids: *const u64,
    norms: *const f32,
    query: *const f32,
    count: usize,
    k: usize,
    top: &mut Vec<(f32, u64)>,
) {
    if is_x86_feature_detected!("avx512f") {
        return scan_avx512(data, ids, norms, query, count, k, top);
    }
    if is_x86_feature_detected!("avx2") {
        return scan_avx2(data, ids, norms, query, count, k, top);
    }
    scan_scalar(data, ids, norms, query, count, k, top);
}

/// Scan a set of vectors and return the top-k as (ranking_key, id).
///
/// # Safety
/// Same requirements as `scan_into`.
pub unsafe fn search_topk(
    data: *const f32,
    ids: *const u64,
    norms: *const f32,
    query: *const f32,
    count: usize,
    k: usize,
) -> Vec<(f32, u64)> {
    let mut top: Vec<(f32, u64)> = Vec::with_capacity(k);
    scan_into(data, ids, norms, query, count, k, &mut top);
    top
}

unsafe fn scan_scalar(
    data: *const f32,
    ids: *const u64,
    norms: *const f32,
    query: *const f32,
    count: usize,
    k: usize,
    top: &mut Vec<(f32, u64)>,
) {
    for i in 0..count {
        let base = data.add(i * DIM);
        let mut dot = 0.0f32;
        for g in 0..DIM {
            dot = f32::mul_add(*base.add(g), *query.add(g), dot);
        }
        update_top(top, *norms.add(i) - 2.0 * dot, *ids.add(i), k);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn scan_avx2(
    data: *const f32,
    ids: *const u64,
    norms: *const f32,
    query: *const f32,
    count: usize,
    k: usize,
    top: &mut Vec<(f32, u64)>,
) {
    let q = [
        _mm256_loadu_ps(query.add(0)),
        _mm256_loadu_ps(query.add(8)),
        _mm256_loadu_ps(query.add(16)),
        _mm256_loadu_ps(query.add(24)),
        _mm256_loadu_ps(query.add(32)),
        _mm256_loadu_ps(query.add(40)),
        _mm256_loadu_ps(query.add(48)),
        _mm256_loadu_ps(query.add(56)),
        _mm256_loadu_ps(query.add(64)),
        _mm256_loadu_ps(query.add(72)),
        _mm256_loadu_ps(query.add(80)),
        _mm256_loadu_ps(query.add(88)),
        _mm256_loadu_ps(query.add(96)),
        _mm256_loadu_ps(query.add(104)),
        _mm256_loadu_ps(query.add(112)),
        _mm256_loadu_ps(query.add(120)),
    ];
    let mut i = 0usize;
    while i + 4 <= count {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        for g in 0..16 {
            let b0 = _mm256_loadu_ps(data.add((i + 0) * DIM + g * 8));
            let b1 = _mm256_loadu_ps(data.add((i + 1) * DIM + g * 8));
            let b2 = _mm256_loadu_ps(data.add((i + 2) * DIM + g * 8));
            let b3 = _mm256_loadu_ps(data.add((i + 3) * DIM + g * 8));
            a0 = _mm256_fmadd_ps(b0, q[g], a0);
            a1 = _mm256_fmadd_ps(b1, q[g], a1);
            a2 = _mm256_fmadd_ps(b2, q[g], a2);
            a3 = _mm256_fmadd_ps(b3, q[g], a3);
        }
        let d0 = reduce_add_256(a0);
        let d1 = reduce_add_256(a1);
        let d2 = reduce_add_256(a2);
        let d3 = reduce_add_256(a3);
        update_top(top, *norms.add(i) - 2.0 * d0, *ids.add(i), k);
        update_top(top, *norms.add(i + 1) - 2.0 * d1, *ids.add(i + 1), k);
        update_top(top, *norms.add(i + 2) - 2.0 * d2, *ids.add(i + 2), k);
        update_top(top, *norms.add(i + 3) - 2.0 * d3, *ids.add(i + 3), k);
        i += 4;
    }
    while i < count {
        let base = data.add(i * DIM);
        let mut dot = 0.0f32;
        for g in 0..DIM {
            dot = f32::mul_add(*base.add(g), *query.add(g), dot);
        }
        update_top(top, *norms.add(i) - 2.0 * dot, *ids.add(i), k);
        i += 1;
    }
}

/// Load one vector at element offset `idx` (DIM floats), multiply by the
/// preloaded query lanes `q` and accumulate into `acc`. Reads the vector's
/// 512 bytes fully sequentially (prefetcher friendly).
#[target_feature(enable = "avx512f")]
unsafe fn load_acc(data: *const f32, idx: usize, q: &[__m512; 8], acc: __m512) -> __m512 {
    let base = data.add(idx * DIM);
    let b0 = _mm512_loadu_ps(base.add(0));
    let b1 = _mm512_loadu_ps(base.add(16));
    let b2 = _mm512_loadu_ps(base.add(32));
    let b3 = _mm512_loadu_ps(base.add(48));
    let b4 = _mm512_loadu_ps(base.add(64));
    let b5 = _mm512_loadu_ps(base.add(80));
    let b6 = _mm512_loadu_ps(base.add(96));
    let b7 = _mm512_loadu_ps(base.add(112));
    let mut a = acc;
    a = _mm512_fmadd_ps(b0, q[0], a);
    a = _mm512_fmadd_ps(b1, q[1], a);
    a = _mm512_fmadd_ps(b2, q[2], a);
    a = _mm512_fmadd_ps(b3, q[3], a);
    a = _mm512_fmadd_ps(b4, q[4], a);
    a = _mm512_fmadd_ps(b5, q[5], a);
    a = _mm512_fmadd_ps(b6, q[6], a);
    a = _mm512_fmadd_ps(b7, q[7], a);
    a
}

#[target_feature(enable = "avx512f")]
unsafe fn scan_avx512(
    data: *const f32,
    ids: *const u64,
    norms: *const f32,
    query: *const f32,
    count: usize,
    k: usize,
    top: &mut Vec<(f32, u64)>,
) {
    let q = [
        _mm512_loadu_ps(query.add(0)),
        _mm512_loadu_ps(query.add(16)),
        _mm512_loadu_ps(query.add(32)),
        _mm512_loadu_ps(query.add(48)),
        _mm512_loadu_ps(query.add(64)),
        _mm512_loadu_ps(query.add(80)),
        _mm512_loadu_ps(query.add(96)),
        _mm512_loadu_ps(query.add(112)),
    ];
    let mut i = 0usize;
    // Process 8 vectors per batch; each vector read sequentially.
    while i + 8 <= count {
        // Software prefetch 8 vectors ahead of the current batch.
        let pf = data.add((i + 8) * DIM);
        _mm_prefetch::<_MM_HINT_T0>(pf.add(0) as *const i8);
        _mm_prefetch::<_MM_HINT_T0>(pf.add(DIM) as *const i8);
        _mm_prefetch::<_MM_HINT_T0>(pf.add(2 * DIM) as *const i8);
        _mm_prefetch::<_MM_HINT_T0>(pf.add(3 * DIM) as *const i8);
        _mm_prefetch::<_MM_HINT_T0>(pf.add(4 * DIM) as *const i8);
        _mm_prefetch::<_MM_HINT_T0>(pf.add(5 * DIM) as *const i8);
        _mm_prefetch::<_MM_HINT_T0>(pf.add(6 * DIM) as *const i8);
        _mm_prefetch::<_MM_HINT_T0>(pf.add(7 * DIM) as *const i8);

        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut a4 = _mm512_setzero_ps();
        let mut a5 = _mm512_setzero_ps();
        let mut a6 = _mm512_setzero_ps();
        let mut a7 = _mm512_setzero_ps();
        a0 = load_acc(data, i + 0, &q, a0);
        a1 = load_acc(data, i + 1, &q, a1);
        a2 = load_acc(data, i + 2, &q, a2);
        a3 = load_acc(data, i + 3, &q, a3);
        a4 = load_acc(data, i + 4, &q, a4);
        a5 = load_acc(data, i + 5, &q, a5);
        a6 = load_acc(data, i + 6, &q, a6);
        a7 = load_acc(data, i + 7, &q, a7);

        let d0 = reduce_add_512(a0);
        let d1 = reduce_add_512(a1);
        let d2 = reduce_add_512(a2);
        let d3 = reduce_add_512(a3);
        let d4 = reduce_add_512(a4);
        let d5 = reduce_add_512(a5);
        let d6 = reduce_add_512(a6);
        let d7 = reduce_add_512(a7);
        update_top(top, *norms.add(i) - 2.0 * d0, *ids.add(i), k);
        update_top(top, *norms.add(i + 1) - 2.0 * d1, *ids.add(i + 1), k);
        update_top(top, *norms.add(i + 2) - 2.0 * d2, *ids.add(i + 2), k);
        update_top(top, *norms.add(i + 3) - 2.0 * d3, *ids.add(i + 3), k);
        update_top(top, *norms.add(i + 4) - 2.0 * d4, *ids.add(i + 4), k);
        update_top(top, *norms.add(i + 5) - 2.0 * d5, *ids.add(i + 5), k);
        update_top(top, *norms.add(i + 6) - 2.0 * d6, *ids.add(i + 6), k);
        update_top(top, *norms.add(i + 7) - 2.0 * d7, *ids.add(i + 7), k);
        i += 8;
    }
    while i < count {
        let base = data.add(i * DIM);
        let mut dot = 0.0f32;
        for g in 0..DIM {
            dot = f32::mul_add(*base.add(g), *query.add(g), dot);
        }
        update_top(top, *norms.add(i) - 2.0 * dot, *ids.add(i), k);
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn reduce_add_256(v: __m256) -> f32 {
    let v = _mm256_hadd_ps(v, v);
    let v = _mm256_hadd_ps(v, v);
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    _mm_cvtss_f32(s)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn reduce_add_512(v: __m512) -> f32 {
    _mm512_reduce_add_ps(v)
}
