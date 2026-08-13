#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::collections::BinaryHeap;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_avx512(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len();
    let mut sum = _mm512_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let va = _mm512_loadu_ps(a.as_ptr().add(i) as *const f32);
        let vb = _mm512_loadu_ps(b.as_ptr().add(i) as *const f32);
        let diff = _mm512_sub_ps(va, vb);
        sum = _mm512_fmadd_ps(diff, diff, sum);
        i += 16;
    }
    let mut total = _mm512_reduce_add_ps(sum);
    while i < n {
        let d = *a.get_unchecked(i) - *b.get_unchecked(i);
        total += d * d;
        i += 1;
    }
    total as f64
}

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return unsafe { l2_avx512(a, b) };
        }
    }
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum as f64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn nearest_centroid_avx512(vec: &[f32], centroids: &[f32]) -> u32 {
    let vp = vec.as_ptr();
    let v0 = _mm512_loadu_ps(vp.add(0));
    let v1 = _mm512_loadu_ps(vp.add(16));
    let v2 = _mm512_loadu_ps(vp.add(32));
    let v3 = _mm512_loadu_ps(vp.add(48));
    let v4 = _mm512_loadu_ps(vp.add(64));
    let v5 = _mm512_loadu_ps(vp.add(80));
    let v6 = _mm512_loadu_ps(vp.add(96));
    let v7 = _mm512_loadu_ps(vp.add(112));

    let nc = centroids.len() / 128;
    let cp = centroids.as_ptr();
    let mut best = 0usize;
    let mut best_d = f32::MAX;

    for ci in 0..nc {
        let base = cp.add(ci * 128);
        let mut sa = _mm512_setzero_ps();
        let mut sb = _mm512_setzero_ps();
        let a0 = _mm512_sub_ps(_mm512_loadu_ps(base.add(0)), v0);
        sa = _mm512_fmadd_ps(a0, a0, sa);
        let a1 = _mm512_sub_ps(_mm512_loadu_ps(base.add(16)), v1);
        sb = _mm512_fmadd_ps(a1, a1, sb);
        let a2 = _mm512_sub_ps(_mm512_loadu_ps(base.add(32)), v2);
        sa = _mm512_fmadd_ps(a2, a2, sa);
        let a3 = _mm512_sub_ps(_mm512_loadu_ps(base.add(48)), v3);
        sb = _mm512_fmadd_ps(a3, a3, sb);
        let a4 = _mm512_sub_ps(_mm512_loadu_ps(base.add(64)), v4);
        sa = _mm512_fmadd_ps(a4, a4, sa);
        let a5 = _mm512_sub_ps(_mm512_loadu_ps(base.add(80)), v5);
        sb = _mm512_fmadd_ps(a5, a5, sb);
        let a6 = _mm512_sub_ps(_mm512_loadu_ps(base.add(96)), v6);
        sa = _mm512_fmadd_ps(a6, a6, sa);
        let a7 = _mm512_sub_ps(_mm512_loadu_ps(base.add(112)), v7);
        sb = _mm512_fmadd_ps(a7, a7, sb);
        let total = _mm512_reduce_add_ps(_mm512_add_ps(sa, sb));
        if total < best_d {
            best_d = total;
            best = ci;
        }
    }
    best as u32
}

pub fn nearest_centroid(vec: &[f32], centroids: &[f32]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return unsafe { nearest_centroid_avx512(vec, centroids) };
        }
    }
    let nc = centroids.len() / 128;
    let mut best = 0u32;
    let mut best_d = f32::MAX;
    for ci in 0..nc {
        let off = ci * 128;
        let d = l2_distance(vec, &centroids[off..off + 128]) as f32;
        if d < best_d {
            best_d = d;
            best = ci as u32;
        }
    }
    best
}

/// FP32 exact scan of a contiguous block, maintaining top-k heap (key bits, pos).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn scan_block_avx512(
    query: &[f32],
    data: &[f32],
    base_pos: u32,
    k: usize,
    heap: &mut BinaryHeap<(u64, u32)>,
) {
    let qp = query.as_ptr();
    let q0 = _mm512_loadu_ps(qp.add(0));
    let q1 = _mm512_loadu_ps(qp.add(16));
    let q2 = _mm512_loadu_ps(qp.add(32));
    let q3 = _mm512_loadu_ps(qp.add(48));
    let q4 = _mm512_loadu_ps(qp.add(64));
    let q5 = _mm512_loadu_ps(qp.add(80));
    let q6 = _mm512_loadu_ps(qp.add(96));
    let q7 = _mm512_loadu_ps(qp.add(112));

    let nvec = data.len() / 128;
    let dp = data.as_ptr();

    for vi in 0..nvec {
        let base = dp.add(vi * 128);
        let mut sa = _mm512_setzero_ps();
        let mut sb = _mm512_setzero_ps();
        let a0 = _mm512_sub_ps(_mm512_loadu_ps(base.add(0)), q0);
        sa = _mm512_fmadd_ps(a0, a0, sa);
        let a1 = _mm512_sub_ps(_mm512_loadu_ps(base.add(16)), q1);
        sb = _mm512_fmadd_ps(a1, a1, sb);
        let a2 = _mm512_sub_ps(_mm512_loadu_ps(base.add(32)), q2);
        sa = _mm512_fmadd_ps(a2, a2, sa);
        let a3 = _mm512_sub_ps(_mm512_loadu_ps(base.add(48)), q3);
        sb = _mm512_fmadd_ps(a3, a3, sb);
        let a4 = _mm512_sub_ps(_mm512_loadu_ps(base.add(64)), q4);
        sa = _mm512_fmadd_ps(a4, a4, sa);
        let a5 = _mm512_sub_ps(_mm512_loadu_ps(base.add(80)), q5);
        sb = _mm512_fmadd_ps(a5, a5, sb);
        let a6 = _mm512_sub_ps(_mm512_loadu_ps(base.add(96)), q6);
        sa = _mm512_fmadd_ps(a6, a6, sa);
        let a7 = _mm512_sub_ps(_mm512_loadu_ps(base.add(112)), q7);
        sb = _mm512_fmadd_ps(a7, a7, sb);

        let total = _mm512_reduce_add_ps(_mm512_add_ps(sa, sb));
        let key = (total as f64).to_bits();
        let pos = base_pos + vi as u32;

        if heap.len() < k {
            heap.push((key, pos));
        } else if heap.peek().unwrap_unchecked().0 > key {
            heap.pop();
            heap.push((key, pos));
        }
    }
}

pub fn scan_block(
    query: &[f32],
    data: &[f32],
    base_pos: u32,
    k: usize,
    heap: &mut BinaryHeap<(u64, u32)>,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            unsafe {
                scan_block_avx512(query, data, base_pos, k, heap);
            }
            return;
        }
    }
    let nvec = data.len() / 128;
    for vi in 0..nvec {
        let off = vi * 128;
        let d = l2_distance(query, &data[off..off + 128]);
        let key = d.to_bits();
        let pos = base_pos + vi as u32;
        if heap.len() < k {
            heap.push((key, pos));
        } else if heap.peek().unwrap().0 > key {
            heap.pop();
            heap.push((key, pos));
        }
    }
}

/// SQ8 approximate scan. qdata: 128 bytes per vector. scale/min: per-dim (128).
/// Collects top-m by approximate distance into heap (approx_key bits, pos).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn scan_sq8_avx512(
    query: &[f32],
    qdata: &[u8],
    scale: &[f32],
    min: &[f32],
    base_pos: u32,
    m: usize,
    heap: &mut BinaryHeap<(u64, u32)>,
) {
    let qp = query.as_ptr();
    let q0 = _mm512_loadu_ps(qp.add(0));
    let q1 = _mm512_loadu_ps(qp.add(16));
    let q2 = _mm512_loadu_ps(qp.add(32));
    let q3 = _mm512_loadu_ps(qp.add(48));
    let q4 = _mm512_loadu_ps(qp.add(64));
    let q5 = _mm512_loadu_ps(qp.add(80));
    let q6 = _mm512_loadu_ps(qp.add(96));
    let q7 = _mm512_loadu_ps(qp.add(112));

    let sp = scale.as_ptr();
    let mp = min.as_ptr();
    let s0 = _mm512_loadu_ps(sp.add(0));
    let s1 = _mm512_loadu_ps(sp.add(16));
    let s2 = _mm512_loadu_ps(sp.add(32));
    let s3 = _mm512_loadu_ps(sp.add(48));
    let s4 = _mm512_loadu_ps(sp.add(64));
    let s5 = _mm512_loadu_ps(sp.add(80));
    let s6 = _mm512_loadu_ps(sp.add(96));
    let s7 = _mm512_loadu_ps(sp.add(112));
    let m0 = _mm512_loadu_ps(mp.add(0));
    let m1 = _mm512_loadu_ps(mp.add(16));
    let m2 = _mm512_loadu_ps(mp.add(32));
    let m3 = _mm512_loadu_ps(mp.add(48));
    let m4 = _mm512_loadu_ps(mp.add(64));
    let m5 = _mm512_loadu_ps(mp.add(80));
    let m6 = _mm512_loadu_ps(mp.add(96));
    let m7 = _mm512_loadu_ps(mp.add(112));

    let nvec = qdata.len() / 128;
    let dp = qdata.as_ptr();

    macro_rules! chunk {
        ($base:expr, $q:expr, $s:expr, $mn:expr, $sum:expr) => {{
            let bytes = _mm_loadu_si128($base as *const __m128i);
            let epi = _mm512_cvtepu8_epi32(bytes);
            let qf = _mm512_cvtepi32_ps(epi);
            let x = _mm512_fmadd_ps(qf, $s, $mn);
            let diff = _mm512_sub_ps($q, x);
            $sum = _mm512_fmadd_ps(diff, diff, $sum);
        }};
    }

    for vi in 0..nvec {
        let base = dp.add(vi * 128);
        let mut sa = _mm512_setzero_ps();
        let mut sb = _mm512_setzero_ps();
        chunk!(base.add(0), q0, s0, m0, sa);
        chunk!(base.add(16), q1, s1, m1, sb);
        chunk!(base.add(32), q2, s2, m2, sa);
        chunk!(base.add(48), q3, s3, m3, sb);
        chunk!(base.add(64), q4, s4, m4, sa);
        chunk!(base.add(80), q5, s5, m5, sb);
        chunk!(base.add(96), q6, s6, m6, sa);
        chunk!(base.add(112), q7, s7, m7, sb);

        let total = _mm512_reduce_add_ps(_mm512_add_ps(sa, sb));
        let key = (total as f64).to_bits();
        let pos = base_pos + vi as u32;

        if heap.len() < m {
            heap.push((key, pos));
        } else if heap.peek().unwrap_unchecked().0 > key {
            heap.pop();
            heap.push((key, pos));
        }
    }
}

pub fn scan_sq8(
    query: &[f32],
    qdata: &[u8],
    scale: &[f32],
    min: &[f32],
    base_pos: u32,
    m: usize,
    heap: &mut BinaryHeap<(u64, u32)>,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            unsafe {
                scan_sq8_avx512(query, qdata, scale, min, base_pos, m, heap);
            }
            return;
        }
    }
    // fallback: dequantize scalar
    let nvec = qdata.len() / 128;
    for vi in 0..nvec {
        let off = vi * 128;
        let mut sum = 0.0f32;
        for d in 0..128 {
            let x = min[d] + qdata[off + d] as f32 * scale[d];
            let diff = query[d] - x;
            sum += diff * diff;
        }
        let key = (sum as f64).to_bits();
        let pos = base_pos + vi as u32;
        if heap.len() < m {
            heap.push((key, pos));
        } else if heap.peek().unwrap().0 > key {
            heap.pop();
            heap.push((key, pos));
        }
    }
}
