#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const DIM: usize = 128;

#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    l2_squared_ptrs(a.as_ptr(), b.as_ptr()).sqrt() as f64
}

#[inline]
pub fn l2_squared_ptrs(a: *const f32, b: *const f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        l2_squared_avx512(a, b)
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        let mut acc = 0.0f32;
        for i in 0..DIM {
            let d = *a.add(i) - *b.add(i);
            acc += d * d;
        }
        acc
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub unsafe fn l2_squared_avx512(a: *const f32, b: *const f32) -> f32 {
    let d0 = _mm512_sub_ps(_mm512_loadu_ps(a), _mm512_loadu_ps(b));
    let mut acc = _mm512_mul_ps(d0, d0);
    let d1 = _mm512_sub_ps(_mm512_loadu_ps(a.add(16)), _mm512_loadu_ps(b.add(16)));
    acc = _mm512_fmadd_ps(d1, d1, acc);
    let d2 = _mm512_sub_ps(_mm512_loadu_ps(a.add(32)), _mm512_loadu_ps(b.add(32)));
    acc = _mm512_fmadd_ps(d2, d2, acc);
    let d3 = _mm512_sub_ps(_mm512_loadu_ps(a.add(48)), _mm512_loadu_ps(b.add(48)));
    acc = _mm512_fmadd_ps(d3, d3, acc);
    let d4 = _mm512_sub_ps(_mm512_loadu_ps(a.add(64)), _mm512_loadu_ps(b.add(64)));
    acc = _mm512_fmadd_ps(d4, d4, acc);
    let d5 = _mm512_sub_ps(_mm512_loadu_ps(a.add(80)), _mm512_loadu_ps(b.add(80)));
    acc = _mm512_fmadd_ps(d5, d5, acc);
    let d6 = _mm512_sub_ps(_mm512_loadu_ps(a.add(96)), _mm512_loadu_ps(b.add(96)));
    acc = _mm512_fmadd_ps(d6, d6, acc);
    let d7 = _mm512_sub_ps(_mm512_loadu_ps(a.add(112)), _mm512_loadu_ps(b.add(112)));
    acc = _mm512_fmadd_ps(d7, d7, acc);
    _mm512_reduce_add_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn scan_list_avx512(
    query: *const f32,
    data: *const f32,
    count: usize,
    ids: *const u64,
    best_d: *mut f32,
    best_id: *mut u64,
    k: usize,
) {
    let q0 = _mm512_loadu_ps(query);
    let q1 = _mm512_loadu_ps(query.add(16));
    let q2 = _mm512_loadu_ps(query.add(32));
    let q3 = _mm512_loadu_ps(query.add(48));
    let q4 = _mm512_loadu_ps(query.add(64));
    let q5 = _mm512_loadu_ps(query.add(80));
    let q6 = _mm512_loadu_ps(query.add(96));
    let q7 = _mm512_loadu_ps(query.add(112));

    let mut thresh = *best_d;
    let mut i = 0;
    while i + 1 < count {
        let base0 = data.add(i * DIM);
        let base1 = data.add((i + 1) * DIM);
        if i + 4 < count {
            _mm_prefetch(data.add((i + 4) * DIM) as *const i8, _MM_HINT_T0);
        }
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        macro_rules! body {
            ($off:expr, $q:ident) => {{
                let e = _mm512_sub_ps($q, _mm512_loadu_ps(base0.add($off)));
                acc0 = _mm512_fmadd_ps(e, e, acc0);
                let f = _mm512_sub_ps($q, _mm512_loadu_ps(base1.add($off)));
                acc1 = _mm512_fmadd_ps(f, f, acc1);
            }};
        }
        body!(0, q0);
        body!(16, q1);
        body!(32, q2);
        body!(48, q3);
        body!(64, q4);
        body!(80, q5);
        body!(96, q6);
        body!(112, q7);
        let dist0 = _mm512_reduce_add_ps(acc0);
        if dist0 < thresh {
            insert_topk_raw(best_d, best_id, dist0, *ids.add(i), k);
            thresh = *best_d;
        }
        let dist1 = _mm512_reduce_add_ps(acc1);
        if dist1 < thresh {
            insert_topk_raw(best_d, best_id, dist1, *ids.add(i + 1), k);
            thresh = *best_d;
        }
        i += 2;
    }
    if i < count {
        let d = l2_squared_avx512(query, data.add(i * DIM));
        if d < thresh {
            insert_topk_raw(best_d, best_id, d, *ids.add(i), k);
        }
    }
}

#[inline]
unsafe fn insert_topk_raw(best_d: *mut f32, best_id: *mut u64, d: f32, id: u64, k: usize) {
    let mut pos = 0;
    while pos < k && d < *best_d.add(pos) {
        pos += 1;
    }
    if pos == 0 {
        return;
    }
    std::ptr::copy(best_d.add(1), best_d, pos - 1);
    std::ptr::copy(best_id.add(1), best_id, pos - 1);
    *best_d.add(pos - 1) = d;
    *best_id.add(pos - 1) = id;
}

/// Asymmetric SQ8 L2. x = scale * code + zp.
/// We rewrite ||q - (s*c + z)||^2 = ||(q-z) - s*c||^2
/// and hoist (q-z) and s into registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn scan_sq8_into_heap(
    query: *const f32,
    codes: *const i8,
    count: usize,
    base_idx: u32,
    scale: *const f32,
    zp: *const f32,
    heap_d: *mut f32,
    heap_id: *mut u32,
    heap_len: *mut usize,
    heap_cap: usize,
) {
    let s0 = _mm512_loadu_ps(scale);
    let s1 = _mm512_loadu_ps(scale.add(16));
    let s2 = _mm512_loadu_ps(scale.add(32));
    let s3 = _mm512_loadu_ps(scale.add(48));
    let s4 = _mm512_loadu_ps(scale.add(64));
    let s5 = _mm512_loadu_ps(scale.add(80));
    let s6 = _mm512_loadu_ps(scale.add(96));
    let s7 = _mm512_loadu_ps(scale.add(112));

    // qz = q - zp
    let qz0 = _mm512_sub_ps(_mm512_loadu_ps(query), _mm512_loadu_ps(zp));
    let qz1 = _mm512_sub_ps(_mm512_loadu_ps(query.add(16)), _mm512_loadu_ps(zp.add(16)));
    let qz2 = _mm512_sub_ps(_mm512_loadu_ps(query.add(32)), _mm512_loadu_ps(zp.add(32)));
    let qz3 = _mm512_sub_ps(_mm512_loadu_ps(query.add(48)), _mm512_loadu_ps(zp.add(48)));
    let qz4 = _mm512_sub_ps(_mm512_loadu_ps(query.add(64)), _mm512_loadu_ps(zp.add(64)));
    let qz5 = _mm512_sub_ps(_mm512_loadu_ps(query.add(80)), _mm512_loadu_ps(zp.add(80)));
    let qz6 = _mm512_sub_ps(_mm512_loadu_ps(query.add(96)), _mm512_loadu_ps(zp.add(96)));
    let qz7 = _mm512_sub_ps(_mm512_loadu_ps(query.add(112)), _mm512_loadu_ps(zp.add(112)));

    let mut thresh = if *heap_len < heap_cap {
        f32::MAX
    } else {
        *heap_d
    };

    let mut i = 0;
    while i + 1 < count {
        let cp0 = codes.add(i * DIM);
        let cp1 = codes.add((i + 1) * DIM);
        if i + 4 < count {
            _mm_prefetch(codes.add((i + 4) * DIM) as *const i8, _MM_HINT_T0);
        }

        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        macro_rules! blk {
            ($off:expr, $qz:ident, $s:ident) => {{
                let v8a = _mm_loadu_si128(cp0.add($off) as *const __m128i);
                let vfa = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v8a));
                let ea = _mm512_fnmadd_ps($s, vfa, $qz); // qz - s*c
                acc0 = _mm512_fmadd_ps(ea, ea, acc0);

                let v8b = _mm_loadu_si128(cp1.add($off) as *const __m128i);
                let vfb = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v8b));
                let eb = _mm512_fnmadd_ps($s, vfb, $qz);
                acc1 = _mm512_fmadd_ps(eb, eb, acc1);
            }};
        }
        blk!(0, qz0, s0);
        blk!(16, qz1, s1);
        blk!(32, qz2, s2);
        blk!(48, qz3, s3);
        blk!(64, qz4, s4);
        blk!(80, qz5, s5);
        blk!(96, qz6, s6);
        blk!(112, qz7, s7);

        let dist0 = _mm512_reduce_add_ps(acc0);
        if dist0 < thresh {
            heap_push(heap_d, heap_id, heap_len, heap_cap, dist0, base_idx + i as u32);
            thresh = if *heap_len < heap_cap {
                f32::MAX
            } else {
                *heap_d
            };
        }
        let dist1 = _mm512_reduce_add_ps(acc1);
        if dist1 < thresh {
            heap_push(
                heap_d,
                heap_id,
                heap_len,
                heap_cap,
                dist1,
                base_idx + i as u32 + 1,
            );
            thresh = if *heap_len < heap_cap {
                f32::MAX
            } else {
                *heap_d
            };
        }
        i += 2;
    }
    if i < count {
        let cp = codes.add(i * DIM);
        let mut acc = _mm512_setzero_ps();
        macro_rules! blk1 {
            ($off:expr, $qz:ident, $s:ident) => {{
                let v8 = _mm_loadu_si128(cp.add($off) as *const __m128i);
                let vf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v8));
                let e = _mm512_fnmadd_ps($s, vf, $qz);
                acc = _mm512_fmadd_ps(e, e, acc);
            }};
        }
        blk1!(0, qz0, s0);
        blk1!(16, qz1, s1);
        blk1!(32, qz2, s2);
        blk1!(48, qz3, s3);
        blk1!(64, qz4, s4);
        blk1!(80, qz5, s5);
        blk1!(96, qz6, s6);
        blk1!(112, qz7, s7);
        let dist = _mm512_reduce_add_ps(acc);
        if dist < thresh {
            heap_push(heap_d, heap_id, heap_len, heap_cap, dist, base_idx + i as u32);
        }
    }
}

#[inline]
unsafe fn heap_push(
    heap_d: *mut f32,
    heap_id: *mut u32,
    heap_len: *mut usize,
    cap: usize,
    dist: f32,
    idx: u32,
) {
    let len = *heap_len;
    if len < cap {
        *heap_d.add(len) = dist;
        *heap_id.add(len) = idx;
        *heap_len = len + 1;
        if *heap_len == cap {
            for i in (0..cap / 2).rev() {
                sift_down(heap_d, heap_id, cap, i);
            }
        }
        return;
    }
    if dist >= *heap_d {
        return;
    }
    *heap_d = dist;
    *heap_id = idx;
    sift_down(heap_d, heap_id, cap, 0);
}

#[inline]
unsafe fn sift_down(heap_d: *mut f32, heap_id: *mut u32, n: usize, mut i: usize) {
    loop {
        let l = 2 * i + 1;
        let r = l + 1;
        let mut largest = i;
        if l < n && *heap_d.add(l) > *heap_d.add(largest) {
            largest = l;
        }
        if r < n && *heap_d.add(r) > *heap_d.add(largest) {
            largest = r;
        }
        if largest == i {
            break;
        }
        let td = *heap_d.add(i);
        *heap_d.add(i) = *heap_d.add(largest);
        *heap_d.add(largest) = td;
        let ti = *heap_id.add(i);
        *heap_id.add(i) = *heap_id.add(largest);
        *heap_id.add(largest) = ti;
        i = largest;
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn scan_sq8_into_heap(
    query: *const f32,
    codes: *const i8,
    count: usize,
    base_idx: u32,
    scale: *const f32,
    zp: *const f32,
    heap_d: *mut f32,
    heap_id: *mut u32,
    heap_len: *mut usize,
    heap_cap: usize,
) {
    for i in 0..count {
        let mut acc = 0.0f32;
        let cp = codes.add(i * DIM);
        for j in 0..DIM {
            let x = *scale.add(j) * (*cp.add(j) as f32) + *zp.add(j);
            let e = *query.add(j) - x;
            acc += e * e;
        }
        let len = *heap_len;
        if len < heap_cap {
            *heap_d.add(len) = acc;
            *heap_id.add(len) = base_idx + i as u32;
            *heap_len = len + 1;
        } else if acc < *heap_d {
            let mut max_i = 0;
            let mut max_d = *heap_d;
            for t in 1..heap_cap {
                if *heap_d.add(t) > max_d {
                    max_d = *heap_d.add(t);
                    max_i = t;
                }
            }
            *heap_d.add(max_i) = acc;
            *heap_id.add(max_i) = base_idx + i as u32;
        }
    }
}
