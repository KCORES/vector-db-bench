#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const DIM: usize = 128;
pub const CODE_BYTES: usize = DIM / 2; // 4-bit codes: 64 bytes per vector

/// Public API: full L2 (Euclidean) distance as f64.
#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    (l2_sq(a, b) as f64).sqrt()
}

/// Squared L2 distance (f32) — used internally for comparisons.
#[inline]
pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return unsafe { l2_sq_avx512(a, b) };
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { l2_sq_avx2(a, b) };
        }
    }
    l2_sq_scalar(a, b)
}

#[inline]
pub fn l2_sq_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn l2_sq_avx512(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 64 <= n {
        let d0 = _mm512_sub_ps(_mm512_loadu_ps(pa.add(i)), _mm512_loadu_ps(pb.add(i)));
        let d1 = _mm512_sub_ps(_mm512_loadu_ps(pa.add(i + 16)), _mm512_loadu_ps(pb.add(i + 16)));
        let d2 = _mm512_sub_ps(_mm512_loadu_ps(pa.add(i + 32)), _mm512_loadu_ps(pb.add(i + 32)));
        let d3 = _mm512_sub_ps(_mm512_loadu_ps(pa.add(i + 48)), _mm512_loadu_ps(pb.add(i + 48)));
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);
        acc2 = _mm512_fmadd_ps(d2, d2, acc2);
        acc3 = _mm512_fmadd_ps(d3, d3, acc3);
        i += 64;
    }
    while i + 16 <= n {
        let d = _mm512_sub_ps(_mm512_loadu_ps(pa.add(i)), _mm512_loadu_ps(pb.add(i)));
        acc0 = _mm512_fmadd_ps(d, d, acc0);
        i += 16;
    }
    let mut s = _mm512_reduce_add_ps(_mm512_add_ps(
        _mm512_add_ps(acc0, acc1),
        _mm512_add_ps(acc2, acc3),
    ));
    while i < n {
        let d = *pa.add(i) - *pb.add(i);
        s += d * d;
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn l2_sq_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
        let d1 = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i + 8)), _mm256_loadu_ps(pb.add(i + 8)));
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
        i += 16;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    let mut s = _mm_cvtss_f32(s1);
    while i < n {
        let d = *pa.add(i) - *pb.add(i);
        s += d * d;
        i += 1;
    }
    s
}

/// Approximate squared L2 distances between a prepared query and `m`
/// 4-bit-quantized vectors. Layout per vector: 64 bytes; byte i holds
/// dim i in the low nibble and dim i+64 in the high nibble.
/// value = code * s[d] + min[d]; query side r[d] = q[d] - min[d].
/// dist^2 = sum((code*s[d] - r[d])^2). Writes results into `out[..m]`.
#[inline]
pub fn scan_u4(codes: &[u8], m: usize, s: &[f32], r: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            unsafe { scan_u4_avx512(codes, m, s, r, out) };
            return;
        }
    }
    scan_u4_scalar(codes, m, s, r, out);
}

pub fn scan_u4_scalar(codes: &[u8], m: usize, s: &[f32], r: &[f32], out: &mut [f32]) {
    for j in 0..m {
        let c = &codes[j * CODE_BYTES..(j + 1) * CODE_BYTES];
        let mut acc = 0f32;
        for i in 0..CODE_BYTES {
            let lo = (c[i] & 0x0F) as f32;
            let hi = (c[i] >> 4) as f32;
            let t0 = lo * s[i] - r[i];
            let t1 = hi * s[i + 64] - r[i + 64];
            acc += t0 * t0 + t1 * t1;
        }
        out[j] = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn scan_u4_avx512(codes: &[u8], m: usize, s: &[f32], r: &[f32], out: &mut [f32]) {
    let sp = s.as_ptr();
    let rp = r.as_ptr();
    // s/r for low-nibble dims (0..64) and high-nibble dims (64..128)
    let sl0 = _mm512_loadu_ps(sp);
    let sl1 = _mm512_loadu_ps(sp.add(16));
    let sl2 = _mm512_loadu_ps(sp.add(32));
    let sl3 = _mm512_loadu_ps(sp.add(48));
    let sh0 = _mm512_loadu_ps(sp.add(64));
    let sh1 = _mm512_loadu_ps(sp.add(80));
    let sh2 = _mm512_loadu_ps(sp.add(96));
    let sh3 = _mm512_loadu_ps(sp.add(112));
    let rl0 = _mm512_loadu_ps(rp);
    let rl1 = _mm512_loadu_ps(rp.add(16));
    let rl2 = _mm512_loadu_ps(rp.add(32));
    let rl3 = _mm512_loadu_ps(rp.add(48));
    let rh0 = _mm512_loadu_ps(rp.add(64));
    let rh1 = _mm512_loadu_ps(rp.add(80));
    let rh2 = _mm512_loadu_ps(rp.add(96));
    let rh3 = _mm512_loadu_ps(rp.add(112));

    let nib_mask = _mm512_set1_epi8(0x0F);
    let base = codes.as_ptr();

    for j in 0..m {
        let p = base.add(j * CODE_BYTES);
        _mm_prefetch(p.add(CODE_BYTES * 2) as *const i8, _MM_HINT_T0);
        // 64 bytes = whole vector in one 512-bit load.
        let bytes = _mm512_loadu_si512(p as *const __m512i);
        let lo = _mm512_and_si512(bytes, nib_mask);
        let hi = _mm512_and_si512(_mm512_srli_epi16(bytes, 4), nib_mask);

        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();

        macro_rules! quarter {
            ($src:expr, $q:expr, $s:expr, $r:expr, $acc:expr) => {{
                let x128 = _mm512_extracti32x4_epi32($src, $q);
                let xf = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(x128));
                let t = _mm512_fmsub_ps(xf, $s, $r);
                $acc = _mm512_fmadd_ps(t, t, $acc);
            }};
        }

        quarter!(lo, 0, sl0, rl0, a0);
        quarter!(lo, 1, sl1, rl1, a1);
        quarter!(lo, 2, sl2, rl2, a0);
        quarter!(lo, 3, sl3, rl3, a1);
        quarter!(hi, 0, sh0, rh0, a0);
        quarter!(hi, 1, sh1, rh1, a1);
        quarter!(hi, 2, sh2, rh2, a0);
        quarter!(hi, 3, sh3, rh3, a1);

        *out.get_unchecked_mut(j) = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    }
}
