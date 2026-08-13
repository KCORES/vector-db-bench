#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut s = 0.0f32;
    for i in 0..n {
        let d = a[i] - b[i];
        s += d * d;
    }
    (s as f64).sqrt()
}

#[inline(always)]
pub fn l2_squared_128_ptr(a: *const f32, b: *const f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        l2_squared_avx512_128(a, b)
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        let mut s = 0.0f32;
        for i in 0..128 {
            let d = *a.add(i) - *b.add(i);
            s += d * d;
        }
        s
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub unsafe fn l2_squared_avx512_128(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let d0 = _mm512_sub_ps(_mm512_loadu_ps(a), _mm512_loadu_ps(b));
    let d1 = _mm512_sub_ps(_mm512_loadu_ps(a.add(16)), _mm512_loadu_ps(b.add(16)));
    let d2 = _mm512_sub_ps(_mm512_loadu_ps(a.add(32)), _mm512_loadu_ps(b.add(32)));
    let d3 = _mm512_sub_ps(_mm512_loadu_ps(a.add(48)), _mm512_loadu_ps(b.add(48)));
    let d4 = _mm512_sub_ps(_mm512_loadu_ps(a.add(64)), _mm512_loadu_ps(b.add(64)));
    let d5 = _mm512_sub_ps(_mm512_loadu_ps(a.add(80)), _mm512_loadu_ps(b.add(80)));
    let d6 = _mm512_sub_ps(_mm512_loadu_ps(a.add(96)), _mm512_loadu_ps(b.add(96)));
    let d7 = _mm512_sub_ps(_mm512_loadu_ps(a.add(112)), _mm512_loadu_ps(b.add(112)));
    let mut acc0 = _mm512_mul_ps(d0, d0);
    let mut acc1 = _mm512_mul_ps(d1, d1);
    acc0 = _mm512_fmadd_ps(d2, d2, acc0);
    acc1 = _mm512_fmadd_ps(d3, d3, acc1);
    acc0 = _mm512_fmadd_ps(d4, d4, acc0);
    acc1 = _mm512_fmadd_ps(d5, d5, acc1);
    acc0 = _mm512_fmadd_ps(d6, d6, acc0);
    acc1 = _mm512_fmadd_ps(d7, d7, acc1);
    _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1))
}

/// Non-residual ADC: table[m*256 + k] = ||q_m - cb[m][k]||^2
#[inline(always)]
pub fn build_adc_table(q: &[f32; 128], codebooks: &[f32], table: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        build_adc_table_avx2(q.as_ptr(), codebooks.as_ptr(), table.as_mut_ptr());
        return;
    }
    #[allow(unreachable_code)]
    {
        for m in 0..16 {
            let qsub = &q[m * 8..m * 8 + 8];
            let base = m * 256 * 8;
            let tbase = m * 256;
            for k in 0..256 {
                let cb = &codebooks[base + k * 8..base + k * 8 + 8];
                let mut s = 0.0f32;
                for d in 0..8 {
                    let diff = qsub[d] - cb[d];
                    s += diff * diff;
                }
                table[tbase + k] = s;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn build_adc_table_avx2(q: *const f32, codebooks: *const f32, table: *mut f32) {
    use std::arch::x86_64::*;
    for m in 0..16 {
        let qv = _mm256_loadu_ps(q.add(m * 8));
        let cb_base = codebooks.add(m * 256 * 8);
        let t_base = table.add(m * 256);
        for k in 0..256 {
            let d = _mm256_sub_ps(qv, _mm256_loadu_ps(cb_base.add(k * 8)));
            let sq = _mm256_mul_ps(d, d);
            let hi = _mm256_extractf128_ps(sq, 1);
            let lo = _mm256_castps256_ps128(sq);
            let s = _mm_add_ps(lo, hi);
            let sh = _mm_movehdup_ps(s);
            let s2 = _mm_add_ps(s, sh);
            let sh2 = _mm_movehl_ps(s2, s2);
            *t_base.add(k) = _mm_cvtss_f32(_mm_add_ss(s2, sh2));
        }
    }
}

#[inline(always)]
pub fn adc_dist(table: &[f32], codes: *const u8) -> f32 {
    unsafe {
        table[0 * 256 + *codes.add(0) as usize]
            + table[1 * 256 + *codes.add(1) as usize]
            + table[2 * 256 + *codes.add(2) as usize]
            + table[3 * 256 + *codes.add(3) as usize]
            + table[4 * 256 + *codes.add(4) as usize]
            + table[5 * 256 + *codes.add(5) as usize]
            + table[6 * 256 + *codes.add(6) as usize]
            + table[7 * 256 + *codes.add(7) as usize]
            + table[8 * 256 + *codes.add(8) as usize]
            + table[9 * 256 + *codes.add(9) as usize]
            + table[10 * 256 + *codes.add(10) as usize]
            + table[11 * 256 + *codes.add(11) as usize]
            + table[12 * 256 + *codes.add(12) as usize]
            + table[13 * 256 + *codes.add(13) as usize]
            + table[14 * 256 + *codes.add(14) as usize]
            + table[15 * 256 + *codes.add(15) as usize]
    }
}

#[inline(always)]
pub fn prefetch_t0(p: *const u8) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(p as *const i8, std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = p;
    }
}
