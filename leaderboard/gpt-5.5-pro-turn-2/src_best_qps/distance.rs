const DIM: usize = 128;

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    let mut sum = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y) as f64;
        sum += d * d;
    }
    sum.sqrt()
}

/// Squared L2 distance for exactly 128 f32 values. The caller must pass valid
/// pointers to at least 128 contiguous floats. Returning the squared value keeps
/// the hot search path free of square roots; sqrt is applied only to winners.
#[inline(always)]
pub unsafe fn l2_squared_128(a: *const f32, b: *const f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
        {
            return l2_squared_128_avx512(a, b);
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return l2_squared_128_avx2(a, b);
        }
    }
    l2_squared_128_scalar(a, b)
}

#[inline(always)]
pub unsafe fn l2_squared_u8_128(a: *const u8, b: *const u8) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512dq")
        {
            return l2_squared_u8_128_avx512(a, b);
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return l2_squared_u8_128_avx2(a, b);
        }
    }
    l2_squared_u8_128_scalar(a, b)
}

#[inline(always)]
unsafe fn l2_squared_128_scalar(a: *const f32, b: *const f32) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..DIM {
        let d = *a.add(i) - *b.add(i);
        sum += d * d;
    }
    sum
}

#[inline(always)]
unsafe fn l2_squared_u8_128_scalar(a: *const u8, b: *const u8) -> u32 {
    let mut sum = 0u32;
    for i in 0..DIM {
        let d = (*a.add(i) as i32) - (*b.add(i) as i32);
        sum += (d * d) as u32;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn l2_squared_128_avx2(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i < DIM {
        let va = _mm256_loadu_ps(a.add(i));
        let vb = _mm256_loadu_ps(b.add(i));
        let diff = _mm256_sub_ps(va, vb);
        acc = _mm256_fmadd_ps(diff, diff, acc);
        i += 8;
    }
    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,fma")]
pub unsafe fn l2_squared_128_avx512(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm512_setzero_ps();
    let mut i = 0;
    while i < DIM {
        let va = _mm512_loadu_ps(a.add(i));
        let vb = _mm512_loadu_ps(b.add(i));
        let diff = _mm512_sub_ps(va, vb);
        acc = _mm512_fmadd_ps(diff, diff, acc);
        i += 16;
    }
    let lo = _mm512_castps512_ps256(acc);
    let hi = _mm512_extractf32x8_ps(acc, 1);
    hsum256_ps(_mm256_add_ps(lo, hi))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512dq")]
pub unsafe fn l2_squared_u8_128_avx512(a: *const u8, b: *const u8) -> u32 {
    use std::arch::x86_64::*;
    let mut acc = _mm512_setzero_si512();
    let mut i = 0;
    while i < DIM {
        let va8 = _mm256_loadu_si256(a.add(i) as *const __m256i);
        let vb8 = _mm256_loadu_si256(b.add(i) as *const __m256i);
        let va16 = _mm512_cvtepu8_epi16(va8);
        let vb16 = _mm512_cvtepu8_epi16(vb8);
        let diff = _mm512_sub_epi16(va16, vb16);
        let prod = _mm512_madd_epi16(diff, diff);
        acc = _mm512_add_epi32(acc, prod);
        i += 32;
    }
    let lo = _mm512_castsi512_si256(acc);
    let hi = _mm512_extracti32x8_epi32(acc, 1);
    hsum256_epi32(_mm256_add_epi32(lo, hi)) as u32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn l2_squared_u8_128_avx2(a: *const u8, b: *const u8) -> u32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_si256();
    let mut i = 0;
    while i < DIM {
        let va8 = _mm_loadu_si128(a.add(i) as *const __m128i);
        let vb8 = _mm_loadu_si128(b.add(i) as *const __m128i);
        let va16 = _mm256_cvtepu8_epi16(va8);
        let vb16 = _mm256_cvtepu8_epi16(vb8);
        let diff = _mm256_sub_epi16(va16, vb16);
        let prod = _mm256_madd_epi16(diff, diff);
        acc = _mm256_add_epi32(acc, prod);
        i += 16;
    }
    hsum256_epi32(acc) as u32
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum = _mm_add_ps(lo, hi);
    let sum = _mm_hadd_ps(sum, sum);
    let sum = _mm_hadd_ps(sum, sum);
    _mm_cvtss_f32(sum)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum256_epi32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let sum = _mm_add_epi32(lo, hi);
    let shuf = _mm_shuffle_epi32(sum, 0b1110_1110);
    let sum = _mm_add_epi32(sum, shuf);
    let shuf = _mm_shuffle_epi32(sum, 0b0101_0101);
    let sum = _mm_add_epi32(sum, shuf);
    _mm_cvtsi128_si32(sum)
}
