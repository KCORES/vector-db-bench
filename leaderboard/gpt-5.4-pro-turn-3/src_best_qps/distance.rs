use std::sync::OnceLock;

#[derive(Clone, Copy, Debug)]
pub(crate) enum DistanceImpl {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

#[inline]
pub(crate) fn selected_distance_impl() -> DistanceImpl {
    static IMPL: OnceLock<DistanceImpl> = OnceLock::new();
    *IMPL.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return DistanceImpl::Avx512;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return DistanceImpl::Avx2;
            }
        }
        DistanceImpl::Scalar
    })
}

#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }

    let dist_sq = unsafe {
        if a.len() == 128 {
            l2_distance_squared_128_ptr(selected_distance_impl(), a.as_ptr(), b.as_ptr())
        } else {
            l2_distance_squared_scalar_ptr(a.as_ptr(), b.as_ptr(), a.len())
        }
    };

    dist_sq.max(0.0).sqrt() as f64
}

#[inline(always)]
pub(crate) unsafe fn l2_distance_squared_128_ptr(
    kind: DistanceImpl,
    a: *const f32,
    b: *const f32,
) -> f32 {
    match kind {
        #[cfg(target_arch = "x86_64")]
        DistanceImpl::Avx512 => l2_distance_squared_128_avx512(a, b),
        #[cfg(target_arch = "x86_64")]
        DistanceImpl::Avx2 => l2_distance_squared_128_avx2(a, b),
        DistanceImpl::Scalar => l2_distance_squared_scalar_ptr(a, b, 128),
    }
}

#[inline(always)]
pub(crate) unsafe fn l2_distance_squared_scalar_ptr(
    a: *const f32,
    b: *const f32,
    len: usize,
) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..len {
        let diff = *a.add(i) - *b.add(i);
        sum += diff * diff;
    }
    sum.max(0.0)
}

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum256(v: __m256) -> f32 {
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), v);
    tmp.iter().sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn hsum512(v: __m512) -> f32 {
    let mut tmp = [0.0f32; 16];
    _mm512_storeu_ps(tmp.as_mut_ptr(), v);
    tmp.iter().sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn l2_distance_squared_128_avx2(a: *const f32, b: *const f32) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    macro_rules! accum8 {
        ($offset:expr, $acc:ident) => {{
            let va = _mm256_loadu_ps(a.add($offset));
            let vb = _mm256_loadu_ps(b.add($offset));
            let diff = _mm256_sub_ps(va, vb);
            $acc = _mm256_add_ps($acc, _mm256_mul_ps(diff, diff));
        }};
    }

    accum8!(0, acc0);
    accum8!(8, acc1);
    accum8!(16, acc2);
    accum8!(24, acc3);
    accum8!(32, acc0);
    accum8!(40, acc1);
    accum8!(48, acc2);
    accum8!(56, acc3);
    accum8!(64, acc0);
    accum8!(72, acc1);
    accum8!(80, acc2);
    accum8!(88, acc3);
    accum8!(96, acc0);
    accum8!(104, acc1);
    accum8!(112, acc2);
    accum8!(120, acc3);

    let acc01 = _mm256_add_ps(acc0, acc1);
    let acc23 = _mm256_add_ps(acc2, acc3);
    let acc = _mm256_add_ps(acc01, acc23);
    hsum256(acc).max(0.0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_squared_128_avx512(a: *const f32, b: *const f32) -> f32 {
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();

    macro_rules! accum16 {
        ($offset:expr, $acc:ident) => {{
            let va = _mm512_loadu_ps(a.add($offset));
            let vb = _mm512_loadu_ps(b.add($offset));
            let diff = _mm512_sub_ps(va, vb);
            $acc = _mm512_add_ps($acc, _mm512_mul_ps(diff, diff));
        }};
    }

    accum16!(0, acc0);
    accum16!(16, acc1);
    accum16!(32, acc0);
    accum16!(48, acc1);
    accum16!(64, acc0);
    accum16!(80, acc1);
    accum16!(96, acc0);
    accum16!(112, acc1);

    let acc = _mm512_add_ps(acc0, acc1);
    hsum512(acc).max(0.0)
}
