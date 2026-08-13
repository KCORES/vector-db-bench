use std::sync::OnceLock;

type DistFn = unsafe fn(*const f32, *const f32) -> f32;
type DistCutoffFn = unsafe fn(*const f32, *const f32, f32) -> f32;

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }

    let squared = if a.len() == 128 {
        l2_distance_squared_128(a.as_ptr(), b.as_ptr()) as f64
    } else {
        scalar_l2_distance_squared(a, b)
    };

    squared.max(0.0).sqrt()
}

#[inline(always)]
pub(crate) fn l2_distance_squared_128(a: *const f32, b: *const f32) -> f32 {
    static IMPL: OnceLock<DistFn> = OnceLock::new();
    let implementation = *IMPL.get_or_init(resolve_full_impl);
    unsafe { implementation(a, b) }
}

#[inline(always)]
pub(crate) fn l2_distance_squared_128_cutoff(a: *const f32, b: *const f32, cutoff: f32) -> f32 {
    if !cutoff.is_finite() {
        return l2_distance_squared_128(a, b);
    }

    static IMPL: OnceLock<DistCutoffFn> = OnceLock::new();
    let implementation = *IMPL.get_or_init(resolve_cutoff_impl);
    unsafe { implementation(a, b, cutoff) }
}

fn resolve_full_impl() -> DistFn {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return avx512_l2_distance_squared_128;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return avx2_l2_distance_squared_128;
        }
    }

    scalar_l2_distance_squared_128_ptr
}

fn resolve_cutoff_impl() -> DistCutoffFn {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return avx512_l2_distance_squared_128_cutoff;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return avx2_l2_distance_squared_128_cutoff;
        }
    }

    scalar_l2_distance_squared_128_cutoff_ptr
}

#[inline(always)]
fn scalar_l2_distance_squared(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for (&lhs, &rhs) in a.iter().zip(b.iter()) {
        let diff = lhs as f64 - rhs as f64;
        sum += diff * diff;
    }
    sum
}

#[inline(always)]
unsafe fn scalar_l2_distance_squared_128_ptr(a: *const f32, b: *const f32) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..128 {
        let diff = *a.add(i) - *b.add(i);
        sum += diff * diff;
    }
    sum
}

#[inline(always)]
unsafe fn scalar_l2_distance_squared_128_cutoff_ptr(
    a: *const f32,
    b: *const f32,
    cutoff: f32,
) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..128 {
        let diff = *a.add(i) - *b.add(i);
        sum += diff * diff;
        if (i & 31) == 31 && sum > cutoff {
            return sum;
        }
    }
    sum
}

#[inline(always)]
fn sum16(values: &[f32; 16]) -> f32 {
    values[0]
        + values[1]
        + values[2]
        + values[3]
        + values[4]
        + values[5]
        + values[6]
        + values[7]
        + values[8]
        + values[9]
        + values[10]
        + values[11]
        + values[12]
        + values[13]
        + values[14]
        + values[15]
}

#[inline(always)]
fn sum8(values: &[f32; 8]) -> f32 {
    values[0]
        + values[1]
        + values[2]
        + values[3]
        + values[4]
        + values[5]
        + values[6]
        + values[7]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_l2_distance_squared_128(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;

    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();

    let a0 = _mm512_loadu_ps(a.add(0));
    let b0 = _mm512_loadu_ps(b.add(0));
    let d0 = _mm512_sub_ps(a0, b0);
    acc0 = _mm512_add_ps(acc0, _mm512_mul_ps(d0, d0));

    let a1 = _mm512_loadu_ps(a.add(16));
    let b1 = _mm512_loadu_ps(b.add(16));
    let d1 = _mm512_sub_ps(a1, b1);
    acc1 = _mm512_add_ps(acc1, _mm512_mul_ps(d1, d1));

    let a2 = _mm512_loadu_ps(a.add(32));
    let b2 = _mm512_loadu_ps(b.add(32));
    let d2 = _mm512_sub_ps(a2, b2);
    acc2 = _mm512_add_ps(acc2, _mm512_mul_ps(d2, d2));

    let a3 = _mm512_loadu_ps(a.add(48));
    let b3 = _mm512_loadu_ps(b.add(48));
    let d3 = _mm512_sub_ps(a3, b3);
    acc3 = _mm512_add_ps(acc3, _mm512_mul_ps(d3, d3));

    let a4 = _mm512_loadu_ps(a.add(64));
    let b4 = _mm512_loadu_ps(b.add(64));
    let d4 = _mm512_sub_ps(a4, b4);
    acc0 = _mm512_add_ps(acc0, _mm512_mul_ps(d4, d4));

    let a5 = _mm512_loadu_ps(a.add(80));
    let b5 = _mm512_loadu_ps(b.add(80));
    let d5 = _mm512_sub_ps(a5, b5);
    acc1 = _mm512_add_ps(acc1, _mm512_mul_ps(d5, d5));

    let a6 = _mm512_loadu_ps(a.add(96));
    let b6 = _mm512_loadu_ps(b.add(96));
    let d6 = _mm512_sub_ps(a6, b6);
    acc2 = _mm512_add_ps(acc2, _mm512_mul_ps(d6, d6));

    let a7 = _mm512_loadu_ps(a.add(112));
    let b7 = _mm512_loadu_ps(b.add(112));
    let d7 = _mm512_sub_ps(a7, b7);
    acc3 = _mm512_add_ps(acc3, _mm512_mul_ps(d7, d7));

    let sum01 = _mm512_add_ps(acc0, acc1);
    let sum23 = _mm512_add_ps(acc2, acc3);
    let sum = _mm512_add_ps(sum01, sum23);

    let mut tmp = [0.0f32; 16];
    _mm512_storeu_ps(tmp.as_mut_ptr(), sum);
    sum16(&tmp)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_l2_distance_squared_128_cutoff(
    a: *const f32,
    b: *const f32,
    cutoff: f32,
) -> f32 {
    use std::arch::x86_64::*;

    let mut sum = 0.0f32;
    let mut tmp = [0.0f32; 16];

    for base in [0usize, 32, 64, 96] {
        let mut acc = _mm512_setzero_ps();

        let a0 = _mm512_loadu_ps(a.add(base));
        let b0 = _mm512_loadu_ps(b.add(base));
        let d0 = _mm512_sub_ps(a0, b0);
        acc = _mm512_add_ps(acc, _mm512_mul_ps(d0, d0));

        let a1 = _mm512_loadu_ps(a.add(base + 16));
        let b1 = _mm512_loadu_ps(b.add(base + 16));
        let d1 = _mm512_sub_ps(a1, b1);
        acc = _mm512_add_ps(acc, _mm512_mul_ps(d1, d1));

        _mm512_storeu_ps(tmp.as_mut_ptr(), acc);
        sum += sum16(&tmp);
        if sum > cutoff {
            return sum;
        }
    }

    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_l2_distance_squared_128(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    for chunk in 0..16 {
        let lhs = _mm256_loadu_ps(a.add(chunk * 8));
        let rhs = _mm256_loadu_ps(b.add(chunk * 8));
        let diff = _mm256_sub_ps(lhs, rhs);
        let sq = _mm256_mul_ps(diff, diff);

        match chunk & 3 {
            0 => acc0 = _mm256_add_ps(acc0, sq),
            1 => acc1 = _mm256_add_ps(acc1, sq),
            2 => acc2 = _mm256_add_ps(acc2, sq),
            _ => acc3 = _mm256_add_ps(acc3, sq),
        }
    }

    let sum01 = _mm256_add_ps(acc0, acc1);
    let sum23 = _mm256_add_ps(acc2, acc3);
    let sum = _mm256_add_ps(sum01, sum23);

    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), sum);
    sum8(&tmp)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_l2_distance_squared_128_cutoff(
    a: *const f32,
    b: *const f32,
    cutoff: f32,
) -> f32 {
    use std::arch::x86_64::*;

    let mut sum = 0.0f32;
    let mut tmp = [0.0f32; 8];

    for base in [0usize, 32, 64, 96] {
        let mut acc = _mm256_setzero_ps();

        let a0 = _mm256_loadu_ps(a.add(base));
        let b0 = _mm256_loadu_ps(b.add(base));
        let d0 = _mm256_sub_ps(a0, b0);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(d0, d0));

        let a1 = _mm256_loadu_ps(a.add(base + 8));
        let b1 = _mm256_loadu_ps(b.add(base + 8));
        let d1 = _mm256_sub_ps(a1, b1);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(d1, d1));

        let a2 = _mm256_loadu_ps(a.add(base + 16));
        let b2 = _mm256_loadu_ps(b.add(base + 16));
        let d2 = _mm256_sub_ps(a2, b2);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(d2, d2));

        let a3 = _mm256_loadu_ps(a.add(base + 24));
        let b3 = _mm256_loadu_ps(b.add(base + 24));
        let d3 = _mm256_sub_ps(a3, b3);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(d3, d3));

        _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
        sum += sum8(&tmp);
        if sum > cutoff {
            return sum;
        }
    }

    sum
}
