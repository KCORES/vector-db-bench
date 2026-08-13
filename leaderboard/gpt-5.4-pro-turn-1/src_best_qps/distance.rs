use std::sync::OnceLock;

pub const DIM: usize = 128;

#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct AlignedVector(pub [f32; DIM]);

impl AlignedVector {
    #[inline]
    pub fn zero() -> Self {
        Self([0.0; DIM])
    }

    #[inline]
    pub fn from_slice(slice: &[f32]) -> Option<Self> {
        if slice.len() != DIM {
            return None;
        }
        let mut data = [0.0f32; DIM];
        data.copy_from_slice(slice);
        Some(Self(data))
    }

    #[inline(always)]
    pub fn as_ptr(&self) -> *const f32 {
        self.0.as_ptr()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistanceImplKind {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

static DISTANCE_IMPL: OnceLock<DistanceImplKind> = OnceLock::new();

#[inline(always)]
pub fn distance_impl_kind() -> DistanceImplKind {
    *DISTANCE_IMPL.get_or_init(detect_distance_impl)
}

fn detect_distance_impl() -> DistanceImplKind {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return DistanceImplKind::Avx512;
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return DistanceImplKind::Avx2;
        }
    }
    DistanceImplKind::Scalar
}

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != DIM || b.len() != DIM {
        return f64::INFINITY;
    }

    let lhs = match AlignedVector::from_slice(a) {
        Some(v) => v,
        None => return f64::INFINITY,
    };
    let rhs = match AlignedVector::from_slice(b) {
        Some(v) => v,
        None => return f64::INFINITY,
    };

    (l2_distance_squared_128(&lhs, &rhs) as f64).sqrt()
}

#[inline(always)]
pub fn vector_norm_squared_128(v: &AlignedVector) -> f32 {
    let data = &v.0;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let mut i = 0usize;
    while i < DIM {
        let x0 = data[i];
        let x1 = data[i + 1];
        let x2 = data[i + 2];
        let x3 = data[i + 3];
        acc0 += x0 * x0;
        acc1 += x1 * x1;
        acc2 += x2 * x2;
        acc3 += x3 * x3;
        i += 4;
    }

    acc0 + acc1 + acc2 + acc3
}

#[inline(always)]
pub fn l2_distance_squared_128(a: &AlignedVector, b: &AlignedVector) -> f32 {
    match distance_impl_kind() {
        DistanceImplKind::Scalar => l2_distance_squared_scalar(&a.0, &b.0),
        #[cfg(target_arch = "x86_64")]
        DistanceImplKind::Avx2 => unsafe { l2_distance_squared_avx2(a.as_ptr(), b.as_ptr()) },
        #[cfg(target_arch = "x86_64")]
        DistanceImplKind::Avx512 => unsafe { l2_distance_squared_avx512(a.as_ptr(), b.as_ptr()) },
    }
}

#[inline(always)]
fn l2_distance_squared_scalar(a: &[f32; DIM], b: &[f32; DIM]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let mut i = 0usize;
    while i < DIM {
        let d0 = a[i] - b[i];
        let d1 = a[i + 1] - b[i + 1];
        let d2 = a[i + 2] - b[i + 2];
        let d3 = a[i + 3] - b[i + 3];
        acc0 += d0 * d0;
        acc1 += d1 * d1;
        acc2 += d2 * d2;
        acc3 += d3 * d3;
        i += 4;
    }

    acc0 + acc1 + acc2 + acc3
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn l2_distance_squared_avx2(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;

    let mut acc = _mm256_setzero_ps();
    let mut offset = 0usize;
    while offset < DIM {
        let va = _mm256_load_ps(a.add(offset));
        let vb = _mm256_load_ps(b.add(offset));
        let diff = _mm256_sub_ps(va, vb);
        acc = _mm256_fmadd_ps(diff, diff, acc);
        offset += 8;
    }

    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    tmp.iter().sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn l2_distance_squared_avx512(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;

    let mut acc = _mm512_setzero_ps();
    let mut offset = 0usize;
    while offset < DIM {
        let va = _mm512_load_ps(a.add(offset));
        let vb = _mm512_load_ps(b.add(offset));
        let diff = _mm512_sub_ps(va, vb);
        acc = _mm512_fmadd_ps(diff, diff, acc);
        offset += 16;
    }

    _mm512_reduce_add_ps(acc)
}
