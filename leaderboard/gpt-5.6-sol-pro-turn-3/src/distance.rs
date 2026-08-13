/// L2 distance. The public helper accepts arbitrary equal-length slices.
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    for i in (0..a.len()).step_by(2) {
        let d = (a[i] - b[i]) as f64;
        s0 += d * d;
        if i + 1 < a.len() {
            let d = (a[i + 1] - b[i + 1]) as f64;
            s1 += d * d;
        }
    }
    (s0 + s1).sqrt()
}

/// Hot-path squared distance for the fixed dimensional database. f32
/// accumulation is enough for ranking and lets LLVM emit wide SIMD FMAs.
#[inline(always)]
pub fn l2_distance_squared_128(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), 128);
    debug_assert_eq!(b.len(), 128);
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i < 128 {
        let d0 = a[i] - b[i];
        let d1 = a[i + 1] - b[i + 1];
        let d2 = a[i + 2] - b[i + 2];
        let d3 = a[i + 3] - b[i + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
        i += 4;
    }
    (s0 + s1) + (s2 + s3)
}
