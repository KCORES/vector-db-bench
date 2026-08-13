/// Euclidean (L2) distance. Accumulating in f64 gives stable API results for
/// arbitrary dimensional inputs; the database's fixed 128-D hot loop uses a
/// specialized SIMD-friendly implementation.
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "vectors must have equal dimensions");
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = (x as f64) - (y as f64);
            d * d
        })
        .sum::<f64>()
        .sqrt()
}
