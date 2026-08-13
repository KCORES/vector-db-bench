/// Euclidean (L2) distance. Mismatched trailing dimensions are not included;
/// database callers validate the fixed 128-dimensional shape at the boundary.
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x as f64 - y as f64;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}
