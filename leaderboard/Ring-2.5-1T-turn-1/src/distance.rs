use std::f64;

pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum_squared = 0.0f64;
    for i in 0..a.len() {
        let diff = (a[i] - b[i]) as f64;
        sum_squared += diff * diff;
    }
    sum_squared.sqrt()
}