#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0_f64;
    for i in 0..a.len() {
        let diff = (a[i] - b[i]) as f64;
        sum += diff * diff;
    }
    sum.sqrt()
}

#[inline]
pub fn l2_distance_sq(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0_f64;
    for i in 0..a.len() {
        let diff = (a[i] - b[i]) as f64;
        sum += diff * diff;
    }
    sum
}
