#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0_f64;
    // Unroll loop for better performance
    let len = a.len();
    let mut i = 0;
    
    // Process 8 elements at a time
    while i + 8 <= len {
        let d0 = (a[i] - b[i]) as f64;
        let d1 = (a[i+1] - b[i+1]) as f64;
        let d2 = (a[i+2] - b[i+2]) as f64;
        let d3 = (a[i+3] - b[i+3]) as f64;
        let d4 = (a[i+4] - b[i+4]) as f64;
        let d5 = (a[i+5] - b[i+5]) as f64;
        let d6 = (a[i+6] - b[i+6]) as f64;
        let d7 = (a[i+7] - b[i+7]) as f64;
        sum += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
        i += 8;
    }
    
    // Handle remaining elements
    while i < len {
        let diff = (a[i] - b[i]) as f64;
        sum += diff * diff;
        i += 1;
    }
    
    sum.sqrt()
}
