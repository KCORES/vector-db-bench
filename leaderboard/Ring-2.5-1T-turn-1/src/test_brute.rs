use std::collections::HashMap;
use std::cmp::Ordering;

fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    let mut sum_squared = 0.0f64;
    for i in 0..a.len() {
        let diff = (a[i] - b[i]) as f64;
        sum_squared += diff * diff;
    }
    sum_squared.sqrt()
}

fn main() {
    // Simple test case
    let mut store = HashMap::new();
    
    // Insert test vectors
    store.insert(1, vec![1.0, 2.0, 3.0]);
    store.insert(2, vec![1.1, 2.1, 3.1]);
    store.insert(3, vec![10.0, 20.0, 30.0]);
    store.insert(4, vec![1.2, 2.2, 3.2]);
    
    let query = vec![1.0, 2.0, 3.0];
    
    // Compute distances
    for (id, vec) in &store {
        let dist = l2_distance(vec, &query);
        println!("ID: {}, distance: {}", id, dist);
    }
    
    println!("\nExpected: ID 1 = 0.0, ID 2 ≈ 0.173, ID 4 ≈ 0.346, ID 3 ≈ 37.4");
}