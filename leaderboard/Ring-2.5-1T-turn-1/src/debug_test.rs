use std::collections::HashMap;

fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    let mut sum_squared = 0.0f64;
    for i in 0..a.len() {
        let diff = (a[i] - b[i]) as f64;
        sum_squared += diff * diff;
    }
    sum_squared.sqrt()
}

fn main() {
    // Simple test - insert a few vectors and search
    let mut store = HashMap::new();
    
    // Insert test vectors
    let id1 = 1;
    let v1 = vec![1.0f32, 2.0, 3.0];
    let id2 = 2;
    let v2 = vec![1.1f32, 2.1, 3.1];
    let id3 = 3;
    let v3 = vec![10.0f32, 20.0, 30.0];
    
    store.insert(id1, v1.clone());
    store.insert(id2, v2.clone());
    store.insert(id3, v3.clone());
    
    let query = vec![1.0f32, 2.0, 3.0];
    
    // Compute all distances
    let mut distances = Vec::new();
    for (id, vec) in &store {
        let dist = l2_distance(vec, &query);
        distances.push((*id, dist));
        println!("ID: {}, distance: {}", id, dist);
    }
    
    // Sort by distance
    distances.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    
    println!("\nSorted by distance:");
    for (i, (id, dist)) in distances.iter().enumerate() {
        println!("{}: ID {}, distance {}", i+1, id, dist);
    }
    
    // Expected: ID 1 closest (distance 0), ID 2 close (distance ~0.173), ID 3 far
}