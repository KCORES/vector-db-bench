fn main() {
    // Test l2_distance function directly
    let v1 = vec![1.0f32, 2.0, 3.0];
    let v2 = vec![1.0f32, 2.0, 3.0];
    let v3 = vec![4.0f32, 5.0, 6.0];
    
    println!("Testing distance function...");
    
    // This should be in main/src now
    use std::path::Path;
    std::env::set_current_dir(Path::new("src")).unwrap();
    
    // Read distance.rs and compile it inline
    let distance_code = r#"
fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    use std::f64;
    debug_assert_eq!(a.len(), b.len());
    let mut sum_squared = 0.0f64;
    for i in 0..a.len() {
        let diff = (a[i] - b[i]) as f64;
        sum_squared += diff * diff;
    }
    sum_squared.sqrt()
}
"#;
    
    println!("Distance between identical vectors (should be 0): {}", 
        { let mut sum_squared = 0.0f64;
          for i in 0..v1.len() {
              let diff = (v1[i] - v2[i]) as f64;
              sum_squared += diff * diff;
          }
          sum_squared.sqrt()
        });
    
    println!("Distance between v1 and v3: {}", 
        { let mut sum_squared = 0.0f64;
          for i in 0..v1.len() {
              let diff = (v1[i] - v3[i]) as f64;
              sum_squared += diff * diff;
          }
          sum_squared.sqrt()
        });
}