use std::collections::{BinaryHeap, HashMap};
use std::sync::{Arc, RwLock};
use std::cmp::Ordering;

#[derive(Debug, Clone)]
struct HeapItem {
    distance: f64,
    id: u64,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
    }
}

impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(other.distance.partial_cmp(&self.distance).unwrap_or(Ordering::Equal))
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other.distance.partial_cmp(&self.distance).unwrap_or(Ordering::Equal)
    }
}

fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    let mut sum_squared = 0.0f64;
    for i in 0..a.len() {
        let diff = (a[i] - b[i]) as f64;
        sum_squared += diff * diff;
    }
    sum_squared.sqrt()
}

fn main() {
    // Test with a small dataset
    let mut store = HashMap::new();
    
    // Insert 3 vectors - one identical, one close, one far
    let v1 = vec![1.0f32; 128];  // All 1.0s
    let v2 = vec![1.1f32; 128];  // All 1.1s
    let v3 = vec![10.0f32; 128]; // All 10.0s
    
    store.insert(1, v1.clone());
    store.insert(2, v2.clone());
    store.insert(3, v3.clone());
    
    let query = vec![1.0f32; 128];
    
    // Compute distances manually
    println!("Manual distance calculations:");
    println!("Distance to v1 (id=1): {}", l2_distance(&v1, &query));
    println!("Distance to v2 (id=2): {}", l2_distance(&v2, &query));
    println!("Distance to v3 (id=3): {}", l2_distance(&v3, &query));
    
    // Now test the heap logic
    let k = 2;
    let mut heap = BinaryHeap::with_capacity(k + 1);
    
    for (id, vec) in &store {
        let distance = l2_distance(vec, &query);
        if heap.len() < k {
            heap.push(HeapItem { distance, id: *id });
        } else {
            if let Some(top) = heap.peek() {
                if distance < top.distance {
                    heap.pop();
                    heap.push(HeapItem { distance, id: *id });
                }
            }
        }
    }
    
    let mut results: Vec<_> = heap.into_iter().collect();
    results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap_or(Ordering::Equal));
    
    println!("\nTop-2 results from heap:");
    for item in &results {
        println!("  ID: {}, distance: {}", item.id, item.distance);
    }
    
    println!("\nExpected: ID=1 (dist=0), ID=2 (dist>0)");
}