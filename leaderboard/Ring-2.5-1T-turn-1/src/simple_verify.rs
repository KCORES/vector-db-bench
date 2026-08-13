use std::collections::{BinaryHeap, HashMap};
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
    println!("Testing heap logic...");
    
    let mut heap = BinaryHeap::new();
    let k = 3;
    
    let test_distances = vec![5.0, 3.0, 8.0, 1.0, 4.0, 2.0, 7.0, 6.0];
    
    for (i, &dist) in test_distances.iter().enumerate() {
        let id = i as u64;
        if heap.len() < k {
            heap.push(HeapItem { distance: dist, id });
        } else {
            if let Some(top) = heap.peek() {
                if dist < top.distance {
                    println!("Replacing {} (dist={}) with {} (dist={})", 
                        top.id, top.distance, id, dist);
                    heap.pop();
                    heap.push(HeapItem { distance: dist, id });
                }
            }
        }
    }
    
    let mut results: Vec<_> = heap.into_iter().collect();
    results.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap_or(Ordering::Equal));
    
    println!("Final results:");
    for item in &results {
        println!("  ID: {}, distance: {}", item.id, item.distance);
    }
    
    // Expected: should have distances 1.0, 2.0, 3.0 (from indices 3, 5, 1)
    let expected_ids: Vec<u64> = vec![3, 5, 1];
    let result_ids: Vec<u64> = results.iter().map(|x| x.id).collect();
    
    if result_ids == expected_ids {
        println!("\n✓ Test PASSED");
    } else {
        println!("\n✗ Test FAILED");
        println!("Expected IDs: {:?}", expected_ids);
        println!("Got IDs:      {:?}", result_ids);
    }
}