use std::collections::BinaryHeap;
use std::cmp::Ordering;

#[derive(PartialEq, Debug)]
struct HeapItem {
    distance: f64,
    id: u64,
}

impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        other.distance.partial_cmp(&self.distance)
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other.distance.partial_cmp(&self.distance).unwrap_or(Ordering::Equal)
    }
}

fn main() {
    let mut heap = BinaryHeap::new();
    
    // Add some items
    heap.push(HeapItem { distance: 5.0, id: 1 });
    heap.push(HeapItem { distance: 1.0, id: 2 });
    heap.push(HeapItem { distance: 3.0, id: 3 });
    
    println!("Heap size: {}", heap.len());
    println!("Peek (max): {:?}", heap.peek());
    
    // Pop all items - should come out in descending order (max heap)
    while let Some(item) = heap.pop() {
        println!("Popped: id={}, distance={}", item.id, item.distance);
    }
}