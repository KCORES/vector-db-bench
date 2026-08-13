use crate::api::*;
use crate::distance::l2_distance;
use std::sync::Mutex;

pub struct VectorDB {
    data: Mutex<Data>,
}

struct Data {
    ids: Vec<u64>,
    vectors: Vec<f32>,
}

const DIM: usize = 128;

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            data: Mutex::new(Data {
                ids: Vec::new(),
                vectors: Vec::new(),
            }),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut d = self.data.lock().unwrap();
        d.ids.push(id);
        d.vectors.extend_from_slice(&vector);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut d = self.data.lock().unwrap();
        let n = vectors.len();
        for (id, v) in vectors {
            d.ids.push(id);
            d.vectors.extend_from_slice(&v);
        }
        n
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let top_k = top_k as usize;
        let d = self.data.lock().unwrap();
        let n = d.ids.len();
        let data = d.vectors.as_ptr();
        let ids = &d.ids;

        let mut heap: Vec<(f64, u64)> = Vec::with_capacity(top_k);

        for i in 0..n {
            let vec_ptr = unsafe { std::slice::from_raw_parts(data.add(i * DIM), DIM) };
            let dist = l2_distance(vector, vec_ptr);

            if heap.len() < top_k {
                heap.push((dist, ids[i]));
                if heap.len() == top_k {
                    heap.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                }
            } else if dist < heap[0].0 {
                heap[0] = (dist, ids[i]);
                sift_down(&mut heap, 0);
            }
        }

        heap.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        heap.into_iter()
            .map(|(distance, id)| SearchResult { id, distance })
            .collect()
    }
}

#[inline(always)]
fn sift_down(heap: &mut [(f64, u64)], mut i: usize) {
    let len = heap.len();
    loop {
        let mut largest = i;
        let l = 2 * i + 1;
        let r = 2 * i + 2;
        if l < len && heap[l].0 > heap[largest].0 {
            largest = l;
        }
        if r < len && heap[r].0 > heap[largest].0 {
            largest = r;
        }
        if largest == i {
            break;
        }
        heap.swap(i, largest);
        i = largest;
    }
}
