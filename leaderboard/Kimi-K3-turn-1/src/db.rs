use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use parking_lot::{Mutex, RwLock};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

use crate::api::SearchResult;
use crate::distance::l2_distance_sq;

const DIM: usize = 128;
const M: usize = 16;
const M_MAX0: usize = 32;
const EF_CONSTRUCTION: usize = 140;
const EF_SEARCH: usize = 70;
const LEVEL_CAP: usize = 16;

pub struct VectorDB {
    inner: RwLock<Inner>,
}

struct Inner {
    ids: Vec<u64>,
    vectors: Vec<[f32; DIM]>,
    graph: Vec<Node>,
    entry: u32,
    max_level: usize,
    m: usize,
    m_max: usize,
    m_max0: usize,
    ef_construction: usize,
    ef_search: usize,
    m_l: f64,
    rng: Mutex<rand::rngs::SmallRng>,
    visited: Vec<AtomicU64>,
    next_epoch: AtomicU64,
}

struct Node {
    level: usize,
    neighbors: Vec<Vec<u32>>,
}

#[derive(PartialEq)]
struct HeapItem(f32, u32);

// Distances are always non-negative, so this equality relation is valid.
impl Eq for HeapItem {}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .to_bits()
            .cmp(&other.0.to_bits())
            .then(self.1.cmp(&other.1))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl VectorDB {
    pub fn new() -> Self {
        let rng = rand::rngs::SmallRng::seed_from_u64(123456789);
        VectorDB {
            inner: RwLock::new(Inner::new(rng)),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        if vector.len() != DIM {
            return;
        }
        let mut arr = [0.0f32; DIM];
        arr.copy_from_slice(&vector);
        let mut inner = self.inner.write();
        inner.insert(id, arr);
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let mut data: Vec<(u64, [f32; DIM])> = vectors
            .into_iter()
            .filter(|(_, v)| v.len() == DIM)
            .map(|(id, v)| {
                let mut arr = [0.0f32; DIM];
                arr.copy_from_slice(&v);
                (id, arr)
            })
            .collect();
        if data.is_empty() {
            return 0;
        }
        let count = data.len();

        // Shuffle once so that the HNSW build order is effectively random.
        {
            let inner = self.inner.read();
            let mut rng = inner.rng.lock();
            data.shuffle(&mut *rng);
        }

        let mut inner = self.inner.write();
        for (id, vec) in data {
            inner.insert(id, vec);
        }
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        if vector.len() != DIM {
            return vec![];
        }
        let inner = self.inner.read();
        let n = inner.vectors.len();
        if n == 0 {
            return vec![];
        }
        let top_k = top_k.min(n as u32) as usize;
        let ef = top_k.max(inner.ef_search);

        let epoch = inner.next_epoch.fetch_add(1, AtomicOrdering::Relaxed);
        let visited = &inner.visited;

        let mut entry = inner.entry;
        for l in (1..=inner.max_level).rev() {
            entry = inner.greedy_search(vector, entry, l).0;
        }

        let knn = inner.search_layer(vector, entry, 0, ef, epoch, visited);
        let mut out = Vec::with_capacity(top_k);
        for (d, idx) in knn.iter().take(top_k) {
            out.push(SearchResult {
                id: inner.ids[*idx as usize],
                distance: (*d as f64).sqrt(),
            });
        }
        out
    }
}

impl Inner {
    fn new(rng: rand::rngs::SmallRng) -> Self {
        Self {
            ids: Vec::with_capacity(1_100_000),
            vectors: Vec::with_capacity(1_100_000),
            graph: Vec::with_capacity(1_100_000),
            entry: 0,
            max_level: 0,
            m: M,
            m_max: M,
            m_max0: M_MAX0,
            ef_construction: EF_CONSTRUCTION,
            ef_search: EF_SEARCH,
            m_l: 1.0 / (M as f64).ln(),
            rng: Mutex::new(rng),
            visited: Vec::with_capacity(1_100_000),
            next_epoch: AtomicU64::new(1),
        }
    }

    fn insert(&mut self, id: u64, vector: [f32; DIM]) {
        let new_idx = self.vectors.len() as u32;
        self.ids.push(id);
        self.vectors.push(vector);
        if self.visited.len() <= new_idx as usize {
            self.visited.push(AtomicU64::new(0));
        }

        if new_idx == 0 {
            self.graph.push(Node {
                level: 0,
                neighbors: vec![Vec::with_capacity(self.m_max0)],
            });
            self.entry = 0;
            self.max_level = 0;
            return;
        }

        let level = self.random_level();
        let mut neighbor_vecs = Vec::with_capacity(level + 1);
        for l in 0..=level {
            let cap = if l == 0 { self.m_max0 } else { self.m_max };
            neighbor_vecs.push(Vec::with_capacity(cap));
        }
        self.graph.push(Node {
            level,
            neighbors: neighbor_vecs,
        });

        let query = self.vectors[new_idx as usize].as_ref();

        // Find the best entry point on levels above the new level.
        let mut curr = self.entry;
        for l in (level + 1..=self.max_level).rev() {
            curr = self.greedy_search(query, curr, l).0;
        }

        // Add connections from the new node at each relevant level.
        let mut entry0 = curr;
        let max_level = self.max_level;
        for l in (0..=level.min(max_level)).rev() {
            let max_deg = if l == 0 { self.m_max0 } else { self.m_max };
            let epoch = self.next_epoch.fetch_add(1, AtomicOrdering::Relaxed);
            let visited = &self.visited;
            let neighbors = self.search_layer(query, entry0, l, self.ef_construction, epoch, visited);
            let selected = self.select_neighbors(&neighbors, max_deg);

            for &nb in &selected {
                self.graph[new_idx as usize].neighbors[l].push(nb);
                self.graph[nb as usize].neighbors[l].push(new_idx);
            }

            for &nb in &selected {
                let old: Vec<u32> = self.graph[nb as usize].neighbors[l].clone();
                if old.len() > max_deg {
                    let mut candidates: Vec<(f32, u32)> = old
                        .iter()
                        .map(|&x| (self.dist_idx(nb, x), x))
                        .collect();
                    candidates.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                    let pruned = self.select_neighbors(&candidates, max_deg);
                    self.graph[nb as usize].neighbors[l] = pruned;
                }
            }

            if !selected.is_empty() {
                entry0 = selected[0];
            }
        }

        if level > self.max_level {
            self.max_level = level;
            self.entry = new_idx;
        }
    }

    fn random_level(&self) -> usize {
        let mut rng = self.rng.lock();
        let r: f64 = rng.gen();
        let level = (-r.ln() * self.m_l).floor() as usize;
        level.min(LEVEL_CAP)
    }

    #[inline]
    fn dist_idx(&self, i: u32, j: u32) -> f32 {
        l2_distance_sq(self.vectors[i as usize].as_ref(), self.vectors[j as usize].as_ref())
    }

    #[inline]
    fn dist_query(&self, query: &[f32], idx: u32) -> f32 {
        l2_distance_sq(query, self.vectors[idx as usize].as_ref())
    }

    fn greedy_search(&self, query: &[f32], entry: u32, level: usize) -> (u32, f32) {
        let mut curr = entry;
        let mut curr_dist = self.dist_query(query, curr);
        loop {
            let mut best = curr;
            let mut best_dist = curr_dist;
            for &n in &self.graph[curr as usize].neighbors[level] {
                let d = self.dist_query(query, n);
                if d < best_dist {
                    best = n;
                    best_dist = d;
                }
            }
            if best == curr {
                break;
            }
            curr = best;
            curr_dist = best_dist;
        }
        (curr, curr_dist)
    }

    fn search_layer(
        &self,
        query: &[f32],
        entry: u32,
        level: usize,
        ef: usize,
        epoch: u64,
        visited: &[AtomicU64],
    ) -> Vec<(f32, u32)> {
        let ef = ef.max(1);
        let mut candidates: BinaryHeap<Reverse<HeapItem>> = BinaryHeap::with_capacity(ef * 2);
        let mut top: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(ef + 1);

        let d_entry = self.dist_query(query, entry);
        if mark(visited, epoch, entry) {
            candidates.push(Reverse(HeapItem(d_entry, entry)));
            top.push(HeapItem(d_entry, entry));
        }

        while let Some(Reverse(HeapItem(d, node))) = candidates.pop() {
            if let Some(&HeapItem(worst, _)) = top.peek() {
                if d > worst {
                    break;
                }
            }
            for &n in &self.graph[node as usize].neighbors[level] {
                if mark(visited, epoch, n) {
                    let nd = self.dist_query(query, n);
                    if top.len() < ef || nd < top.peek().unwrap().0 {
                        candidates.push(Reverse(HeapItem(nd, n)));
                        top.push(HeapItem(nd, n));
                        if top.len() > ef {
                            top.pop();
                        }
                    }
                }
            }
        }

        top.into_sorted_vec()
            .into_iter()
            .map(|HeapItem(d, i)| (d, i))
            .collect()
    }

    fn select_neighbors(&self, candidates: &[(f32, u32)], max_deg: usize) -> Vec<u32> {
        let mut result = Vec::with_capacity(max_deg);
        for &(d, c) in candidates {
            if result.len() >= max_deg {
                break;
            }
            let mut add = true;
            for &r in &result {
                if self.dist_idx(c, r) < d {
                    add = false;
                    break;
                }
            }
            if add {
                result.push(c);
            }
        }
        result
    }
}

#[inline]
fn mark(visited: &[AtomicU64], epoch: u64, idx: u32) -> bool {
    let slot = &visited[idx as usize];
    if slot.load(AtomicOrdering::Relaxed) == epoch {
        return false;
    }
    slot.store(epoch, AtomicOrdering::Relaxed);
    true
}
