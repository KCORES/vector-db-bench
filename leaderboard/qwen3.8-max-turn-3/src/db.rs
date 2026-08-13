use crate::api::SearchResult;
use crate::distance;
use std::cell::RefCell;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::sync::RwLock;

const DIM: usize = 128;
const M: usize = 16; // max neighbors per upper layer
const M0: usize = 32; // max neighbors at layer 0
const S0: usize = M0; // id slots per node at layer 0
const TH: usize = 1 + M; // upper-layer block stride: [count, id x M]
const EF_CONSTRUCTION: usize = 200;
const EF_SEARCH: usize = 192;
const LANDMARKS: usize = 4; // extra evenly-spaced entry points for search
const NONE: u32 = u32::MAX;

/// (squared-distance, node) pair. Total order = lexicographic (distance, node id).
#[derive(Clone, Copy, PartialEq)]
struct Item {
    d: f32,
    n: u32,
}

impl Eq for Item {}

impl Ord for Item {
    fn cmp(&self, other: &Self) -> Ordering {
        self.d
            .partial_cmp(&other.d)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.n.cmp(&other.n))
    }
}

impl PartialOrd for Item {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Per-thread search scratch space: visited array, heaps and result buffers.
struct Scratch {
    visited: Vec<u8>,
    gen: u8,
    cand: BinaryHeap<Reverse<Item>>,
    res: BinaryHeap<Item>,
    out: Vec<Item>,
    sel: Vec<Item>,
}

impl Scratch {
    fn new() -> Self {
        Scratch {
            visited: Vec::new(),
            gen: 0,
            cand: BinaryHeap::with_capacity(1024),
            res: BinaryHeap::with_capacity(1024),
            out: Vec::with_capacity(1024),
            sel: Vec::with_capacity(M0),
        }
    }

    fn begin(&mut self, n: usize) -> u8 {
        if self.visited.len() < n {
            self.visited.resize(n, 0);
        }
        self.gen = self.gen.wrapping_add(1);
        if self.gen == u8::MAX {
            self.visited.fill(0);
            self.gen = 1;
        }
        self.gen
    }
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::new());
}

struct Hnsw {
    n: usize,
    data: Vec<f32>,   // contiguous N x DIM float storage
    ids: Vec<u64>,    // internal idx -> external id
    levels: Vec<u32>, // node level (max layer index of node)
    cnt0: Vec<u8>,    // layer-0 neighbor counts
    l0: Vec<u32>,     // layer-0 neighbor ids, stride S0, sorted by (dist, id) asc
    l0d: Vec<f32>,    // corresponding squared distances
    hi_off: Vec<u32>, // per-node offset into hi/hi_d (NONE if level == 0)
    hi: Vec<u32>,     // upper-layer blocks: [count, ids...] per layer, stride TH
    hi_d: Vec<f32>,   // upper-layer distance blocks (slot 0 unused), stride TH
    entry: u32,
    max_level: u32,
    rng: u64,
    ml: f64,
}

impl Hnsw {
    fn new() -> Self {
        let cap = 1_100_000usize;
        Hnsw {
            n: 0,
            data: Vec::with_capacity(cap * DIM),
            ids: Vec::with_capacity(cap),
            levels: Vec::with_capacity(cap),
            cnt0: Vec::with_capacity(cap),
            l0: Vec::with_capacity(cap * S0),
            l0d: Vec::with_capacity(cap * S0),
            hi_off: Vec::with_capacity(cap),
            hi: Vec::with_capacity(2_000_000),
            hi_d: Vec::with_capacity(2_000_000),
            entry: NONE,
            max_level: 0,
            rng: 0x9E37_79B9_7F4A_7C15,
            ml: 1.0 / (M as f64).ln(),
        }
    }

    #[inline(always)]
    fn vec_ptr(&self, i: u32) -> *const f32 {
        unsafe { self.data.as_ptr().add(i as usize * DIM) }
    }

    /// Squared L2 distance between vector `a` (raw pointer) and stored node `b`.
    #[inline(always)]
    fn dist_ptr(&self, a: *const f32, b: u32) -> f32 {
        unsafe { distance::l2_sqr_avx512(a, self.vec_ptr(b), DIM) }
    }

    #[inline(always)]
    fn dist_pair(&self, a: u32, b: u32) -> f32 {
        self.dist_ptr(self.vec_ptr(a), b)
    }

    /// Prefetch the first cache lines of a node's layer-0 adjacency list.
    #[inline(always)]
    fn prefetch_links0(&self, node: u32) {
        unsafe {
            let p = self.l0.as_ptr().add(node as usize * S0) as *const i8;
            std::arch::x86_64::_mm_prefetch(p, std::arch::x86_64::_MM_HINT_T0);
            std::arch::x86_64::_mm_prefetch(p.add(64), std::arch::x86_64::_MM_HINT_T0);
        }
    }

    fn neighbors_at(&self, node: u32, layer: u32) -> &[u32] {
        if layer == 0 {
            let off = node as usize * S0;
            let cnt = self.cnt0[node as usize] as usize;
            &self.l0[off..off + cnt]
        } else {
            let off = self.hi_off[node as usize] as usize + (layer as usize - 1) * TH;
            let cnt = self.hi[off] as usize;
            &self.hi[off + 1..off + 1 + cnt]
        }
    }

    /// Set the (forward) neighbor list of a freshly inserted node from items.
    fn set_links(&mut self, node: u32, layer: u32, items: &[Item]) {
        let m_max = if layer == 0 { M0 } else { M };
        let cnt = items.len().min(m_max);
        if layer == 0 {
            let off = node as usize * S0;
            for i in 0..cnt {
                self.l0[off + i] = items[i].n;
                self.l0d[off + i] = items[i].d;
            }
            self.cnt0[node as usize] = cnt as u8;
        } else {
            let off = self.hi_off[node as usize] as usize + (layer as usize - 1) * TH;
            self.hi[off] = cnt as u32;
            for i in 0..cnt {
                self.hi[off + 1 + i] = items[i].n;
                self.hi_d[off + 1 + i] = items[i].d;
            }
        }
    }

    /// Insert `new` (at squared distance `d_new`) into `node`'s sorted neighbor list,
    /// keeping at most m_max best by (dist, id). Requires no distance computations.
    fn add_reverse(&mut self, node: u32, layer: u32, new: u32, d_new: f32, m_max: usize) {
        let new_it = Item { d: d_new, n: new };
        if layer == 0 {
            let off = node as usize * S0;
            let cnt = self.cnt0[node as usize] as usize;
            if cnt == m_max {
                let far = Item {
                    d: self.l0d[off + m_max - 1],
                    n: self.l0[off + m_max - 1],
                };
                if new_it >= far {
                    return;
                }
            }
            let end = if cnt < m_max { cnt } else { m_max - 1 };
            let mut i = end;
            while i > 0 {
                let it = Item {
                    d: self.l0d[off + i - 1],
                    n: self.l0[off + i - 1],
                };
                if it <= new_it {
                    break;
                }
                i -= 1;
            }
            let dst = if cnt < m_max { cnt } else { m_max - 1 };
            if dst > i {
                self.l0.copy_within(off + i..off + dst, off + i + 1);
                self.l0d.copy_within(off + i..off + dst, off + i + 1);
            }
            self.l0[off + i] = new;
            self.l0d[off + i] = d_new;
            if cnt < m_max {
                self.cnt0[node as usize] = (cnt + 1) as u8;
            }
        } else {
            let off = self.hi_off[node as usize] as usize + (layer as usize - 1) * TH;
            let cnt = self.hi[off] as usize;
            if cnt == m_max {
                let far = Item {
                    d: self.hi_d[off + m_max],
                    n: self.hi[off + m_max],
                };
                if new_it >= far {
                    return;
                }
            }
            let end = if cnt < m_max { cnt } else { m_max - 1 };
            let mut i = end;
            while i > 0 {
                let it = Item {
                    d: self.hi_d[off + i],
                    n: self.hi[off + i],
                };
                if it <= new_it {
                    break;
                }
                i -= 1;
            }
            let dst = if cnt < m_max { cnt } else { m_max - 1 };
            if dst > i {
                self.hi.copy_within(off + 1 + i..off + 1 + dst, off + 2 + i);
                self.hi_d.copy_within(off + 1 + i..off + 1 + dst, off + 2 + i);
            }
            self.hi[off + 1 + i] = new;
            self.hi_d[off + 1 + i] = d_new;
            if cnt < m_max {
                self.hi[off] = (cnt + 1) as u32;
            }
        }
    }

    /// Diversity-based neighbor selection (hnswlib heuristic). Keeps a candidate only
    /// if it is closer to the query than to any already-selected neighbor, yielding
    /// edges that span diverse directions and greatly improving graph navigability.
    /// `cands` must be sorted ascending; result written to `sel`.
    fn select_heuristic(&self, cands: &[Item], m_max: usize, sel: &mut Vec<Item>) {
        sel.clear();
        for &c in cands {
            if sel.len() >= m_max {
                break;
            }
            let mut ok = true;
            for &s in sel.iter() {
                // Reject c if it is closer to an already-selected neighbor than to query.
                if self.dist_pair(c.n, s.n) < c.d {
                    ok = false;
                    break;
                }
            }
            if ok {
                sel.push(c);
            }
        }
        // If the heuristic was too aggressive, top up with nearest unused candidates.
        if sel.len() < m_max {
            for &c in cands {
                if sel.len() >= m_max {
                    break;
                }
                if !sel.iter().any(|s| s.n == c.n) {
                    sel.push(c);
                }
            }
        }
    }

    /// Greedy best-first descent within a single upper layer.
    fn greedy_descend(&self, q: *const f32, mut ep: u32, mut d: f32, layer: u32) -> (u32, f32) {
        loop {
            let mut best = NONE;
            let mut best_d = d;
            for &nb in self.neighbors_at(ep, layer) {
                let nd = self.dist_ptr(q, nb);
                if nd < best_d {
                    best_d = nd;
                    best = nb;
                }
            }
            if best == NONE {
                return (ep, d);
            }
            ep = best;
            d = best_d;
        }
    }

    /// Beam search on one layer. Results are written to `sc.out` sorted ascending.
    fn search_layer(
        &self,
        q: *const f32,
        entries: &[(f32, u32)],
        ef: usize,
        layer: u32,
        sc: &mut Scratch,
    ) {
        let gen = sc.gen;
        let visited = &mut sc.visited;
        let cand = &mut sc.cand;
        let res = &mut sc.res;
        cand.clear();
        res.clear();
        for &(d, node) in entries {
            if visited[node as usize] == gen {
                continue;
            }
            visited[node as usize] = gen;
            let it = Item { d, n: node };
            cand.push(Reverse(it));
            res.push(it);
        }
        while let Some(&Reverse(c)) = cand.peek() {
            if res.len() >= ef {
                if let Some(&top) = res.peek() {
                    if c > top {
                        break;
                    }
                }
            }
            let Reverse(c) = cand.pop().unwrap();
            let nbrs = self.neighbors_at(c.n, layer);
            let len = nbrs.len();
            let mut i = 0usize;
            while i < len {
                let nb = nbrs[i];
                if i + 3 < len {
                    distance::prefetch_vec(self.vec_ptr(nbrs[i + 3]));
                }
                if visited[nb as usize] != gen {
                    visited[nb as usize] = gen;
                    let it = Item {
                        d: self.dist_ptr(q, nb),
                        n: nb,
                    };
                    if res.len() < ef || it < *res.peek().unwrap() {
                        cand.push(Reverse(it));
                        res.push(it);
                        if res.len() > ef {
                            res.pop();
                        }
                        // Prefetch adjacency of the freshly enqueued candidate so it is
                        // resident when popped (layer 0 hot path).
                        if layer == 0 {
                            self.prefetch_links0(nb);
                        }
                    }
                }
                i += 1;
            }
        }
        sc.out.clear();
        sc.out.extend(res.drain());
        sc.out.sort_unstable();
    }

    fn random_level(&mut self) -> u32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x;
        let u = ((x >> 11) as f64 + 0.5) * (1.0 / 9_007_199_254_740_992.0); // (0,1)
        let l = (-u.ln() * self.ml).floor();
        l.min(12.0) as u32
    }

    fn add(&mut self, id: u64, v: &[f32], sc: &mut Scratch) {
        let idx = self.n as u32;
        let mut buf = [0f32; DIM];
        let take = v.len().min(DIM);
        buf[..take].copy_from_slice(&v[..take]);
        self.data.extend_from_slice(&buf);
        self.ids.push(id);
        self.levels.push(0);
        self.cnt0.push(0);
        self.l0.extend(std::iter::repeat(0u32).take(S0));
        self.l0d.extend(std::iter::repeat(0f32).take(S0));
        self.hi_off.push(NONE);
        self.n += 1;

        let level = self.random_level();
        self.levels[idx as usize] = level;
        if level > 0 {
            self.hi_off[idx as usize] = self.hi.len() as u32;
            let add = level as usize * TH;
            self.hi.resize(self.hi.len() + add, 0);
            self.hi_d.resize(self.hi_d.len() + add, 0.0);
        }

        if self.entry == NONE {
            self.entry = idx;
            self.max_level = level;
            return;
        }

        let q = self.vec_ptr(idx);
        let mut ep = self.entry;
        let mut d = self.dist_ptr(q, ep);

        let mut lc = self.max_level;
        while lc > level {
            let (nep, nd) = self.greedy_descend(q, ep, d, lc);
            ep = nep;
            d = nd;
            lc -= 1;
        }

        let mut entries: Vec<(f32, u32)> = vec![(d, ep)];
        let mut lc = level.min(self.max_level);
        loop {
            sc.begin(self.n);
            self.search_layer(q, &entries, EF_CONSTRUCTION, lc, sc);
            let m_max = if lc == 0 { M0 } else { M };
            // Select diverse neighbors via heuristic.
            let sel = &mut sc.sel;
            self.select_heuristic(&sc.out, m_max, sel);
            let items: Vec<Item> = sel.clone();
            self.set_links(idx, lc, &items);
            for &it in &items {
                self.add_reverse(it.n, lc, idx, it.d, m_max);
            }
            if lc == 0 {
                break;
            }
            entries = sc.out.iter().map(|it| (it.d, it.n)).collect();
            lc -= 1;
        }

        if level > self.max_level {
            self.entry = idx;
            self.max_level = level;
        }
    }

    fn search(&self, q: &[f32], k: usize, ef: usize, sc: &mut Scratch) -> Vec<(f64, u64)> {
        if self.entry == NONE {
            return Vec::new();
        }
        sc.begin(self.n);
        let qp = q.as_ptr();
        let mut ep = self.entry;
        let mut d = self.dist_ptr(qp, ep);
        let mut lc = self.max_level;
        while lc >= 1 {
            let (nep, nd) = self.greedy_descend(qp, ep, d, lc);
            ep = nep;
            d = nd;
            lc -= 1;
        }
        // Entry set: greedy-descent result plus evenly spaced landmarks across the
        // insertion order for extra coverage on hard distributions.
        let mut entries: Vec<(f32, u32)> = Vec::with_capacity(LANDMARKS + 1);
        entries.push((d, ep));
        if self.n > LANDMARKS + 1 {
            for i in 1..=LANDMARKS {
                let idx = ((i as u64 * self.n as u64) / (LANDMARKS as u64 + 1)) as u32;
                let dd = self.dist_ptr(qp, idx);
                entries.push((dd, idx));
            }
        }
        self.search_layer(qp, &entries, ef, 0, sc);
        sc.out
            .iter()
            .take(k)
            .map(|it| (((it.d.max(0.0)) as f64).sqrt(), self.ids[it.n as usize]))
            .collect()
    }
}

pub struct VectorDB {
    inner: RwLock<Hnsw>,
}

impl VectorDB {
    pub fn new() -> Self {
        VectorDB {
            inner: RwLock::new(Hnsw::new()),
        }
    }

    pub fn insert(&self, id: u64, vector: Vec<f32>) {
        let mut g = self.inner.write().unwrap();
        SCRATCH.with(|sc| {
            let mut sc = sc.borrow_mut();
            g.add(id, &vector, &mut sc);
        });
    }

    pub fn bulk_insert(&self, vectors: Vec<(u64, Vec<f32>)>) -> usize {
        let count = vectors.len();
        let mut g = self.inner.write().unwrap();
        SCRATCH.with(|sc| {
            let mut sc = sc.borrow_mut();
            for (id, v) in vectors {
                g.add(id, &v, &mut sc);
            }
        });
        count
    }

    pub fn search(&self, vector: &[f32], top_k: u32) -> Vec<SearchResult> {
        let k = top_k as usize;
        if k == 0 {
            return Vec::new();
        }
        let g = self.inner.read().unwrap();
        if g.n == 0 {
            return Vec::new();
        }
        let mut buf = [0f32; DIM];
        let take = vector.len().min(DIM);
        buf[..take].copy_from_slice(&vector[..take]);
        SCRATCH.with(|sc| {
            let mut sc = sc.borrow_mut();
            let res = g.search(&buf, k, EF_SEARCH.max(k), &mut sc);
            res.into_iter()
                .map(|(distance, id)| SearchResult { id, distance })
                .collect()
        })
    }
}
