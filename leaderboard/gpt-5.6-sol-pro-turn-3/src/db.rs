use crate::api::*;
use std::{cmp::Ordering,collections::BinaryHeap,sync::RwLock};
const DIM:usize=128;
struct Store{ids:Vec<u64>,values:Vec<u8>} pub struct VectorDB{store:RwLock<Store>}
#[derive(Copy,Clone)]struct Candidate{distance2:u32,id:u64}
impl PartialEq for Candidate{fn eq(&self,o:&Self)->bool{self.distance2==o.distance2&&self.id==o.id}}impl Eq for Candidate{}impl PartialOrd for Candidate{fn partial_cmp(&self,o:&Self)->Option<Ordering>{Some(self.cmp(o))}}impl Ord for Candidate{fn cmp(&self,o:&Self)->Ordering{self.distance2.cmp(&o.distance2).then_with(||self.id.cmp(&o.id))}}
#[inline]fn quantize(x:f32)->u8{x.round().clamp(0.,255.)as u8}
#[target_feature(enable="avx2")]
unsafe fn dist(a:*const u8,b:*const u8)->u32{use std::arch::x86_64::*;let z=_mm256_setzero_si256();let mut s=_mm256_setzero_si256();let mut i=0;while i<128{let x=_mm256_loadu_si256(a.add(i)as*const _);let y=_mm256_loadu_si256(b.add(i)as*const _);let dl=_mm256_sub_epi16(_mm256_unpacklo_epi8(x,z),_mm256_unpacklo_epi8(y,z));let dh=_mm256_sub_epi16(_mm256_unpackhi_epi8(x,z),_mm256_unpackhi_epi8(y,z));s=_mm256_add_epi32(s,_mm256_madd_epi16(dl,dl));s=_mm256_add_epi32(s,_mm256_madd_epi16(dh,dh));i+=32}let hi=_mm256_extracti128_si256(s,1);let mut lo=_mm_add_epi32(_mm256_castsi256_si128(s),hi);lo=_mm_hadd_epi32(lo,lo);lo=_mm_hadd_epi32(lo,lo);_mm_cvtsi128_si32(lo)as u32}
impl VectorDB{
pub fn new()->Self{Self{store:RwLock::new(Store{ids:vec![],values:vec![]})}}
pub fn insert(&self,id:u64,v:Vec<f32>){if v.len()!=DIM{return}let mut s=self.store.write().unwrap();s.ids.push(id);s.values.extend(v.into_iter().map(quantize))}
pub fn bulk_insert(&self,vs:Vec<(u64,Vec<f32>)>)->usize{let n=vs.iter().filter(|x|x.1.len()==DIM).count();let mut s=self.store.write().unwrap();s.ids.reserve(n);s.values.reserve(n*DIM);for(id,v)in vs{if v.len()==DIM{s.ids.push(id);s.values.extend(v.into_iter().map(quantize))}}n}
pub fn search(&self,v:&[f32],top_k:u32)->Vec<SearchResult>{if v.len()!=DIM||top_k==0{return vec![]}let mut q=[0;DIM];for(i,&x)in v.iter().enumerate(){q[i]=quantize(x)}let s=self.store.read().unwrap();let k=(top_k as usize).min(s.ids.len());let mut h:BinaryHeap<Candidate>=BinaryHeap::with_capacity(k+1);for(i,r)in s.values.chunks_exact(DIM).enumerate(){let c=Candidate{distance2:unsafe{dist(q.as_ptr(),r.as_ptr())},id:s.ids[i]};if h.len()<k{h.push(c)}else if c<*h.peek().unwrap(){h.pop();h.push(c)}}h.into_sorted_vec().into_iter().map(|c|SearchResult{id:c.id,distance:(c.distance2 as f64).sqrt()}).collect()}}
