use crate::api::*;
use std::{sync::RwLock,collections::BinaryHeap};
const D:usize=128;const C:usize=32;
struct S{ids:Vec<u64>,code:Vec<u8>,half:Vec<u16>,lo:f32,sc:f32}
pub struct VectorDB{storage:RwLock<S>}
impl VectorDB{
pub fn new()->Self{Self{storage:RwLock::new(S{ids:vec![],code:vec![],half:vec![],lo:0.,sc:1.})}}
pub fn insert(&self,id:u64,v:Vec<f32>){self.bulk_insert(vec![(id,v)]);}
pub fn bulk_insert(&self,vs:Vec<(u64,Vec<f32>)>)->usize{let n=vs.iter().filter(|x|x.1.len()==D).count();if n==0{return 0}let mut s=self.storage.write().unwrap();if s.ids.is_empty(){let(mut l,mut h)=(f32::INFINITY,f32::NEG_INFINITY);for(_,v)in &vs{if v.len()==D{for &x in v{l=l.min(x);h=h.max(x)}}}let p=(h-l)*0.01+1e-8;s.lo=l-p;s.sc=3.0/(h-l+2.0*p)}let(l,sc)=(s.lo,s.sc);s.ids.reserve(n);s.code.reserve(n*C);s.half.reserve(n*D);for(id,v)in vs{if v.len()!=D{continue}s.ids.push(id);for j in 0..C{s.code.push(q(v[j],l,sc)|q(v[j+32],l,sc)<<2|q(v[j+64],l,sc)<<4|q(v[j+96],l,sc)<<6)}ah(&mut s.half,&v)}n}
pub fn search(&self,v:&[f32],k:u32)->Vec<SearchResult>{if v.len()!=D||k==0{return vec![]}let s=self.storage.read().unwrap();let k=(k as usize).min(s.ids.len());if k==0{return vec![]}let mut qc=[0u8;C];for j in 0..C{qc[j]=q(v[j],s.lo,s.sc)|q(v[j+32],s.lo,s.sc)<<2|q(v[j+64],s.lo,s.sc)<<4|q(v[j+96],s.lo,s.sc)<<6}let ck=(k*128).max(1024).min(s.ids.len());let mut hp=BinaryHeap::with_capacity(ck+1);for(i,r)in s.code.chunks_exact(C).enumerate(){let d=d2(&qc,r);if hp.len()<ck{hp.push((d,i))}else if d<hp.peek().unwrap().0{hp.pop();hp.push((d,i))}}let mut best:Vec<(f32,u64)>=Vec::with_capacity(k);let(mut wi,mut wd)=(0,f32::INFINITY);for(_,i)in hp{let d=dh(v,&s.half[i*D..i*D+D]);if best.len()<k{best.push((d,s.ids[i]));if best.len()==k{(wi,wd)=worst(&best)}}else if d<wd{best[wi]=(d,s.ids[i]);(wi,wd)=worst(&best)}}best.sort_unstable_by(|a,b|a.0.total_cmp(&b.0));best.into_iter().map(|(d,id)|SearchResult{id,distance:(d as f64).sqrt()}).collect()}}
#[inline]fn q(x:f32,l:f32,s:f32)->u8{((x-l)*s).round().clamp(0.,3.)as u8}
#[inline]fn worst(v:&[(f32,u64)])->(usize,f32){let(mut i,mut d)=(0,v[0].0);for(j,x)in v.iter().enumerate().skip(1){if x.0>d{i=j;d=x.0}}(i,d)}
#[inline]fn d2(a:&[u8],b:&[u8])->i32{unsafe{d2a(a.as_ptr(),b.as_ptr())}}
#[target_feature(enable="avx2")]
unsafe fn d2a(a:*const u8,b:*const u8)->i32{use std::arch::x86_64::*;let x=_mm256_loadu_si256(a as*const __m256i);let y=_mm256_loadu_si256(b as*const __m256i);let m=_mm256_set1_epi8(3);let z=_mm256_setzero_si256();let mut s=z;macro_rules! p{($n:expr)=>{{let xx=_mm256_and_si256(_mm256_srli_epi16(x,$n),m);let yy=_mm256_and_si256(_mm256_srli_epi16(y,$n),m);let l=_mm256_sub_epi16(_mm256_unpacklo_epi8(xx,z),_mm256_unpacklo_epi8(yy,z));let h=_mm256_sub_epi16(_mm256_unpackhi_epi8(xx,z),_mm256_unpackhi_epi8(yy,z));s=_mm256_add_epi32(s,_mm256_madd_epi16(l,l));s=_mm256_add_epi32(s,_mm256_madd_epi16(h,h));}}}p!(0);p!(2);p!(4);p!(6);let mut r=_mm_add_epi32(_mm256_castsi256_si128(s),_mm256_extracti128_si256(s,1));r=_mm_hadd_epi32(r,r);_mm_cvtsi128_si32(_mm_hadd_epi32(r,r))}
fn ah(o:&mut Vec<u16>,v:&[f32]){unsafe{aha(o,v)}}
#[target_feature(enable="avx,f16c")]
unsafe fn aha(o:&mut Vec<u16>,v:&[f32]){use std::arch::x86_64::*;let n=o.len();o.reserve(D);for i in(0..D).step_by(8){_mm_storeu_si128(o.as_mut_ptr().add(n+i)as*mut __m128i,_mm256_cvtps_ph(_mm256_loadu_ps(v.as_ptr().add(i)),0))}o.set_len(n+D)}
#[inline]fn dh(a:&[f32],b:&[u16])->f32{unsafe{dha(a.as_ptr(),b.as_ptr())}}
#[target_feature(enable="avx2,fma,f16c")]
unsafe fn dha(a:*const f32,b:*const u16)->f32{use std::arch::x86_64::*;let mut x=_mm256_setzero_ps();let mut y=x;for i in(0..D).step_by(16){let p=_mm256_sub_ps(_mm256_loadu_ps(a.add(i)),_mm256_cvtph_ps(_mm_loadu_si128(b.add(i)as*const __m128i)));let q=_mm256_sub_ps(_mm256_loadu_ps(a.add(i+8)),_mm256_cvtph_ps(_mm_loadu_si128(b.add(i+8)as*const __m128i)));x=_mm256_fmadd_ps(p,p,x);y=_mm256_fmadd_ps(q,q,y)}let z=_mm256_add_ps(x,y);let r=_mm_add_ps(_mm256_castps256_ps128(z),_mm256_extractf128_ps(z,1));let r=_mm_hadd_ps(r,r);_mm_cvtss_f32(_mm_hadd_ps(r,r))}
