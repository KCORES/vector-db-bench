use std::arch::x86_64::*;

#[inline(always)]
pub fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    
    unsafe {
        l2_distance_avx512(a, b)
    }
}

#[inline(always)]
unsafe fn l2_distance_avx512(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = _mm512_setzero_ps();
    let mut i = 0;
    
    while i + 64 <= a.len() {
        let va0 = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb0 = _mm512_loadu_ps(b.as_ptr().add(i));
        let diff0 = _mm512_sub_ps(va0, vb0);
        sum = _mm512_fmadd_ps(diff0, diff0, sum);
        
        let va1 = _mm512_loadu_ps(a.as_ptr().add(i + 16));
        let vb1 = _mm512_loadu_ps(b.as_ptr().add(i + 16));
        let diff1 = _mm512_sub_ps(va1, vb1);
        sum = _mm512_fmadd_ps(diff1, diff1, sum);
        
        let va2 = _mm512_loadu_ps(a.as_ptr().add(i + 32));
        let vb2 = _mm512_loadu_ps(b.as_ptr().add(i + 32));
        let diff2 = _mm512_sub_ps(va2, vb2);
        sum = _mm512_fmadd_ps(diff2, diff2, sum);
        
        let va3 = _mm512_loadu_ps(a.as_ptr().add(i + 48));
        let vb3 = _mm512_loadu_ps(b.as_ptr().add(i + 48));
        let diff3 = _mm512_sub_ps(va3, vb3);
        sum = _mm512_fmadd_ps(diff3, diff3, sum);
        
        i += 64;
    }
    
    while i + 16 <= a.len() {
        let va = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i));
        let diff = _mm512_sub_ps(va, vb);
        sum = _mm512_fmadd_ps(diff, diff, sum);
        i += 16;
    }
    
    let mut total = _mm512_reduce_add_ps(sum);
    
    while i < a.len() {
        let diff = a[i] - b[i];
        total += diff * diff;
        i += 1;
    }
    
    total as f64
}

#[inline(always)]
pub fn l2_distance_128(query: &[f32], data: &[f32]) -> f64 {
    debug_assert_eq!(query.len(), 128);
    debug_assert_eq!(data.len(), 128);
    
    unsafe {
        let mut sum = _mm512_setzero_ps();
        
        let q0 = _mm512_loadu_ps(query.as_ptr());
        let v0 = _mm512_loadu_ps(data.as_ptr());
        let d0 = _mm512_sub_ps(v0, q0);
        sum = _mm512_fmadd_ps(d0, d0, sum);
        
        let q1 = _mm512_loadu_ps(query.as_ptr().add(16));
        let v1 = _mm512_loadu_ps(data.as_ptr().add(16));
        let d1 = _mm512_sub_ps(v1, q1);
        sum = _mm512_fmadd_ps(d1, d1, sum);
        
        let q2 = _mm512_loadu_ps(query.as_ptr().add(32));
        let v2 = _mm512_loadu_ps(data.as_ptr().add(32));
        let d2 = _mm512_sub_ps(v2, q2);
        sum = _mm512_fmadd_ps(d2, d2, sum);
        
        let q3 = _mm512_loadu_ps(query.as_ptr().add(48));
        let v3 = _mm512_loadu_ps(data.as_ptr().add(48));
        let d3 = _mm512_sub_ps(v3, q3);
        sum = _mm512_fmadd_ps(d3, d3, sum);
        
        let q4 = _mm512_loadu_ps(query.as_ptr().add(64));
        let v4 = _mm512_loadu_ps(data.as_ptr().add(64));
        let d4 = _mm512_sub_ps(v4, q4);
        sum = _mm512_fmadd_ps(d4, d4, sum);
        
        let q5 = _mm512_loadu_ps(query.as_ptr().add(80));
        let v5 = _mm512_loadu_ps(data.as_ptr().add(80));
        let d5 = _mm512_sub_ps(v5, q5);
        sum = _mm512_fmadd_ps(d5, d5, sum);
        
        let q6 = _mm512_loadu_ps(query.as_ptr().add(96));
        let v6 = _mm512_loadu_ps(data.as_ptr().add(96));
        let d6 = _mm512_sub_ps(v6, q6);
        sum = _mm512_fmadd_ps(d6, d6, sum);
        
        let q7 = _mm512_loadu_ps(query.as_ptr().add(112));
        let v7 = _mm512_loadu_ps(data.as_ptr().add(112));
        let d7 = _mm512_sub_ps(v7, q7);
        sum = _mm512_fmadd_ps(d7, d7, sum);
        
        _mm512_reduce_add_ps(sum) as f64
    }
}
