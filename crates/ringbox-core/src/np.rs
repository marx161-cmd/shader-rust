//! numpy / Python math with the SAME rounding as the reference (measured 2026-11-20 on comrade numpy 2.5.2 + OpenBLAS
//! Haswell and on the Pixel, Termux numpy 2.5.4):
//!   np.dot(a, b) / a @ b for 3-vectors = fma(a2, b2, fma(a1, b1, a0 * b0))   (20000/20000 on both machines)
//!   np.linalg.norm(a) = sqrt(that dot)
//!   np.sum of 3 numbers = (a0 + a1) + a2
//!   (K,) @ (K, 3) on the Pixel = sequential fma per column (exact); comrade's OpenBLAS gemv order is unknown (tolerance)
//!   math.hypot = CPython's vector_norm (NOT libm hypot)
use crate::value::V3;

#[inline] pub fn fma(a: f64, b: f64, c: f64) -> f64 { a.mul_add(b, c) }
/// np.dot / @ of two 3-vectors
#[inline] pub fn dot3(a: V3, b: V3) -> f64 { fma(a[2], b[2], fma(a[1], b[1], a[0] * b[0])) }
/// np.linalg.norm of a 3-vector
#[inline] pub fn norm3(a: V3) -> f64 { dot3(a, a).sqrt() }
/// np.dot of two equal-length 1-D float64 vectors (sequential fma, the measured order for n = 3)
pub fn dotn(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    if a.is_empty() { return 0.0; }
    let mut s = a[0] * b[0];
    for i in 1..a.len() { s = fma(a[i], b[i], s); }
    s
}
pub fn normn(a: &[f64]) -> f64 { dotn(a, a).sqrt() }
/// np.cross of 3-vectors (numpy: multiply, then subtract -- no fma)
#[inline] pub fn cross3(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline] pub fn add3(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
#[inline] pub fn sub3(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
#[inline] pub fn mul3(a: V3, b: V3) -> V3 { [a[0] * b[0], a[1] * b[1], a[2] * b[2]] }
/// a * s (array times scalar)
#[inline] pub fn scale3(a: V3, s: f64) -> V3 { [a[0] * s, a[1] * s, a[2] * s] }
/// a / s (array divided by scalar: numpy divides each element, NOT a * (1/s))
#[inline] pub fn div3(a: V3, s: f64) -> V3 { [a[0] / s, a[1] / s, a[2] / s] }
#[inline] pub fn neg3(a: V3) -> V3 { [-a[0], -a[1], -a[2]] }
/// np.sum of a short float64 vector: numpy's pairwise sum (n < 8: left to right)
pub fn np_sum(a: &[f64]) -> f64 {
    pairwise(a)
}
fn pairwise(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut r = if n > 0 { a[0] } else { 0.0 };
        for x in a.iter().skip(1) { r += *x; }
        r
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for k in 0..8 { r[k] += a[i + k]; }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n { res += a[i]; i += 1; }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise(&a[..n2]) + pairwise(&a[n2..])
    }
}
/// np.mean
pub fn np_mean(a: &[f64]) -> f64 { np_sum(a) / a.len() as f64 }
/// Python's builtin sum(iterable of floats): 0 + a0 + a1 + ...
pub fn py_sum(a: &[f64]) -> f64 { let mut s = 0.0; for x in a { s += *x; } s }
/// (K,) @ (K, 3): on the Pixel numpy's own loop = sequential fma down each column
pub fn vec_mat3(m: &[f64], d: &[V3]) -> V3 {
    let mut o = [0.0; 3];
    for j in 0..3 {
        let mut s = 0.0;
        for (i, x) in m.iter().enumerate() {
            s = if i == 0 { x * d[i][j] } else { fma(*x, d[i][j], s) };
        }
        o[j] = s;
    }
    o
}
/// generic (n,) @ (n, k) row-major matrix -> (k,)  (sequential fma per column, as vec_mat3)
pub fn vec_mat(v: &[f64], m: &[f64], k: usize) -> Vec<f64> {
    let n = v.len();
    assert_eq!(m.len(), n * k, "matmul shapes");
    (0..k).map(|j| {
        let mut s = 0.0;
        for i in 0..n { s = if i == 0 { v[i] * m[j] } else { fma(v[i], m[i * k + j], s) }; }
        s
    }).collect()
}

/// np.clip(x, lo, hi) / min(max(x, lo), hi)
#[inline] pub fn clip(x: f64, lo: f64, hi: f64) -> f64 { pymin(pymax(x, lo), hi) }
/// Python max(a, b) for floats: returns a unless b > a (NaN-order like CPython)
#[inline] pub fn pymax(a: f64, b: f64) -> f64 { if b > a { b } else { a } }
/// Python min(a, b): returns a unless b < a
#[inline] pub fn pymin(a: f64, b: f64) -> f64 { if b < a { b } else { a } }
/// Python float % (result has the sign of the divisor)
pub fn pymod(x: f64, y: f64) -> f64 {
    let m = x % y; // C fmod
    if m != 0.0 {
        if (y < 0.0) != (m < 0.0) { m + y } else { m }
    } else {
        0.0f64.copysign(y)
    }
}
/// Python float // (floor division)
pub fn pyfloordiv(x: f64, y: f64) -> f64 {
    let m = x % y;
    let mut div = (x - m) / y;
    if m != 0.0 && ((y < 0.0) != (m < 0.0)) { div -= 1.0; }
    if div != 0.0 {
        let f = div.floor();
        if div - f > 0.5 { f + 1.0 } else { f }
    } else {
        0.0f64.copysign(x / y)
    }
}
/// Python int % int
#[inline] pub fn imod(a: i64, b: i64) -> i64 { ((a % b) + b) % b }
/// Python int // int
#[inline] pub fn idiv(a: i64, b: i64) -> i64 { let q = a / b; if (a % b != 0) && ((a < 0) != (b < 0)) { q - 1 } else { q } }
/// Python round(x) -> int (half to even)
#[inline] pub fn pyround(x: f64) -> i64 { x.round_ties_even() as i64 }
/// Python round(x, n) for floats (CPython: correctly rounded via the decimal string)
pub fn pyround_n(x: f64, n: i32) -> f64 {
    if !x.is_finite() { return x; }
    let s = format!("{:.*}", n.max(0) as usize, x);
    s.parse().unwrap()
}
/// math.copysign
#[inline] pub fn copysign(x: f64, y: f64) -> f64 { x.copysign(y) }
/// np.sign
#[inline] pub fn sign(x: f64) -> f64 { if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else if x.is_nan() { x } else { 0.0 } }
/// math.radians / math.degrees (CPython: x * (pi / 180) / x * (180 / pi))
#[inline] pub fn radians(x: f64) -> f64 { x * (std::f64::consts::PI / 180.0) }
#[inline] pub fn degrees(x: f64) -> f64 { x * (180.0 / std::f64::consts::PI) }

// ---- math.hypot / math.dist: CPython's vector_norm (Modules/mathmodule.c, 3.12+), exact port
#[inline] fn dl_mul(x: f64, y: f64) -> (f64, f64) { let hi = x * y; (hi, fma(x, y, -hi)) }
#[inline] fn dl_fast_sum(a: f64, b: f64) -> (f64, f64) { let hi = a + b; (hi, (a - hi) + b) }
fn vector_norm(vec: &mut [f64], max: f64, found_nan: bool) -> f64 {
    let n = vec.len();
    if max.is_infinite() { return max; }
    if found_nan { return f64::NAN; }
    if max == 0.0 || n <= 1 { return max; }
    let (_, max_e) = frexp(max);
    if max_e < -1023 {
        for v in vec.iter_mut() { *v /= f64::MIN_POSITIVE; }
        return f64::MIN_POSITIVE * vector_norm(vec, max / f64::MIN_POSITIVE, found_nan);
    }
    let scale = ldexp(1.0, -max_e);
    let (mut csum, mut frac1, mut frac2) = (1.0f64, 0.0f64, 0.0f64);
    for v in vec.iter() {
        let x = v * scale;
        let pr = dl_mul(x, x);
        let sm = dl_fast_sum(csum, pr.0);
        csum = sm.0;
        frac1 += pr.1;
        frac2 += sm.1;
    }
    let mut h = (csum - 1.0 + (frac1 + frac2)).sqrt();
    let pr = dl_mul(-h, h);
    let sm = dl_fast_sum(csum, pr.0);
    csum = sm.0;
    frac1 += pr.1;
    frac2 += sm.1;
    let x = csum - 1.0 + (frac1 + frac2);
    h += x / (2.0 * h);
    h / scale
}
pub fn frexp(x: f64) -> (f64, i32) {
    if x == 0.0 || !x.is_finite() { return (x, 0); }
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    if exp == 0 {
        let (m, e) = frexp(x * 2f64.powi(54));
        return (m, e - 54);
    }
    let e = exp - 1022;
    let m = f64::from_bits((bits & !(0x7ffu64 << 52)) | (1022u64 << 52));
    (m, e)
}
pub fn ldexp(x: f64, e: i32) -> f64 {
    // exact scaling by powers of two in steps that never overflow / underflow early
    let mut x = x;
    let mut e = e;
    while e > 1000 { x *= 2f64.powi(1000); e -= 1000; }
    while e < -1000 { x *= 2f64.powi(-1000); e += 1000; }
    x * 2f64.powi(e)
}
/// math.hypot(*coords)
pub fn hypot(c: &[f64]) -> f64 {
    let mut v: Vec<f64> = c.iter().map(|x| x.abs()).collect();
    let mut max = 0.0f64;
    let mut nan = false;
    for x in &v { nan |= x.is_nan(); if *x > max { max = *x; } }
    vector_norm(&mut v, max, nan)
}
#[inline] pub fn hypot2(x: f64, y: f64) -> f64 { hypot(&[x, y]) }
/// math.dist(p, q)
pub fn dist(p: &[f64], q: &[f64]) -> f64 {
    let d: Vec<f64> = p.iter().zip(q).map(|(a, b)| a - b).collect();
    hypot(&d)
}

#[cfg(test)]
mod t {
    use super::*;
    #[test]
    fn hyp() {
        assert_eq!(hypot2(3.0, 4.0), 5.0);
        assert_eq!(pymod(-1.0, 3.0), 2.0);
        assert_eq!(pyfloordiv(-7.0, 2.0), -4.0);
        assert_eq!(idiv(-7, 2), -4);
        assert_eq!(pyround(2.5), 2);
        assert_eq!(np_sum(&[1.0, 2.0, 3.0]), 6.0);
    }
}
