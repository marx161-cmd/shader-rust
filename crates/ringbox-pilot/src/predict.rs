//! PILOT's world table for a window: shipP is massless, so the star + moons are predicted ONCE (leapfrog, G = 1) and
//! every candidate flight is scored against the same tracks. + the ballistic ship and the thrust spline basis.
use crate::model::*;
use crate::snap::Snap;

pub struct Track {
    pub n: usize,
    pub nb: usize,
    /// sim units per step
    pub h: f64,
    /// pos[i * nb + k]
    pub pos: Vec<V3>,
    pub vel: Vec<V3>,
    pub r: Vec<f64>,
    pub m: Vec<f64>,
    pub star: usize,
    pub names: Vec<String>,
}

impl Track {
    #[inline] pub fn p(&self, i: usize, k: usize) -> V3 { self.pos[i.min(self.n) * self.nb + k] }
    #[inline] pub fn v(&self, i: usize, k: usize) -> V3 { self.vel[i.min(self.n) * self.nb + k] }
    /// gravity at x from the bodies at step i
    pub fn grav(&self, i: usize, x: V3) -> V3 {
        let mut g = [0.0; 3];
        for k in 0..self.nb {
            let d = sub(self.p(i, k), x);
            let r = norm(d).max(self.r[k]).max(1e-4);
            g = axpy(g, self.m[k] / (r * r * r), d);
        }
        g
    }
}

fn accs(x: &[V3], m: &[f64]) -> Vec<V3> {
    let nb = x.len();
    let mut a = vec![[0.0; 3]; nb];
    for i in 0..nb {
        for j in 0..nb {
            if i == j || m[j] <= 0.0 { continue; }
            let d = sub(x[j], x[i]);
            let r = norm(d).max(1e-4);
            a[i] = axpy(a[i], m[j] / (r * r * r), d);
        }
    }
    a
}

pub fn predict(s: &Snap, n: usize) -> Track {
    let nb = s.bodies.len();
    let h = s.su_per_s * DT;
    let m: Vec<f64> = s.bodies.iter().map(|b| b.m).collect();
    let mut x: Vec<V3> = s.bodies.iter().map(|b| b.x).collect();
    let mut v: Vec<V3> = s.bodies.iter().map(|b| b.v).collect();
    let mut pos = Vec::with_capacity((n + 1) * nb);
    let mut vel = Vec::with_capacity((n + 1) * nb);
    pos.extend_from_slice(&x);
    vel.extend_from_slice(&v);
    let mut a = accs(&x, &m);
    for _ in 0..n {
        for k in 0..nb { v[k] = axpy(v[k], 0.5 * h, a[k]); x[k] = axpy(x[k], h, v[k]); }
        a = accs(&x, &m);
        for k in 0..nb { v[k] = axpy(v[k], 0.5 * h, a[k]); }
        pos.extend_from_slice(&x);
        vel.extend_from_slice(&v);
    }
    Track {
        n, nb, h, pos, vel, r: s.bodies.iter().map(|b| b.r).collect(), m,
        star: s.bodies.iter().position(|b| b.star).unwrap_or(0), names: s.bodies.iter().map(|b| b.name.clone()).collect(),
    }
}

/// the ship with no thrust (the same integrator as pad_step: v += g h, x += v h)
pub fn ballistic(tr: &Track, x0: V3, v0: V3) -> (Vec<V3>, Vec<V3>) {
    let (mut x, mut v) = (x0, v0);
    let mut xs = vec![x];
    let mut vs = vec![v];
    for i in 0..tr.n {
        v = axpy(v, tr.h, tr.grav(i, x));
        x = axpy(x, tr.h, v);
        xs.push(x);
        vs.push(v);
    }
    (xs, vs)
}

/// uniform cubic B-spline over [0, H]: K control points (centres (j - 1) H / (K - 3)); per step the basis value and the
/// displacement / velocity it causes (the pad_step integrator, linear in the control points).
pub struct Basis {
    pub k: usize,
    pub n: usize,
    pub b: Vec<f64>,
    pub gx: Vec<f64>,
    pub gv: Vec<f64>,
}

fn cubic(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 { (4.0 - 6.0 * x * x + 3.0 * x * x * x) / 6.0 } else if x < 2.0 { (2.0 - x).powi(3) / 6.0 } else { 0.0 }
}

impl Basis {
    pub fn new(k: usize, n: usize, h: f64) -> Basis {
        let span = n as f64 / (k as f64 - 3.0);
        let mut b = vec![0.0; (n + 1) * k];
        let mut gx = vec![0.0; (n + 1) * k];
        let mut gv = vec![0.0; (n + 1) * k];
        for j in 0..k {
            let c = (j as f64 - 1.0) * span;
            let (mut x, mut v) = (0.0, 0.0);
            for i in 0..=n {
                let bi = cubic((i as f64 - c) / span);
                b[i * k + j] = bi;
                gx[i * k + j] = x;
                gv[i * k + j] = v;
                v += bi * h;
                x += v * h;
            }
        }
        Basis { k, n, b, gx, gv }
    }
    #[inline] pub fn eval(&self, tab: &[f64], i: usize, c: &[V3]) -> V3 {
        let row = &tab[i.min(self.n) * self.k..(i.min(self.n) + 1) * self.k];
        let mut o = [0.0; 3];
        for j in 0..self.k { o = axpy(o, row[j], c[j]); }
        o
    }
}
