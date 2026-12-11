//! _lib/kepler.py -- two-body orbit maths (universal-variable propagation, Lambert), exact operation order.
#![allow(unused_imports, unused_variables, unused_mut, unreachable_code)]
use crate::rb::{Api, Rb};
use crate::value::{V, V3};
use crate::consts::*;
use crate::np;
use crate::pyfmt;
use crate::{dict, list, tup};
use std::f64::consts::PI;

fn kp_c(z: f64) -> f64 {
    if z > 1e-8 {
        let s = z.sqrt();
        return (1.0 - s.cos()) / z;
    }
    if z < -1e-8 {
        let s = (-z).sqrt();
        return (s.cosh() - 1.0) / -z;
    }
    0.5 - z / 24.0
}

fn kp_s(z: f64) -> f64 {
    if z > 1e-8 {
        let s = z.sqrt();
        return (s - s.sin()) / s.powf(3.0);
    }
    if z < -1e-8 {
        let s = (-z).sqrt();
        return (s.sinh() - s) / s.powf(3.0);
    }
    1.0 / 6.0 - z / 120.0
}

/// propagate(r0, v0, dt, mu) on typed values
pub(crate) fn kp_propagate(r0: V3, v0: V3, dt: f64, mu: f64) -> (V3, V3) {
    let rn = np::norm3(r0);
    let vn = np::norm3(v0);
    let vr = np::dot3(r0, v0) / rn;
    let alpha = 2.0 / rn - vn * vn / mu;
    let sm = mu.sqrt();
    let mut x = if alpha.abs() > 1e-9 { sm * alpha.abs() * dt } else { sm * dt / rn };
    for _ in 0..60 {
        let z = alpha * x * x;
        let (c, s) = (kp_c(z), kp_s(z));
        let f = rn * vr / sm * x * x * c + (1.0 - alpha * rn) * x.powf(3.0) * s + rn * x - sm * dt;
        let df = rn * vr / sm * x * (1.0 - alpha * x * x * s) + (1.0 - alpha * rn) * x * x * c + rn;
        let step = f / df;
        x -= step;
        if step.abs() < 1e-11 {
            break;
        }
    }
    let z = alpha * x * x;
    let (c, s) = (kp_c(z), kp_s(z));
    let f = 1.0 - x * x / rn * c;
    let g = dt - x.powf(3.0) * s / sm;
    let r = np::add3(np::scale3(r0, f), np::scale3(v0, g));
    let r1 = np::norm3(r);
    let fd = sm / (r1 * rn) * (alpha * x.powf(3.0) * s - x);
    let gd = 1.0 - x * x / r1 * c;
    (r, np::add3(np::scale3(r0, fd), np::scale3(v0, gd)))
}

/// lambert(r1, r2, tof, mu, retro) on typed values
pub(crate) fn kp_lambert(r1: V3, r2: V3, tof: f64, mu: f64, retro: bool) -> Option<(V3, V3)> {
    let a1 = np::norm3(r1);
    let a2 = np::norm3(r2);
    let cth = np::pymax(-1.0, np::pymin(1.0, np::dot3(r1, r2) / (a1 * a2)));
    let mut th = cth.acos();
    let cz = r1[0] * r2[1] - r1[1] * r2[0];
    if (!retro && cz < 0.0) || (retro && cz >= 0.0) {
        th = 2.0 * PI - th;
    }
    if (1.0 - th.cos()).abs() < 1e-9 || th.sin().abs() < 1e-6 {
        return None; // 0 / 180 deg: the plane is undefined
    }
    let A = th.sin() * (a1 * a2 / (1.0 - th.cos())).sqrt();
    let sm = mu.sqrt();
    let y = |z: f64| -> f64 {
        let c = kp_c(z);
        a1 + a2 + A * (z * kp_s(z) - 1.0) / c.sqrt()
    };
    let F = |z: f64| -> Option<f64> {
        let yy = y(z);
        if yy < 0.0 {
            return None;
        }
        let (c, s) = (kp_c(z), kp_s(z));
        Some((yy / c).powf(1.5) * s + A * yy.sqrt() - sm * tof)
    };
    let mut z = -4.0 * PI.powf(2.0) + 1e-3;
    let zmax = 4.0 * PI.powf(2.0) - 1e-3;
    let mut lo: Option<f64> = None;
    // np.linspace(z, zmax, 400): start + i * ((stop - start) / 399), the last one = stop exactly
    let start = z;
    let step = (zmax - start) / 399.0;
    for i in 0..400 {
        let zz = if i == 399 { zmax } else { i as f64 * step + start };
        let f = match F(zz) {
            None => continue,
            Some(f) => f,
        };
        if f >= 0.0 {
            lo = Some(zz);
            break;
        }
        z = zz;
    }
    let lo = lo?;
    let (mut a, mut b) = (z, lo);
    let _fa = F(a);
    for _ in 0..80 {
        let m = 0.5 * (a + b);
        let fm = F(m);
        if fm.is_none() || fm.unwrap() < 0.0 {
            a = m;
        } else {
            b = m;
        }
        if b - a < 1e-10 {
            break;
        }
    }
    let z = b;
    let yy = y(z);
    let f = 1.0 - yy / a1;
    let g = A * (yy / mu).sqrt();
    let gd = 1.0 - yy / a2;
    if g.abs() < 1e-12 {
        return None;
    }
    Some((np::div3(np::sub3(r2, np::scale3(r1, f)), g), np::div3(np::sub3(np::scale3(r2, gd), r1), g)))
}

pub(crate) fn kp_periapsis(r: V3, v: V3, mu: f64) -> f64 {
    let h = np::cross3(r, v);
    let hn2 = np::dot3(h, h);
    let e = np::sub3(np::div3(np::cross3(v, h), mu), np::div3(r, np::norm3(r)));
    hn2 / mu / (1.0 + np::norm3(e))
}

/// elements(r, v, mu) -> Some((a, e, E, n)) for bound orbits
pub(crate) fn kp_elements(r: V3, v: V3, mu: f64) -> Option<(f64, f64, f64, f64)> {
    let rn = np::norm3(r);
    let en = 0.5 * np::dot3(v, v) - mu / rn;
    if en >= 0.0 {
        return None;
    }
    let a = -mu / (2.0 * en);
    let evec = np::sub3(np::div3(np::cross3(v, np::cross3(r, v)), mu), np::div3(r, rn));
    let e = np::norm3(evec);
    if e < 1e-9 {
        return Some((a, 0.0, 0.0, (mu / a.powf(3.0)).sqrt()));
    }
    let cE = np::pymax(-1.0, np::pymin(1.0, (1.0 - rn / a) / e));
    let mut E = cE.acos();
    if np::dot3(r, v) < 0.0 {
        E = 2.0 * PI - E; // falling in: second half of the orbit
    }
    Some((a, e, E, (mu / a.powf(3.0)).sqrt()))
}

pub(crate) fn kp_crossing_times(r: V3, v: V3, mu: f64, R: f64, horizon: f64) -> Vec<f64> {
    let el = kp_elements(r, v, mu);
    let (a, e, E0, n) = match el {
        None => return vec![],
        Some(el) if el.1 < 1e-9 => return vec![],
        Some(el) => el,
    };
    let cE = (1.0 - R / a) / e;
    if cE.abs() > 1.0 {
        return vec![];
    }
    let M0 = E0 - e * E0.sin();
    let P = 2.0 * PI / n;
    let mut out = Vec::new();
    for E in [cE.acos(), 2.0 * PI - cE.acos()] {
        let mut t = np::pymod(((E - e * E.sin()) - M0) / n, P);
        while t <= horizon {
            out.push(t);
            t += P;
        }
    }
    out.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    out
}

impl Rb {
    /// `def stumpff_c(z):`  (reference line 9)
    pub fn kepler_stumpff_c(&mut self, z: &V) -> V {
        V::F(kp_c(z.f()))
    }

    /// `def stumpff_s(z):`  (reference line 19)
    pub fn kepler_stumpff_s(&mut self, z: &V) -> V {
        V::F(kp_s(z.f()))
    }

    /// `def propagate(r0, v0, dt, mu):`  (reference line 29)
    /// Where a body on its current (osculating) orbit is after dt -> (r, v). Exact for two bodies.
    pub fn kepler_propagate(&mut self, r0: &V, v0: &V, dt: &V, mu: &V) -> V {
        let (r, v) = kp_propagate(r0.v3(), v0.v3(), dt.f(), mu.f());
        tup![V::from(r), V::from(v)]
    }

    /// `def lambert(r1, r2, tof, mu, retro=False):`  (reference line 57)
    /// Lambert's problem (single revolution): the velocity at r1 (and the arrival velocity at r2) of the orbit that
    /// goes from r1 to r2 in time tof, around +z (retro=False) or backwards (retro=True). None if it does not solve.
    pub fn kepler_lambert(&mut self, r1: &V, r2: &V, tof: &V, mu: &V, retro: &V) -> V {
        match kp_lambert(r1.v3(), r2.v3(), tof.f(), mu.f(), retro.truthy()) {
            None => V::None,
            Some((v1, v2)) => tup![V::from(v1), V::from(v2)],
        }
    }

    /// `def periapsis(r, v, mu):`  (reference line 117)
    /// Closest distance to the star of the orbit through (r, v).
    pub fn kepler_periapsis(&mut self, r: &V, v: &V, mu: &V) -> V {
        V::F(kp_periapsis(r.v3(), v.v3(), mu.f()))
    }

    /// `def min_r_on_arc(r1, v1, r2, v2, mu):`  (reference line 126)
    /// Closest approach to the star between (r1, v1) and (r2, v2) on one conic: the periapsis if it is passed
    /// on the way (falling at the start, rising at the end), else the nearer end.
    pub fn kepler_min_r_on_arc(&mut self, r1: &V, v1: &V, r2: &V, v2: &V, mu: &V) -> V {
        let (r1, v1, r2, v2) = (r1.v3(), v1.v3(), r2.v3(), v2.v3());
        if np::dot3(r1, v1) < 0.0 && np::dot3(r2, v2) > 0.0 {
            return V::F(kp_periapsis(r1, v1, mu.f()));
        }
        V::F(np::pymin(np::norm3(r1), np::norm3(r2)))
    }

    /// `def elements(r, v, mu):`  (reference line 134)
    /// -> (a, e, E, n): semi-major axis, eccentricity, eccentric anomaly now, mean motion (bound orbits only).
    pub fn kepler_elements(&mut self, r: &V, v: &V, mu: &V) -> V {
        match kp_elements(r.v3(), v.v3(), mu.f()) {
            None => V::None,
            Some((a, e, E, n)) => tup![a, e, E, n],
        }
    }

    /// `def crossing_times(r, v, mu, R, horizon):`  (reference line 153)
    /// When (from now, within horizon) the orbit through (r, v) is at distance R from the star. Kepler's equation.
    pub fn kepler_crossing_times(&mut self, r: &V, v: &V, mu: &V, R: &V, horizon: &V) -> V {
        V::list(kp_crossing_times(r.v3(), v.v3(), mu.f(), R.f(), horizon.f()).into_iter().map(V::F).collect())
    }
}

#[cfg(test)]
mod kp_tests {
    use super::*;
    #[test]
    fn vs_python() {
        let (r, v) = kp_propagate([1.3, 0.2, 0.01], [0.1, 0.85, 0.02], 3.7, 1.0);
        assert_eq!(r, [-0.45313627608267715, 1.459787909291234, 0.03175629906904037]);
        assert_eq!(v, [-0.6397700572758483, -0.3333906677438301, -0.01033523682150882]);
        let (a, b) = kp_lambert([1.3, 0.2, 0.0], [-0.5, 1.9, 0.05], 4.1, 1.0, false).unwrap();
        assert_eq!(a, [0.11513923771281705, 0.9193680931722817, 0.02280448781286776]);
        assert_eq!(b, [-0.5800053791485337, -0.14028090639837779, -0.0012911303986028095]);
        let c = kp_crossing_times([1.3, 0.2, 0.01], [0.1, 0.85, 0.02], 1.0, 1.5, 40.0);
        assert_eq!(c[0], 0.9650622416622374);
        assert_eq!(c[9], 39.86229088451461);
    }
}
