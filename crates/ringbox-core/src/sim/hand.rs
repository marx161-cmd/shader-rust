//! _lib/hand.py -- THE HAND: boop / reset events from api.inputs, the boop as a world ray, the nearest body it touches.
#![allow(unused_imports, unused_variables, unused_mut, unreachable_code)]
use crate::rb::{Api, Rb};
use crate::value::{V, V3};
use crate::consts::*;
use crate::np;
use crate::pyfmt;
use crate::{dict, list, tup};

/// np.asarray(x, dtype=float64).reshape(-1): every number of an array / list / tuple of numbers or of 3-vectors
fn hand_flat(x: &V) -> Vec<f64> {
    match x {
        V::A(_) => x.fvec(),
        V::L(_) | V::T(_) | V::Q(_) => {
            let mut out = Vec::new();
            for e in x.iter_vec() {
                out.extend(hand_flat(&e));
            }
            out
        }
        _ => vec![x.f()],
    }
}

impl Rb {
    /// `def events(api, s, key="_hand_seen"):`  (reference line 15)
    pub fn hand_events(&mut self, api: &mut dyn Api, s: &V, key: &V) -> V {
        // inp = getattr(api, "inputs", None) or {}
        let inp = if self.inputs.truthy() { self.inputs.clone() } else { V::new_dict() };
        let seen = s.g(key.clone());
        let cur0 = inp.get_or("boop", 0i64).i();
        let cur1 = inp.get_or("reset", 0i64).i();
        s.set(key.clone(), tup![cur0, cur1]);
        if seen.is_none() {
            return V::list(vec![]);
        }
        let out = V::list(vec![]);
        if V::I(cur1) != seen.at(1) {
            out.push(tup!["reset", V::None]);
        }
        if V::I(cur0) != seen.at(0) {
            let xy = inp.get_or("boop_xy", tup![0.0, 0.0]);
            out.push(tup!["boop", V::tuple(xy.iter_vec())]);
        }
        out
    }

    /// `def canvas(api):`  (reference line 30)
    pub fn hand_canvas(&mut self, api: &mut dyn Api) -> V {
        let inp = if self.inputs.truthy() { self.inputs.clone() } else { V::new_dict() };
        V::tuple(inp.get_or("canvas", tup![2410.0, 2410.0]).iter_vec())
    }

    /// `def ray(px, py, canvas_wh, ro, fw, rt, up, fov):`  (reference line 35)
    /// Canvas px -> world ray, for the usual camera: uv = (frag - res/2) / min(res) * 2 * fov,
    /// rd = normalize(fw + uv.x rt + uv.y up).
    pub fn hand_ray(&mut self, px: &V, py: &V, canvas_wh: &V, ro: &V, fw: &V, rt: &V, up: &V, fov: &V) -> V {
        let w = canvas_wh.at(0).f();
        let h = canvas_wh.at(1).f();
        let m = np::pymin(w, h);
        let fov = fov.f();
        let ux = (px.f() - 0.5 * w) / m * 2.0 * fov;
        let uy = (py.f() - 0.5 * h) / m * 2.0 * fov;
        let rd = np::add3(np::add3(fw.v3(), np::scale3(rt.v3(), ux)), np::scale3(up.v3(), uy));
        let n = np::norm3(rd);
        tup![V::from(ro.v3()), V::from(np::div3(rd, n))]
    }

    /// `def pick(ro, rd, centres, radii, slack=0.0):`  (reference line 46)
    /// Index + distance of the nearest sphere (centre, radius + slack) the ray touches, or (None, inf).
    pub fn hand_pick(&mut self, ro: &V, rd: &V, centres: &V, radii: &V, slack: &V) -> V {
        let c = hand_flat(centres);
        assert!(c.len() % 3 == 0, "cannot reshape array of size {} into shape (-1,3)", c.len());
        let slack = slack.f();
        let r: Vec<f64> = hand_flat(radii).iter().map(|x| x + slack).collect();
        let n = c.len() / 3;
        let ro = ro.v3();
        let rd = rd.v3();
        let mut t = vec![f64::INFINITY; n];
        for i in 0..n {
            let ci = [c[3 * i], c[3 * i + 1], c[3 * i + 2]];
            let oc = np::sub3(ro, ci);
            let b = np::dot3(oc, rd);
            let q = (oc[0] * oc[0] + oc[1] * oc[1]) + oc[2] * oc[2] - r[i] * r[i];
            let disc = b * b - q;
            let ti = if disc >= 0.0 { -b - np::pymax(disc, 0.0).sqrt() } else { f64::INFINITY };
            t[i] = if ti > 0.0 { ti } else { f64::INFINITY };
        }
        if !t.iter().any(|x| x.is_finite()) {
            return tup![V::None, f64::INFINITY];
        }
        // np.argmin: the first minimum
        let mut bi = 0usize;
        for i in 1..n {
            if t[i] < t[bi] {
                bi = i;
            }
        }
        tup![V::I(bi as i64), t[bi]]
    }
}
