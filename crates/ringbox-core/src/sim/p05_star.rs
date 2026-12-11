#![allow(unused_imports, unused_variables, unused_mut, unreachable_code)]
use crate::rb::{Api, Rb};
use crate::value::{V, V3};
use crate::consts::*;
use crate::np;
use crate::np::{add3, cross3, div3, dot3, neg3, norm3, scale3, sub3};
use crate::pyfmt;
use crate::{dict, list, tup};
use std::f64::consts::PI;

// ------------------------------------------------------------------------------------------------ private helpers

/// `x or {}` for a dict-valued .get()
#[inline]
fn p05_or_dict(v: V) -> V { if v.truthy() { v } else { V::new_dict() } }
/// `v in ("a", "b", ...)` for a str-or-anything V
#[inline]
fn p05_in(v: &V, xs: &[&str]) -> bool { matches!(v, V::S(s) if xs.contains(&&**s)) }
/// math.sqrt (ValueError on a negative argument, like Python)
#[inline]
fn p05_sqrt(x: f64) -> f64 {
    if x < 0.0 { panic!("ValueError: math domain error (sqrt of {x})"); }
    x.sqrt()
}
/// math.exp (OverflowError like Python)
#[inline]
fn p05_exp(x: f64) -> f64 {
    let y = x.exp();
    if y.is_infinite() && x.is_finite() { panic!("OverflowError: math range error"); }
    y
}
/// float ** float (OverflowError like Python)
#[inline]
fn p05_pow(x: f64, y: f64) -> f64 {
    let z = x.powf(y);
    if z.is_infinite() && x.is_finite() && y.is_finite() { panic!("OverflowError: (34, 'Numerical result out of range')"); }
    z
}
/// max(-1.0, min(1.0, c))  (Python argument order: NaN -> 1.0)
#[inline]
fn p05_clamp1(c: f64) -> f64 { np::pymax(-1.0, np::pymin(1.0, c)) }
/// np.linspace(start, stop, num, endpoint)
fn p05_linspace(start: f64, stop: f64, num: usize, endpoint: bool) -> Vec<f64> {
    let div = (if endpoint { num - 1 } else { num }) as f64;
    let delta = stop - start;
    let step = delta / div;
    let mut y: Vec<f64> = (0..num).map(|k| k as f64).collect();
    if step == 0.0 {
        for k in y.iter_mut() { *k = *k / div * delta; }
    } else {
        for k in y.iter_mut() { *k *= step; }
    }
    for k in y.iter_mut() { *k += start; }
    if endpoint && num > 1 { y[num - 1] = stop; }
    y
}
/// np.argmin (the first NaN wins, else the first minimum)
fn p05_argmin(xs: &[f64]) -> usize {
    let mut best = 0;
    for (i, x) in xs.iter().enumerate() {
        if x.is_nan() { return i; }
        if *x < xs[best] { best = i; }
    }
    best
}
/// w["log"].append(s)
#[inline]
fn p05_log(w: &V, s: String) { w.gk("log").push(V::from(s)); }
/// dict.setdefault(k, {}) without building the default when the key is there
#[inline]
fn p05_setdefault_dict(d: &V, k: &str) -> V { if d.has(k) { d.g(k) } else { d.setdefault(k, V::new_dict()) } }
/// float(_cross(r, v)[2])
#[inline]
fn p05_lz(r: V3, v: V3) -> f64 { r[0] * v[1] - r[1] * v[0] }
/// star.get(k, 0) + 1 keeping Python's int / float
fn p05_add1(x: V) -> V { match x { V::I(i) => V::I(i + 1), V::B(b) => V::I(b as i64 + 1), o => V::F(o.f() + 1.0) } }
/// a tuple of floats (DUAL_BURN_PHI / DUAL_KEEP_PHI are Python tuples)
fn p05_ftuple(xs: &[f64]) -> V { V::tuple(xs.iter().map(|x| V::F(*x)).collect()) }
/// w["team"].update(target=None, mode=None, cls=None, dir=None, J=0.0, dm=0.0, prevS={})
fn p05_team_clear(w: &V) {
    w.gk("team").upd(&[("target", V::None), ("mode", V::None), ("cls", V::None), ("dir", V::None),
        ("J", V::F(0.0)), ("dm", V::F(0.0)), ("prevS", V::new_dict())]);
}
/// w["team"].update(target="C", mode=mode, cls=cls, dir=None, t0=t, J=0.0, dm=0.0, prevS={})
fn p05_team_on(w: &V, mode: &str, cls: &str, t: f64) {
    w.gk("team").upd(&[("target", V::s("C")), ("mode", V::s(mode)), ("cls", V::s(cls)), ("dir", V::None),
        ("t0", V::F(t)), ("J", V::F(0.0)), ("dm", V::F(0.0)), ("prevS", V::new_dict())]);
}

/// The planned fix's closed-over state (_planned_fix's locals the nested functions read).
struct P05Pf {
    p: V,
    T: V,
    pm: f64,
    r: V3,
    u: V3,
    mu: f64,
    rn: f64,
    R: f64,
    sense: f64,
    period: f64,
    F2: f64,
    zh: V3,
    g: V,
    tm: V,
    done: f64,
}
#[derive(Clone, Copy)]
enum P05Rule { NeedAt, OneBurn }

impl Rb {
    /// _pp(w, nm)
    #[inline]
    fn p05_pp(&self, w: &V, nm: &V) -> V { self.part(w, self.id_index(w, nm)) }
    #[inline]
    fn p05_pps(&self, w: &V, nm: &str) -> V { self.p05_pp(w, &V::s(nm)) }
    /// nm in w["ids"]
    #[inline]
    fn p05_alive(&self, w: &V, nm: &V) -> bool { w.gk("ids").contains(nm) }
    /// _rel(w, nm), typed
    fn p05_rel(&self, w: &V, nm: &V) -> (V3, V3) {
        let st = self.part(w, 0).pt();
        let p = self.p05_pp(w, nm).pt();
        (sub3(p.xyz(), st.xyz()), sub3(p.vxyz(), st.vxyz()))
    }
    /// _is_retro(w, m_self), typed (any() has no side effects: the set's order does not matter)
    fn p05_is_retro(&self, w: &V, m_self: f64) -> bool {
        let r = w.g("retro");
        if !r.truthy() { return false; }
        let names: Vec<V> = if r.is_str() { vec![r] } else { r.iter_vec() };
        let ids = w.gk("ids");
        for nm in names.iter() {
            if ids.contains(nm) && (self.p05_pp(w, nm).pt().m - m_self).abs() < 1e-12 { return true; }
        }
        false
    }
    /// orbit_err's body with the star / sense / plane looked up once (they depend on w and m_self only)
    #[inline]
    fn p05_oe(xs: V3, vs: V3, st_m: f64, sign: f64, n_pl: Option<V3>, x: V3, v: V3, m_self: f64, a_home: f64) -> f64 {
        let mu = st_m + m_self;
        let r = sub3(x, xs);
        let u = sub3(v, vs);
        let rn = np::pymax(norm3(r), 1e-9);
        let inv_a = 2.0 / rn - dot3(u, u) / mu;
        let term_a = 0.5 * (1.0 - inv_a * a_home);
        let hv = cross3(r, u);
        let hn = np::pymax(norm3(hv), 1e-12);
        let ev = sub3(div3(cross3(u, hv), mu), div3(r, rn));
        let term_e = 0.5 * norm3(ev);
        let c = match n_pl { None => sign * hv[2], Some(n) => dot3(hv, n) };
        let term_i = p05_sqrt(np::pymax(0.0, 2.0 * (1.0 - c / hn)));
        p05_sqrt(mu / a_home) * p05_sqrt(term_a * term_a + term_e * term_e + term_i * term_i)
    }
    /// (xs, vs, st.m, sign, n_pl) for orbit_err
    fn p05_oe_ctx(&mut self, w: &V, m_self: f64) -> (V3, V3, f64, f64, Option<V3>) {
        let st = self.part(w, 0).pt();
        let sign = if self.p05_is_retro(w, m_self) { -1.0 } else { 1.0 };
        let n = self._plane_n_mass(w, &V::F(m_self));
        let n_pl = if n.is_none() { None } else { Some(n.v3()) };
        (st.xyz(), st.vxyz(), st.m, sign, n_pl)
    }
    fn p05_orbit_err(&mut self, w: &V, x: V3, v: V3, m: f64, a_home: f64) -> f64 {
        let (xs, vs, sm, sign, n_pl) = self.p05_oe_ctx(w, m);
        Self::p05_oe(xs, vs, sm, sign, n_pl, x, v, m, a_home)
    }
    /// _err_grad, typed
    fn p05_err_grad(&mut self, w: &V, x: V3, v: V3, m: f64, ah: f64) -> (f64, V3) {
        let (xs, vs, sm, sign, n_pl) = self.p05_oe_ctx(w, m);
        let D = Self::p05_oe(xs, vs, sm, sign, n_pl, x, v, m, ah);
        let mut g = [0.0; 3];
        let eps = 1e-5;
        for k in 0..3 {
            let mut dvk = [0.0; 3];
            dvk[k] = eps;
            g[k] = (Self::p05_oe(xs, vs, sm, sign, n_pl, x, add3(v, dvk), m, ah)
                - Self::p05_oe(xs, vs, sm, sign, n_pl, x, sub3(v, dvk), m, ah)) / (2.0 * eps);
        }
        (D, g)
    }
    fn p05_moon_dv(&mut self, w: &V, nm: &V) -> V3 {
        let p = self.p05_pp(w, nm).pt();
        let (x, v) = (p.xyz(), p.vxyz());
        let ah = self.target_a(w, nm).f();
        let (D, g) = self.p05_err_grad(w, x, v, p.m, ah);
        let gn = norm3(g);
        if gn > 0.0 { scale3(div3(neg3(g), gn), D) } else { [0.0; 3] }
    }

    /// _star_kin typed: (p view, st view, r, v, rn, vc, th, Lz) + st.m
    fn p05_star_kin(&self, w: &V, nm: &V) -> (V, V, V3, V3, f64, f64, V3, f64, f64) {
        let p = self.p05_pp(w, nm);
        let stv = self.part(w, 0);
        let (pp, st) = (p.pt(), stv.pt());
        let r = sub3(pp.xyz(), st.xyz());
        let v = sub3(pp.vxyz(), st.vxyz());
        let rn = np::pymax(norm3(r), 1e-9);
        let mut th = [-r[1], r[0], 0.0];
        th = div3(th, np::pymax(norm3(th), 1e-9));
        (p, stv, r, v, rn, p05_sqrt(st.m / rn), th, p05_lz(r, v), st.m)
    }

    /// _star_target typed
    fn p05_star_target(&mut self, w: &V, phase: &str, r: V3, v: V3, rn: f64, vc: f64, th: V3, base: bool) -> V3 {
        let star = p05_or_dict(w.g("star"));
        let sense = star.get_or("sense", -1.0).f();
        if phase == "brake" {
            let f = (if base { self.knob_base(&V::s("STAR_F")).f() } else { self.STAR_F }) * vc;
            return add3(scale3(th, -sense * f * STAR_TILT.cos()),
                [0.0, 0.0, f * STAR_TILT.sin() * star.get_or("tz", 1.0).f()]);
        }
        let a_hold = if sense < 0.0 {
            let a = star.g("a_hold");
            if a.truthy() { a.f() } else { STAR_HOLD_A }
        } else {
            w.gk("home").get_or("C", 2.55).f()
        };
        let vt = p05_sqrt(np::pymax(2.0 / rn - 1.0 / a_hold, 0.0));
        let n_plv = self._plane_n(w, &star.get_or("moon", "C"));
        if n_plv.is_some() {
            let n_pl = n_plv.v3();
            let mut t = scale3(self._plane_tangent(&n_plv, &V::from(r)).v3(), vt);
            let vn_ = norm3(v);
            if p05_in(&star.g("stage"), &["swing", "unswing"]) && vn_ > 1e-6 {
                let cosang = dot3(v, t) / (vn_ * norm3(t) + 1e-12);
                let ang = p05_clamp1(cosang).acos();
                if ang > POLAR_SWING_MIN {
                    let mut k = cross3(v, t);
                    if norm3(k) < 1e-9 * vn_ {
                        k = cross3(v, r);
                    }
                    k = div3(k, np::pymax(norm3(k), 1e-12));
                    let th_ = np::pymin(ang, POLAR_SWING_STEP);
                    let rot = self._rot(&V::from(v), &V::from(k), &V::F(th_)).v3();
                    return div3(rot, th_.cos());
                }
            } else if star.g("dual").truthy() && star.g("xfer").is_some() {
                let rh = div3(r, np::pymax(rn, 1e-9));
                t = add3(t, scale3(rh, dot3(v, rh)));
            }
            t = sub3(t, scale3(n_pl, dot3(r, n_pl) / POLAR_PLANE_TAU));
            return t;
        }
        let mut t = scale3(th, sense * vt);
        if np::hypot2(r[0], r[1]) < STAR_FLAT_R {
            t[2] = v[2];
        }
        if star.g("dual").truthy() && star.g("xfer").is_some() {
            let rh = div3(r, np::pymax(rn, 1e-9));
            t = add3(t, scale3(rh, dot3(v, rh)));
        }
        t
    }

    /// _star_need typed: (err, unit or zeros)
    fn p05_star_need(&mut self, w: &V, base: bool) -> (V3, V3) {
        let star = p05_or_dict(w.g("star"));
        let (_p, _st, r, v, rn, vc, th, _, _) = self.p05_star_kin(w, &star.get_or("moon", "C"));
        let phase = star.get_or("phase", "brake");
        let ph: &str = if phase.is_str() { phase.as_str() } else { "" };
        let target = self.p05_star_target(w, ph, r, v, rn, vc, th, base);
        let err = sub3(target, v);
        let n = norm3(err);
        (err, if n > 1e-9 { div3(err, n) } else { [0.0; 3] })
    }

    /// _dual_goto typed
    fn p05_dual_goto(&mut self, w: &V, star: &V, lane: f64) {
        let (r, _) = self.p05_rel(w, &V::s("C"));
        let rn = norm3(r);
        star.set("xfer", V::F(lane));
        star.set("t_xfer", V::F(self.sim_t(w)));
        star.set("a_hold", V::F(0.5 * (rn + lane)));
    }

    /// _t_to_f typed
    fn p05_t_to_f(a: f64, e: f64, f0: f64, f1: f64, mu: f64) -> f64 {
        let M = |f: f64| -> f64 {
            let E = 2.0 * (p05_sqrt(1.0 - e) * (f / 2.0).sin()).atan2(p05_sqrt(1.0 + e) * (f / 2.0).cos());
            E - e * E.sin()
        };
        let n = p05_sqrt(mu / p05_pow(a, 3.0));
        np::pymod(M(f1) - M(f0), 2.0 * PI) / n
    }

    /// _f_now typed: (f, ev or None)
    fn p05_f_now(r: V3, u: V3, mu: f64) -> (f64, Option<V3>) {
        let rn = norm3(r);
        let hv = cross3(r, u);
        let ev = sub3(div3(cross3(u, hv), mu), div3(r, rn));
        let e = norm3(ev);
        if e < 1e-6 {
            return (0.0, None);
        }
        let c = p05_clamp1(dot3(ev, r) / (e * rn));
        let f = c.acos();
        (if dot3(r, u) >= 0.0 { f } else { 2.0 * PI - f }, Some(ev))
    }

    /// _ql_elements typed
    fn p05_ql_elements(r: V3, u: V3, mu: f64, sense: f64) -> [f64; 9] {
        let rn = norm3(r);
        let hv = cross3(r, u);
        let hn = norm3(hv);
        let a = 1.0 / (2.0 / rn - dot3(u, u) / mu);
        let ev = sub3(div3(cross3(u, hv), mu), div3(r, rn));
        let e = norm3(ev);
        let i = p05_clamp1(sense * hv[2] / hn).acos();
        let nv = cross3(scale3([0.0, 0.0, 1.0], sense), hv);
        let nn = norm3(nv);
        let hh = div3(hv, hn);
        let refv = if nn > 1e-12 { div3(nv, nn) } else { [1.0, 0.0, 0.0] };
        let rr = div3(r, rn);
        let u_lat = dot3(cross3(refv, rr), hh).atan2(dot3(refv, rr));
        let (th, om);
        if e > 1e-9 {
            let ee = div3(ev, e);
            th = dot3(cross3(ee, rr), hh).atan2(dot3(ee, rr));
            om = dot3(cross3(refv, ee), hh).atan2(dot3(refv, ee));
        } else {
            th = u_lat;
            om = 0.0;
        }
        [a, e, i, th, u_lat, om, hn, hn * hn / mu, rn]
    }

    /// _ql_Q typed
    fn p05_ql_Q(a: f64, e: f64, i: f64, om: f64, aT: f64, mu: f64, f: f64, rpmin: f64) -> f64 {
        let e = np::pymax(e, 1e-6);
        let p = a * (1.0 - e * e);
        let h = p05_sqrt(np::pymax(a * mu * (1.0 - e * e), 1e-30));
        let adot = 2.0 * f * p05_sqrt(p05_pow(a, 3.0) * (1.0 + e) / (mu * (1.0 - e)));
        let edot = 2.0 * p * f / h;
        let idot = p * f / (h * (p05_sqrt(np::pymax(1.0 - e * e * p05_pow(om.sin(), 2.0), 1e-12)) - e * om.cos().abs()));
        let sa = p05_pow(1.0 + p05_pow((a - aT) / (QL_M * aT), QL_N), 1.0 / QL_R);
        let P = p05_exp(QL_K * (1.0 - a * (1.0 - e) / rpmin));
        (1.0 + QL_WP * P) * (QL_W[0] * sa * p05_pow((a - aT) / adot, 2.0) + QL_W[1] * p05_pow(e / edot, 2.0)
            + QL_W[2] * p05_pow(i / idot, 2.0))
    }

    /// _ql_D typed
    fn p05_ql_D(a: f64, e: f64, i: f64, th: f64, u_lat: f64, om: f64, h: f64, p: f64, aT: f64, mu: f64, f: f64,
                rpmin: f64) -> V3 {
        let oe = [a, e, i];
        let mut g = [0.0; 3];
        for k in 0..3 {
            let d = 1e-6 * np::pymax(oe[k].abs(), 1e-3);
            let (mut up, mut dn) = (oe, oe);
            up[k] += d;
            dn[k] -= d;
            g[k] = (Self::p05_ql_Q(up[0], up[1], up[2], om, aT, mu, f, rpmin)
                - Self::p05_ql_Q(dn[0], dn[1], dn[2], om, aT, mu, f, rpmin)) / (2.0 * d);
        }
        let r = p / (1.0 + e * th.cos());
        let (st, ct) = (th.sin(), th.cos());
        let psi = [2.0 * a * a / h * e * st, 2.0 * a * a / h * p / r, 0.0,
                   p / h * st, ((p + r) * ct + r * e) / h, 0.0,
                   0.0, 0.0, r * u_lat.cos() / h];
        let o = np::vec_mat(&g, &psi, 3);
        [o[0], o[1], o[2]]
    }

    /// _trim_param typed: (rel, aim)
    fn p05_trim_param(&mut self, w: &V, T: &V, i: i64, phis: &V) -> (V3, V3) {
        let pT = self.p05_pp(w, T);
        let xT = pT.xyz();
        let r = sub3(xT, self.part(w, 0).xyz());
        let n_plv = self._plane_n(w, T);
        let Nh = if n_plv.is_none() { [0.0, 0.0, 1.0] } else { n_plv.v3() };
        let mut Rh = if n_plv.is_none() { [r[0], r[1], 0.0] } else { sub3(r, scale3(Nh, dot3(r, Nh))) };
        Rh = div3(Rh, np::pymax(norm3(Rh), 1e-12));
        let Ah = cross3(Nh, Rh);
        let tp = TRIM_P();
        let phl = if phis.truthy() { phis.clone() } else { tp.gk("phi") };
        let ph = np::radians(phl.at(i).f());
        let th = np::radians(tp.gk("theta").at(i).f());
        let d = add3(scale3(add3(scale3(Rh, ph.cos()), scale3(Ah, ph.sin())), th.cos()), scale3(Nh, th.sin()));
        let rel = scale3(scale3(d, D_STAND), tp.gk("dist").at(i).f());
        let los = neg3(d);
        let mut e1 = cross3(los, Nh);
        if norm3(e1) < 0.2 {
            e1 = cross3(los, Ah);
        }
        e1 = div3(e1, norm3(e1));
        let e2 = cross3(e1, los);
        let mut off = add3(scale3(e1, tp.gk("ox").at(i).f()), scale3(e2, tp.gk("oy").at(i).f()));
        let on = norm3(off);
        if on > 0.95 {
            off = scale3(off, 0.95 / on);
        }
        let rad = self.p05_pp(w, T).pt().r;
        (rel, add3(xT, scale3(off, rad)))
    }

    /// _plume_fate typed
    fn p05_plume_fate(&mut self, w: &V, T: &V, d: V3, ej: f64) -> f64 {
        let (r, v) = self.p05_rel(w, T);
        let mu = self.part(w, 0).pt().m;
        let mut score = 0.0;
        for (k, wt) in [(0.5, 0.4), (1.0, 0.4), (2.5, 0.2)] {
            let Vv = add3(v, scale3(d, k * ej));
            let E = 0.5 * dot3(Vv, Vv) - mu / np::pymax(norm3(r), 1e-9);
            if E >= 0.0 {
                continue;
            }
            let a = -mu / (2.0 * E);
            let L2 = dot3(cross3(r, Vv), cross3(r, Vv));
            let e = p05_sqrt(np::pymax(1.0 - L2 / (mu * a), 0.0));
            if a * (1.0 - e) > R_SUB0 && a * (1.0 + e) < R_EXIT {
                score += wt * (if R_IN <= a && a <= R_OUT { 1.5 } else { 1.0 });
            }
        }
        score
    }

    // ---------------------------------------------------------------------------------- _planned_fix's nested fns
    fn p05_pf_rule(c: &P05Pf, rule: P05Rule, rv: V3, uv: V3) -> V3 {
        let rr = norm3(rv);
        let mut tq = cross3(c.zh, rv);
        tq = div3(scale3(tq, c.sense), np::pymax(norm3(tq), 1e-12));
        let s = match rule {
            // need_at: the home rule's velocity at (rv, uv) minus the velocity there
            P05Rule::NeedAt => p05_sqrt(c.mu * np::pymax(2.0 / rr - 2.0 / (rr + c.R), 0.0)),
            // one_burn: the home SIZE right now (vis-viva for a = home), along the orbit in the ring plane
            P05Rule::OneBurn => p05_sqrt(c.mu * np::pymax(2.0 / rr - 1.0 / c.R, 0.0)),
        };
        sub3(scale3(tq, s), uv)
    }
    /// ready(dirn)
    fn p05_pf_ready(&mut self, w: &V, c: &P05Pf, dirn: V3) -> bool {
        let xT = c.p.xyz();
        let dh = div3(dirn, np::pymax(norm3(dirn), 1e-12));
        for sn in SHIPS {
            let snv = V::s(sn);
            if !self.p05_alive(w, &snv) {
                c.g.set("why", V::from(format!("{sn} gone")));
                return false;
            }
            let d = sub3(xT, self.p05_pp(w, &snv).xyz());
            let dn = norm3(d);
            if dn > 1.3 * D_STAND || dot3(d, dh) < FIRE_COS_NOW * dn {
                let ang = np::degrees(p05_clamp1(dot3(d, dh) / np::pymax(dn, 1e-12)).acos());
                c.g.set("why", V::from(format!("{sn} {} from the moon, {} deg off the push",
                    pyfmt::fmt(dn, ".2f"), pyfmt::fmt(ang, ".0f"))));
                return false;
            }
        }
        true
    }
    /// close()
    fn p05_pf_close(&mut self, w: &V, c: &P05Pf) {
        let g = &c.g;
        if g.g("on").truthy() {
            let dvd = (c.tm.get_or("J", 0.0).f() - g.get_or("J0", 0.0).f()) / c.pm;
            let tnow = self.sim_t(w);
            p05_log(w, format!("GUIDANCE {}: burn at {} done, delivered dv {} of planned {} ({} su)",
                c.T.pystr(), g.gk("what").pystr(), pyfmt::fmt(dvd, ".4f"), pyfmt::fmt(g.gk("dv0").f(), ".4f"),
                pyfmt::fmt(tnow - g.gk("t0").f(), ".2f")));
            g.upd(&[("on", V::B(false)), ("spent", V::B(true))]);
        }
    }
    /// burn(pt, dt_to, what, rule=None)
    fn p05_pf_burn(&mut self, w: &V, c: &P05Pf, pt: &str, dt_to: f64, what: &str, rule: P05Rule) -> V {
        let g = &c.g;
        let now = self.sim_t(w);
        let mut tb = if dt_to <= 0.5 * c.period { now + dt_to } else { now - (c.period - dt_to) };
        if g.g("on").truthy() {
            tb = g.gk("tb").f();
        } else if !g.g("pt").str_eq(pt) || (tb - g.get_or("tb", -1e9).f()).abs() > 0.25 * c.period {
            g.clear();
            g.upd(&[("pt", V::s(pt))]);
        }
        if !g.g("on").truthy() {
            g.set("tb", V::F(tb));
        }
        let need = Self::p05_pf_rule(c, rule, c.r, c.u);
        let needn = norm3(need);
        let ahead = tb - now;
        let nxt = if ahead > 1e-6 {
            let pr = self.kepler_propagate(&V::from(c.r), &V::from(c.u), &V::F(ahead), &V::F(c.mu));
            Self::p05_pf_rule(c, rule, pr.at(0).v3(), pr.at(1).v3())
        } else {
            need
        };
        let mut H = if g.g("on").truthy() { g.gk("half").f() } else { np::pymax(0.5 * needn * c.pm / c.F2, 0.01 * c.period) };
        let here = pt == "here" || pt == "one";
        if here {
            H = np::pymax(H, 0.05 * c.period);
        }
        let late = if g.g("on").truthy() { H } else { np::pymax(H, GUIDE_LATE * c.period) };
        let inwin = if !here { let d = now - tb; -H <= d && d <= late } else { now - tb <= H };
        if inwin && needn > c.done && !g.g("spent").truthy() && (g.g("on").truthy() || self.p05_pf_ready(w, c, need)) {
            if !g.g("on").truthy() {
                g.upd(&[("on", V::B(true)), ("half", V::F(H)), ("dv0", V::F(needn)), ("J0", c.tm.get_or("J", 0.0)),
                    ("t0", V::F(now)), ("what", V::s(what))]);
                p05_log(w, format!("GUIDANCE {}: burn at {} (r {}), planned dv {}", c.T.pystr(), what,
                    pyfmt::fmt(c.rn, ".3f"), pyfmt::fmt(needn, ".4f")));
            }
            let nv = V::from(need);
            return tup![nv.clone(), nv, "now"];
        }
        self.p05_pf_close(w, c);
        if !g.g("on").truthy() && !g.g("spent").truthy() && g.g("why").truthy() && now - tb > late {
            p05_log(w, format!("GUIDANCE {}: burn at {} skipped -- ships not set ({})", c.T.pystr(), what,
                g.gk("why").pystr()));
            g.set("spent", V::B(true));
        }
        tup![V::zeros3(), V::from(nxt), "now"]
    }

    /// _dual_update typed
    fn p05_dual_update(&mut self, w: &V, star: &V, p: &V, r: V3, v: V3, rn: f64, mu: f64, t: f64) {
        let stage = { let s = star.g("stage"); if s.truthy() { s } else { V::s("plow") } };
        let pm = p.pt().m;
        let mtv = self.mass_target(&V::s("C"));
        let mt = if mtv.truthy() { mtv.f() } else { pm };
        let ratio = pm / mt;
        let pro = w.get_or("ring_frac", 1.0).f() - w.get_or("ring_retro", 0.0).f();
        let retro = w.get_or("ring_retro", 0.0).f();
        let a_now = 1.0 / np::pymax(2.0 / rn - dot3(v, v) / mu, 1e-6);
        let vr = dot3(v, r) / np::pymax(rn, 1e-9);
        let xf = star.g("xfer");
        if stage.str_eq("keep") {
            self._feed_retro_update(w, &V::B(xf.is_none()));
        }
        if xf.is_some() {
            let xff = xf.f();
            if (rn - xff).abs() < DUAL_LIFT_TOL {
                star.set("xfer", V::None);
                star.set("a_hold", xf.clone());
                star.set("t_arrive", V::F(t));
            } else if t - star.get_or("t_xfer", t).f() > DUAL_XFER_MAX {
                p05_log(w, format!("DUAL RING: lane change to {} overdue (C at r {}) -- re-issued",
                    pyfmt::fmt(xff, ".2f"), pyfmt::fmt(rn, ".2f")));
                self.p05_dual_goto(w, star, xff);
            }
            return;
        }
        if stage.str_eq("plow") {
            if star.g("m_mark").is_none() {
                star.set("m_mark", V::F(pm));
                star.set("t_mark", V::F(t));
            }
            let mut done = ratio >= DUAL_FAT || pro < DUAL_INNER_MIN;
            if !done && t - star.gk("t_mark").f() > DUAL_STALL_T {
                let stalled = (pm - star.gk("m_mark").f()) < DUAL_STALL_DM * mt;
                star.set("m_mark", V::F(pm));
                star.set("t_mark", V::F(t));
                if stalled {
                    if star.get_or("lane_i", 0i64).i() + 1 < DUAL_PLOW_LANES.len() as i64 {
                        star.set("lane_i", p05_add1(star.gk("lane_i")));
                        star.set("m_mark", V::None);
                        let li = star.gk("lane_i").i();
                        p05_log(w, format!("DUAL RING: lane {} swept (C {} %) -- plowing lane {}",
                            pyfmt::fmt(DUAL_PLOW_LANES[(li - 1).rem_euclid(DUAL_PLOW_LANES.len() as i64) as usize], ".2f"),
                            pyfmt::fmt(100.0 * ratio, ".0f"), pyfmt::fmt(DUAL_PLOW_LANES[li as usize], ".2f")));
                        self.p05_dual_goto(w, star, DUAL_PLOW_LANES[li as usize]);
                    } else {
                        done = ratio >= self.TRIM_HI + 0.5;
                    }
                }
            }
            if done {
                p05_log(w, format!("DUAL RING: plow done, C at {} % of its design mass (prograde {} %) -- lifting it to the burn lane",
                    pyfmt::fmt(100.0 * ratio, ".0f"), pyfmt::fmt(100.0 * pro, ".0f")));
                self._dual_stage(w, star, &V::s("lift"), &V::None);
            }
        } else if stage.str_eq("lift") {
            if (a_now - DUAL_BURN_A).abs() < DUAL_LIFT_TOL && vr.abs() < DUAL_CIRC_VR {
                if star.g("polar").truthy() && self._plane_n(w, &V::s("C")).is_none() {
                    star.set("swing_to", V::s("burn"));
                    self._dual_stage(w, star, &V::s("swing"), &V::None);
                } else {
                    self._dual_stage(w, star, &V::s("burn"), &V::None);
                }
            } else if (rn - DUAL_BURN_A).abs() > 3.0 * DUAL_LIFT_TOL && t - star.get_or("t_arrive", t).f() > 30.0 {
                self.p05_dual_goto(w, star, DUAL_BURN_A);
            }
        } else if p05_in(&stage, &["swing", "unswing"]) {
            let unswing = stage.str_eq("unswing");
            let n_t = if unswing { V::arr1(POLAR_UNSWING.to_vec()) } else { self._polar_n(w) };   // 11-21 POLAR SENSE
            if self._plane_n(w, &V::s("C")).is_none() {
                let y_last = star.g("y_last");
                star.set("y_last", V::F(r[1]));
                if y_last.is_some() && (y_last.f() <= 0.0) != (r[1] <= 0.0) {
                    self._plane_set(w, &V::s("C"), &n_t);
                    p05_log(w, format!("POLAR RING: C at the node (x {}) -- swinging its orbit into the polar plane ({} % of its design mass; the turn ablates ~9 %)",
                        pyfmt::fmt(r[0], "+.2f"), pyfmt::fmt(100.0 * ratio, ".0f")));
                }
                return;
            }
            let pn = self._plane_n(w, &V::s("C"));
            let al = self._plane_align(&pn, &V::from(r), &V::from(v)).f();
            if al > POLAR_ALIGN.cos() && vr.abs() < 3.0 * DUAL_CIRC_VR {
                if unswing {
                    self._plane_set(w, &V::s("C"), &V::None);
                    star.set("stage", V::None);
                    let ex = star.pop_or("exit_to", MODE_NORMAL);
                    p05_log(w, format!("POLAR RING: C is back in the ring plane, retrograde (Lz {}) -> {}",
                        pyfmt::fmt(p05_lz(r, v), "+.3f"), ex.pystr()));
                    self._mode_set(w, &ex, &V::None);
                    return;
                }
                let nxt = { let s = star.g("swing_to"); if s.truthy() { s } else { V::s("burn") } };
                if w.g("polar_sense").is_none() {            // 2026-11-21 POLAR SENSE: the sense C flies after its swing
                    let h = np::cross3(r, v);
                    let lp = (h[0] * POLAR_N[0] + h[1] * POLAR_N[1]) + h[2] * POLAR_N[2];
                    w.set("polar_sense", V::I(if lp >= 0.0 { 1 } else { -1 }));
                }
                let wd = self._polar_word(w);
                p05_log(w, format!("POLAR RING: C is in the polar plane (orbit a {}, {} % of its design mass, {}) -- {}",
                    pyfmt::fmt(a_now, ".2f"), pyfmt::fmt(100.0 * ratio, ".0f"), wd, nxt.as_str().to_uppercase()));
                self._dual_stage(w, star, &nxt, &V::None);
            } else if t - star.get_or("t_stage", t).f() > 3.0 * DUAL_XFER_MAX {
                let pn2 = self._plane_n(w, &V::s("C"));
                let al2 = self._plane_align(&pn2, &V::from(r), &V::from(v)).f();
                p05_log(w, format!("POLAR RING: the {} is taking long (align {}, {} su) -- still turning",
                    stage.pystr(), pyfmt::fmt(al2, ".2f"), pyfmt::fmt(t - star.get_or("t_stage", t).f(), ".0f")));
                star.set("t_stage", V::F(t));
            }
        } else if stage.str_eq("burn") {
            let off = (a_now - DUAL_BURN_A).abs();
            if w.g("mode_trim").is_none() && ratio <= self.TRIM_HI {
                self._dual_stage(w, star, &V::s("keep"), &V::None);
            } else if off <= DUAL_BURN_DRIFT && !star.g("burn_hold").truthy() && off > DUAL_BURN_HOLD_HI {
                star.set("burn_hold", V::B(true));
                star.set("n_hold", p05_add1(star.get_or("n_hold", 0i64)));
                if w.g("mode_trim").str_eq("C") {
                    w.set("mode_trim", V::None);
                    p05_team_clear(w);
                }
            } else if star.g("burn_hold").truthy() && off < DUAL_BURN_HOLD_LO && vr.abs() < DUAL_CIRC_VR {
                star.set("burn_hold", V::B(false));
            } else if off > DUAL_BURN_DRIFT {
                if w.g("mode_trim").str_eq("C") {
                    w.set("mode_trim", V::None);
                    p05_team_clear(w);
                }
                p05_log(w, format!("DUAL RING: burn paused at {} % -- C drifted to a {}, re-lifting",
                    pyfmt::fmt(100.0 * ratio, ".0f"), pyfmt::fmt(a_now, ".2f")));
                star.set("burn_hold", V::B(false));
                self._dual_stage(w, star, &V::s("lift"), &V::None);
            }
        } else if stage.str_eq("keep") {
            let n_hold = norm3(self.p05_star_need(w, false).0);
            if !star.g("burn_hold").truthy() && n_hold > DUAL_FEED_C_HI && w.g("feed").og("retro").is_none() {
                star.set("burn_hold", V::B(true));
                star.set("n_hold", p05_add1(star.get_or("n_hold", 0i64)));
                if w.g("mode_trim").is_some() {
                    w.set("mode_trim", V::None);
                    p05_team_clear(w);
                }
            } else if star.g("burn_hold").truthy() && n_hold < DUAL_FEED_C_LO {
                star.set("burn_hold", V::B(false));
            }
        }
    }
}

impl Rb {
    /// `def _star_kin(w, nm="C"):`  (reference line 3466)
    /// The slung moon's (default C) state relative to the star + the local prograde tangent.
    pub fn _star_kin(&mut self, w: &V, nm: &V) -> V {
        let (p, st, r, v, rn, vc, th, lz, _) = self.p05_star_kin(w, nm);
        tup![p, st, V::from(r), V::from(v), rn, vc, V::from(th), lz]
    }

    /// `def _star_target(w, phase, r, v, rn, vc, th, base=False):`  (reference line 3478)
    /// C's wanted velocity (star frame) in a STAR SLING phase. brake: STAR_F x circular, tilted STAR_TILT (THE DUNK);
    /// catch / hold: retrograde with the energy of the normal C orbit (a = 2.55) -- in-plane only while C is inside
    /// STAR_FLAT_R (its vertical speed is left alone: it stays off the ring plane), flat beyond.
    pub fn _star_target(&mut self, w: &V, phase: &V, r: &V, v: &V, rn: &V, vc: &V, th: &V, base: &V) -> V {
        let ph: String = if phase.is_str() { phase.as_str().to_string() } else { String::new() };
        V::from(self.p05_star_target(w, &ph, r.v3(), v.v3(), rn.f(), vc.f(), th.v3(), base.truthy()))
    }

    /// `def _star_need(w, base=False):`  (reference line 3527)
    /// The velocity change C needs in the current STAR_SLING phase (brake / catch / retrograde hold).
    /// base: with the rule STAR_F (the trainers' GOAL), not a policy's current one.
    pub fn _star_need(&mut self, w: &V, base: &V) -> V {
        let (err, u) = self.p05_star_need(w, base.truthy());
        tup![V::from(err), V::from(u), "now"]
    }

    /// `def _star_path_plan(w, f=None, nm_s="C"):`  (reference line 3539)
    /// 2026-10-24 (user: calculate, never simulate): is the plunge after the brake clear? By formula: the periapsis of
    /// C's braked orbit must stay outside STAR_MIN_R, and where C crosses A's / B's distance from the star (Kepler's
    /// equation) A and B -- read off their own orbits at those moments -- must not be there. None if blocked, else
    pub fn _star_path_plan(&mut self, w: &V, f: &V, nm_s: &V) -> V {
        if w.gk("sim").is_none() || !self.p05_alive(w, nm_s) {
            return V::None;
        }
        let f = if f.is_none() { self.STAR_F } else { f.f() };
        let mu = self.part(w, 0).pt().m;
        let (r, _) = self.p05_rel(w, nm_s);
        let rn = np::pymax(norm3(r), 1e-9);
        let th = div3([-r[1], r[0], 0.0], np::pymax(np::hypot2(r[0], r[1]), 1e-9));
        let fv = f * p05_sqrt(mu / rn);
        let star = p05_or_dict(w.g("star"));
        let v = add3(scale3(th, -star.get_or("sense", -1.0).f() * fv * STAR_TILT.cos()),
            [0.0, 0.0, fv * STAR_TILT.sin() * star.get_or("tz", 1.0).f()]);
        let (rv, vv, muv) = (V::from(r), V::from(v), V::F(mu));
        let q = self.kepler_periapsis(&rv, &vv, &muv);
        if q.f() < STAR_MIN_R {
            return V::None;
        }
        let el = self.kepler_elements(&rv, &vv, &muv);
        if el.is_none() {
            return V::None;
        }
        let back = if rn <= 2.5 {
            2.0 * PI / el.at(3).f()
        } else {
            let ct = self.kepler_crossing_times(&rv, &vv, &muv, &V::F(2.5), &V::F(60.0));
            if ct.truthy() { ct.at(-1).f() } else { 60.0 }
        };
        let rc = self.p05_pp(w, nm_s).pt().r;
        for nm in ["A", "B", "C", FEED_SLOT] {
            let nmv = V::s(nm);
            if nmv == *nm_s || !self.p05_alive(w, &nmv) {
                continue;
            }
            let (ra, va) = self.p05_rel(w, &nmv);
            let R = norm3(ra);
            let (rav, vav) = (V::from(ra), V::from(va));
            let ts = self.kepler_crossing_times(&rv, &vv, &muv, &V::F(R), &V::F(back));
            for t in ts.iter_vec() {
                let xc = self.kepler_propagate(&rv, &vv, &t, &muv).at(0).v3();
                let xa = self.kepler_propagate(&rav, &vav, &t, &muv).at(0).v3();
                if norm3(sub3(xc, xa)) < self.p05_pp(w, &nmv).pt().r + rc + 0.03 + 0.05 {
                    return V::None;
                }
            }
        }
        dict! {"minr" => q, "dt" => back}
    }

    /// `def _star_update(w):`  (reference line 3577)
    /// STAR_SLING phase machine. Runs after the ships have flown/fired; changes only the target/phase.
    pub fn _star_update(&mut self, w: &V) -> V {
        self.tr("_star_update", w);
        if w.gk("sim").is_none() {
            return V::None;
        }
        let sd = p05_or_dict(w.g("star"));
        let cv = V::s("C");
        if p05_in(&w.g("mode"), DUAL_KINDS) && sd.g("dual").truthy() && !sd.g("exit_to").truthy()
            && (!self.p05_alive(w, &cv) || sd.g("phase").str_eq("refill")) {
            self._dual_refill(w, &sd);
            return V::None;
        }
        if !self.p05_alive(w, &cv) {
            p05_log(w, "STAR SLING aborted: C is gone".to_string());
            self._mode_set(w, &V::s(MODE_NORMAL), &V::None);
            return V::None;
        }
        let (p, stv, r, v, rn, vc, th, Lz, st_m) = self.p05_star_kin(w, &cv);
        let t0 = self.sim_t(w);
        let star = w.setdefault("star", dict! {"phase" => "brake", "allow" => false, "last_check" => -1e9,
            "plan" => V::None, "t0" => t0});
        let phase = star.get_or("phase", "brake");
        let t = self.sim_t(w);
        let m0 = w.g("mass0").og("C");
        let demo_open = t >= w.get_or("demo_ok_t", DEMO_COOL).f() && w.get_or("ring_frac", 1.0).f() < DEMO_ROOM;
        let pm = p.pt().m;
        if m0.truthy() && demo_open && pm < self._c_min_mass(w).f() * m0.f() {
            let ex = { let e = star.g("exit_to"); if e.truthy() { e } else { V::s(MODE_NORMAL) } };
            p05_log(w, format!("STAR SLING aborted in {}: C is down to {} % of its mass (demolition line {} %) -- {}, C left as it is",
                phase.pystr(), pyfmt::fmt(100.0 * pm / m0.f(), ".0f"), pyfmt::fmt(100.0 * MIN_MASS, ".0f"), ex.pystr()));
            star.set("abort", V::B(true));
            self._mode_set(w, &ex, &V::None);
            return V::None;
        }
        if phase.str_eq("brake") {
            if t - star.get_or("last_check", -1e9).f() >= STAR_ARM_EVERY {
                star.set("last_check", V::F(t));
                let plan = self._star_path_plan(w, &V::None, &V::s("C"));
                let allow = plan.is_some();
                if V::B(allow) != star.g("allow") {
                    p05_log(w, format!("STAR SLING: plunge path {}", if allow { "clear" } else { "blocked by A/B or the star" }));
                }
                star.set("allow", V::B(allow));
                if plan.is_some() {
                    star.set("plan", plan);
                }
            }
            let target = self.p05_star_target(w, "brake", r, v, rn, vc, th, false);
            if norm3(sub3(target, v)) < STAR_BRAKE_TOL {
                star.set("phase", V::s("plunge"));
                star.set("allow", V::B(false));
                let team = w.gk("team");
                team.set("target", V::None);
                team.set("mode", V::None);
                p05_log(w, format!("STAR SLING: brake done at r {}, C goes in (path check {})", pyfmt::fmt(rn, ".2f"),
                    if star.g("plan").truthy() { "clear" } else { "not stored" }));
            }
        } else if phase.str_eq("plunge") {
            if rn < 1.2 {
                star.set("deep", V::B(true));
            }
            if star.g("deep").truthy() && rn > 1.0 && dot3(r, v) > 0.0 {
                star.set("phase", V::s("catch"));
                star.set("allow", V::B(true));
                p05_team_on(w, "star", "star", t);
                p05_log(w, format!("STAR SLING: C outbound at r {}; CATCH phase", pyfmt::fmt(rn, ".2f")));
            }
        } else if phase.str_eq("catch") {
            let target = self.p05_star_target(w, "catch", r, v, rn, vc, th, false);
            let sense = star.get_or("sense", -1.0).f();
            if Lz * sense > 0.0 && norm3(sub3(target, v)) < STAR_CATCH_TOL && np::hypot2(r[0], r[1]) >= STAR_FLAT_R {
                w.set("retro", if sense < 0.0 { V::s("C") } else { V::None });
                star.set("phase", V::s("hold"));
                star.set("allow", V::B(true));
                star.set("t_hold", V::F(t));
                p05_team_on(w, "star", "star", t);
                let word = if sense < 0.0 { "retrograde" } else { "prograde" };
                p05_log(w, format!("STAR SLING: C caught {word} at r {} (Lz {}); HOLDING the {word} orbit",
                    pyfmt::fmt(rn, ".2f"), pyfmt::fmt(Lz, "+.3f")));
                if star.g("dual").truthy() && sense < 0.0 {
                    self._dual_stage(w, &star, &V::s("plow"), &V::None);
                }
                if star.g("exit_to").truthy() && sense > 0.0 {
                    let ex = star.pop("exit_to");
                    p05_log(w, format!("STAR SLING: C is prograde again -> {}", ex.pystr()));
                    self._mode_set(w, &ex, &V::None);
                    return V::None;
                }
            }
        } else if phase.str_eq("hold") && star.g("dual").truthy() {
            self.p05_dual_update(w, &star, &p, r, v, rn, st_m, t);
        }
        V::None
    }

    /// `def _dual_refill(w, star):`  (reference line 3656)
    /// 2026-11-05 RETRO REFILL (user): C lost while DUAL RING is on -> the mode stays; the team lifts a NEW C RETROGRADE
    /// (the retro feed's backwards lift: w["farm"] with retro=True, flown by _farm_step, gated by RETRO LIFTS vs THE PAIR),
    /// catches it at the top of its transfer on 2.55 (the apocenter catch, C in w["retro"]), then KEEP.
    pub fn _dual_refill(&mut self, w: &V, star: &V) -> V {
        let t = self.sim_t(w);
        let cv = V::s("C");
        if !star.g("phase").str_eq("refill") {
            if w.g("feed").og("retro").truthy() {
                self._feed_retro_end(w, &V::s("C was lost"));
            }
            star.upd(&[("phase", V::s("refill")), ("stage", V::None), ("xfer", V::None), ("allow", V::B(false)),
                ("burn_hold", V::B(false)), ("sense", V::F(-1.0))]);
            w.set("retro", V::s("C"));
            let n = if star.g("polar").truthy() { self._polar_n(w) } else { V::None };   // (11-21 POLAR SENSE)
            self._plane_set(w, &cv, &n);
            w.set("mode_trim", V::None);
            w.set("refill_catch", V::None);
            w.set("farm", V::None);
            p05_team_clear(w);
            let dw = self._dual_word(w);
            p05_log(w, format!("DUAL RING: C is lost -- lifting a NEW C {dw} onto 2.55 (DUAL RING stays on)"));
        }
        let f = w.g("farm");
        if self.p05_alive(w, &cv) {
            if f.is_some() && f.g("slot").str_eq("C") {
                w.set("farm", V::None);
                w.set("refill_catch", V::s("C"));
                p05_team_on(w, "fix", "shape", t);
                let (r_, v_) = self.p05_rel(w, &cv);
                let dw = self._dual_word(w);
                p05_log(w, format!("DUAL RING: new C lifted (Lz {}) -- catching it {dw} at 2.55",
                    pyfmt::fmt(p05_lz(r_, v_), "+.3f")));
            } else if !w.g("refill_catch").truthy() {
                let (r_, v_) = self.p05_rel(w, &cv);
                star.upd(&[("phase", V::s("hold")), ("allow", V::B(true)), ("t_hold", V::F(t)), ("sense", V::F(-1.0)),
                    ("dual", V::B(true))]);
                p05_team_on(w, "star", "star", t);
                let a = self._orbit_a(w, &cv).at(0).f();
                let dw = self._dual_word(w);
                p05_log(w, format!("DUAL RING: new C caught {dw} (Lz {}, a {}) -- KEEP",
                    pyfmt::fmt(p05_lz(r_, v_), "+.3f"), pyfmt::fmt(a, ".2f")));
                self._dual_stage(w, star, &V::s("keep"), &V::None);
            }
            return V::None;
        }
        if f.is_none() {
            let tgt = self.lift_target(w, &cv);
            let npl = self._plane_n(w, &cv);
            let phi = self._lift_phase(w, &tgt, &V::F(-1.0), &V::B(false), &npl);
            w.set("farm", dict! {"phase" => "launch", "slot" => "C", "t0" => t, "phi" => phi, "launcher" => V::None,
                "nuke" => V::None, "retro" => true});
        } else if f.g("phase").str_eq("shot") && !self.p05_alive(w, &f.g("nuke")) {
            p05_log(w, "DUAL RING: the refill charge did not lift a C -- trying again".to_string());
            w.set("farm", V::None);
        } else if t - f.gk("t0").f() > FARM_TIMEOUT {
            let nm = f.g("nuke");
            if self.p05_alive(w, &nm) {
                w.gk("nukes").pop(nm.clone());
                let k = self.id_index(w, &nm);
                self.sim_remove(w, k);
                w.gk("ids").remove_item(&nm);
            }
            p05_log(w, format!("DUAL RING: the refill lift timed out ({} su) -- trying again", pyfmt::fmt(FARM_TIMEOUT, ".0f")));
            w.set("farm", V::None);
        }
        V::None
    }

    /// `def _dual_goto(w, star, lane):`  (reference line 3706)
    /// DUAL RING lane change: a Hohmann half-ellipse from C's radius to the lane (a = the mean; _star_target leaves the
    /// radial speed alone while star["xfer"] is set); arriving within DUAL_LIFT_TOL the plain hold rounds it there.
    pub fn _dual_goto(&mut self, w: &V, star: &V, lane: &V) -> V {
        self.p05_dual_goto(w, star, lane.f());
        V::None
    }

    /// `def _dual_stage(w, star, stage, lane=None):`  (reference line 3715)
    /// DUAL RING (2026-11-04): enter a stage of the hold; plow lanes / the burn lane are reached by _dual_goto.
    pub fn _dual_stage(&mut self, w: &V, star: &V, stage: &V, lane: &V) -> V {
        star.set("stage", stage.clone());
        star.set("t_stage", V::F(self.sim_t(w)));
        star.set("burn_hold", V::B(false));
        let sg = stage.as_str();
        if sg == "plow" {
            star.set("lane_i", if lane.is_none() { V::I(0) } else { lane.clone() });
            star.set("m_mark", V::None);
            star.set("t_mark", V::F(self.sim_t(w)));
            let li = star.gk("lane_i").i();
            let n = DUAL_PLOW_LANES.len() as i64;
            let j = if li < 0 { li + n } else { li };
            assert!(j >= 0 && j < n, "IndexError: tuple index out of range");
            self.p05_dual_goto(w, star, DUAL_PLOW_LANES[j as usize]);
        } else if sg == "lift" {
            self.p05_dual_goto(w, star, DUAL_BURN_A);
        } else if sg == "keep" {
            self.p05_dual_goto(w, star, DUAL_KEEP_A);
        } else if sg == "swing" {
            star.set("xfer", V::None);
            let a = star.g("a_hold");
            star.set("a_hold", if a.truthy() { a } else { V::F(DUAL_BURN_A) });
            star.set("y_last", V::None);
        } else {
            star.set("xfer", V::None);
            star.set("a_hold", V::F(DUAL_BURN_A));
        }
        let name = HUD_NAMES().get_or(w.g("mode"), "DUAL RING");
        let lanev = if star.g("xfer").is_some() { star.gk("xfer") } else { star.gk("a_hold") };
        let rf = w.get_or("ring_frac", 1.0).f();
        let rr = w.get_or("ring_retro", 0.0).f();
        let rp = w.get_or("ring_polar", 0.0).f();
        let tail = if w.g("mode").str_eq(MODE_POLAR) {      // 2026-11-21 POLAR SENSE
            let wd = self._polar_word(w);
            format!("; polar plane: prograde {} %, retrograde {} %, sense {}",
                pyfmt::fmt(100.0 * w.get_or("ring_polar_pro", 0.0).f(), ".0f"),
                pyfmt::fmt(100.0 * w.get_or("ring_polar_ret", 0.0).f(), ".0f"), wd)
        } else { String::new() };
        p05_log(w, format!("{}: {} (lane {}; prograde {} %, retro {} %, polar {} %{})", name.pystr(), sg.to_uppercase(),
            pyfmt::fmt(lanev.f(), ".2f"), pyfmt::fmt(100.0 * (rf - rr - rp), ".0f"),
            pyfmt::fmt(100.0 * w.get_or("ring_retro", 0.0).f(), ".0f"),
            pyfmt::fmt(100.0 * w.get_or("ring_polar", 0.0).f(), ".0f"), tail));
        V::None
    }

    /// `def _dual_update(w, star, p, r, v, rn, mu, t):`  (reference line 3740)
    /// DUAL RING stage machine, inside the star sling's HOLD (C retrograde). PLOW (user 11-04: "shove C right through the
    /// middle of it"): C is held head-on on DUAL_PLOW_LANES, outer lane first, one lane inward whenever a lane stops feeding
    /// it (DUAL_STALL_*), until DUAL_FAT x its design mass, the last lane is swept, or the prograde share is below
    pub fn _dual_update(&mut self, w: &V, star: &V, p: &V, r: &V, v: &V, rn: &V, mu: &V, t: &V) -> V {
        self.tr("_dual_update", w);
        self.p05_dual_update(w, star, p, r.v3(), v.v3(), rn.f(), mu.f(), t.f());
        V::None
    }

    /// `def _retro_set(w):`  (reference line 3860)
    /// The moons flown RETROGRADE on purpose (w["retro"]: None, one name, or a list -- 2026-10-28 SWAP SHOE).
    /// (set order: insertion order here; Python iterates a str set in hash order)
    pub fn _retro_set(&mut self, w: &V) -> V {
        let r = w.g("retro");
        if !r.truthy() {
            V::new_set()
        } else if r.is_str() {
            V::set_from(vec![r])
        } else {
            V::set_from(r.iter_vec())
        }
    }

    /// `def size_err(w, nm):`  (reference line 3866)
    /// |a - a_target| / a_target (the pair's dance depends on its distances to a fraction of a percent).
    pub fn size_err(&mut self, w: &V, nm: &V) -> V {
        let a = self._orbit_a(w, nm).at(0).f();
        V::F((a / self.target_a(w, nm).f() - 1.0).abs())
    }

    /// `def _is_retro(w, m_self):`  (reference line 3874)
    /// Is the moon with this (current) mass the one the star sling caught RETROGRADE? Identity by NAME (2026-10-28:
    /// the old exact-mass match died at the first swept grain, so the team fought the retrograde C mid-sling and, on
    /// the switch to normal, reversed it by ablation at r 2.8 -> C left the system; phone loss window 04:12).
    pub fn _is_retro(&mut self, w: &V, m_self: &V) -> V {
        V::B(self.p05_is_retro(w, m_self.f()))
    }

    /// `def orbit_err(w, x, v, m_self, a_home):`  (reference line 3881)
    /// How far a body's ORBIT is from home, as a speed: D = v_home * sqrt((da/2a)^2 + (e/2)^2 + tilt^2) (the classic
    /// small-change costs: changing a by da costs v da/2a, removing eccentricity e ~ v e/2, a tilt i ~ v i). Built from
    /// the orbit's energy, eccentricity vector and angular momentum around the star -- quantities that stay put while a
    pub fn orbit_err(&mut self, w: &V, x: &V, v: &V, m_self: &V, a_home: &V) -> V {
        V::F(self.p05_orbit_err(w, x.v3(), v.v3(), m_self.f(), a_home.f()))
    }

    /// `def _err_grad(w, x, v, m, ah):`  (reference line 3904)
    /// orbit_err and its gradient over the velocity (central differences).
    pub fn _err_grad(&mut self, w: &V, x: &V, v: &V, m: &V, ah: &V) -> V {
        let (D, g) = self.p05_err_grad(w, x.v3(), v.v3(), m.f(), ah.f());
        tup![D, V::from(g)]
    }

    /// `def moon_dv(w, nm):`  (reference line 3915)
    /// The push the moon needs, as a vector: length = orbit_err, direction = the steepest way down (minus the gradient
    /// of orbit_err over the moon's velocity). A small push within 90 deg of it always brings the orbit closer to home.
    pub fn moon_dv(&mut self, w: &V, nm: &V) -> V {
        V::from(self.p05_moon_dv(w, nm))
    }

    /// `def push_eff(w, nm):`  (reference line 3925)
    /// How much orbit error one unit of push removes HERE (|gradient|), and the best value anywhere on the moon's
    /// current orbit (sampled around the two-body ellipse, refreshed every EFF_EVERY). Pushing where it pays is what
    /// real orbit corrections do (burn at the right point of the orbit); the team holds fire elsewhere.
    pub fn push_eff(&mut self, w: &V, nm: &V) -> V {
        let p = self.p05_pp(w, nm).pt();
        let (x, v) = (p.xyz(), p.vxyz());
        let ah = self.target_a(w, nm).f();
        let (_, g) = self.p05_err_grad(w, x, v, p.m, ah);
        let now = norm3(g);
        let cache = p05_setdefault_dict(w, "effmax");
        let t = self.sim_t(w);
        let stale = !cache.has(nm.clone()) || t - cache.gk(nm.clone()).at(0).f() > EFF_EVERY;
        if stale {
            let st = self.part(w, 0).pt();
            let (xs, vs) = (st.xyz(), st.vxyz());
            let mu = st.m + p.m;
            let (r, u) = (sub3(x, xs), sub3(v, vs));
            let hv = cross3(r, u);
            let hn = norm3(hv);
            let ev = sub3(div3(cross3(u, hv), mu), div3(r, np::pymax(norm3(r), 1e-9)));
            let e = norm3(ev);
            let mut best = now;
            if hn > 1e-9 {
                let hh = div3(hv, hn);
                let P = if e > 1e-6 { div3(ev, e) } else { div3(r, norm3(r)) };
                let Q = cross3(hh, P);
                let pl = hn * hn / mu;
                for f in p05_linspace(0.0, 2.0 * PI, 24, false) {
                    let den = 1.0 + e * f.cos();
                    if den < 0.05 {
                        continue;
                    }
                    let rr = pl / den;
                    let xo = add3(xs, scale3(add3(scale3(P, f.cos()), scale3(Q, f.sin())), rr));
                    let vo = add3(vs, scale3(add3(scale3(P, -f.sin()), scale3(Q, e + f.cos())), p05_sqrt(mu / pl)));
                    best = np::pymax(best, norm3(self.p05_err_grad(w, xo, vo, p.m, ah).1));
                }
            }
            cache.set(nm.clone(), tup![t, best]);
        }
        let cb = cache.gk(nm.clone()).at(1).f();
        tup![now, np::pymax(cb, now)]
    }

    /// `def best_push(w, nm, dirn, smax):`  (reference line 3963)
    /// Along direction dirn: the speed change (0..smax) that brings the moon's orbit closest to home (a line search
    /// over orbit_err; how a ship sizes a nuke for the line it actually fires along).
    pub fn best_push(&mut self, w: &V, nm: &V, dirn: &V, smax: &V) -> V {
        let p = self.p05_pp(w, nm).pt();
        let (x, v) = (p.xyz(), p.vxyz());
        let ah = self.target_a(w, nm).f();
        let ss = p05_linspace(0.0, smax.f(), 41, true);
        let d = dirn.v3();
        let (xs, vs, sm, sign, n_pl) = self.p05_oe_ctx(w, p.m);
        let errs: Vec<f64> = ss.iter().map(|sv| Self::p05_oe(xs, vs, sm, sign, n_pl, x, add3(v, scale3(d, *sv)), p.m, ah)).collect();
        let i = p05_argmin(&errs);
        tup![ss[i], errs[0], errs[i]]
    }

    /// `def _rel(w, nm):`  (reference line 3977)
    /// Position / velocity relative to the star.
    pub fn _rel(&mut self, w: &V, nm: &V) -> V {
        let (r, v) = self.p05_rel(w, nm);
        tup![V::from(r), V::from(v)]
    }

    /// `def _f_now(r, u, mu):`  (reference line 3992)
    /// True anomaly now and the eccentricity vector (None for a near-circular orbit).
    pub fn _f_now(&mut self, r: &V, u: &V, mu: &V) -> V {
        let (f, ev) = Self::p05_f_now(r.v3(), u.v3(), mu.f());
        match ev { None => tup![f, V::None], Some(e) => tup![f, V::from(e)] }
    }

    /// `def _t_to_f(a, e, f0, f1, mu):`  (reference line 4005)
    /// Time from true anomaly f0 to f1 on a bound orbit (forward; Kepler's equation).
    pub fn _t_to_f(&mut self, a: &V, e: &V, f0: &V, f1: &V, mu: &V) -> V {
        V::F(Self::p05_t_to_f(a.f(), e.f(), f0.f(), f1.f(), mu.f()))
    }

    /// `def _planned_fix(w, T):`  (reference line 4014)
    /// -> (need, next, "now") for the planned orbit fix, or None to leave it to the greedy push.
    /// Every burn has the same target, the home orbit's rule: velocity IN THE RING PLANE, along the orbit, at the speed
    /// that makes the burn point an apsis whose other apsis is the home radius. Only WHERE it burns is chosen: (1) tilted
    pub fn _planned_fix(&mut self, w: &V, T: &V) -> V {
        let p = self.p05_pp(w, T);
        let pm = p.pt().m;
        let (r, u) = self.p05_rel(w, T);
        let mu = self.part(w, 0).pt().m + pm;
        let rn = norm3(r);
        let R = self.target_a(w, T).f();
        let sense = if self.p05_is_retro(w, pm) { -1.0 } else { 1.0 };
        let hv = cross3(r, u);
        let hn = norm3(hv);
        let inv_a = 2.0 / rn - dot3(u, u) / mu;
        if inv_a <= 0.0 || hn < 1e-12 || sense * hv[2] <= 0.0 {
            return V::None;
        }
        let a = 1.0 / inv_a;
        let (f, ev) = Self::p05_f_now(r, u, mu);
        let e = match ev { None => 0.0, Some(x) => norm3(x) };
        if e > GUIDE_E_MAX || a * (1.0 - e) < 0.5 * R {
            return V::None;
        }
        let period = 2.0 * PI * p05_sqrt(p05_pow(a, 3.0) / mu);
        let F2 = 2.0 * F_LASER;
        let zh = [0.0, 0.0, 1.0];
        let guide = p05_setdefault_dict(w, "guide");
        let g = if guide.has(T.clone()) { guide.g(T.clone()) } else { guide.setdefault(T.clone(), V::new_dict()) };
        let tm = w.gk("team");
        let done = 0.2 * D_SHAPE;
        let c = P05Pf { p: p.clone(), T: T.clone(), pm, r, u, mu, rn, R, sense, period, F2, zh, g: g.clone(), tm: tm.clone(), done };

        // 1. TILT: the angle between the orbit and the ring plane (in the target sense) -> the next node
        let tilt = p05_clamp1(sense * hv[2] / hn).acos();
        if p05_sqrt(mu / R) * tilt > GUIDE_TILT * D_SHAPE {
            let nv = cross3(zh, hv);
            let nn = norm3(nv);
            if nn < 1e-12 {
                return V::None;
            }
            let refv = match ev { Some(x) => div3(x, e), None => div3(r, rn) };
            let mut best: Option<(f64, f64)> = None;
            for sgn in [1.0, -1.0] {
                let dirn = div3(scale3(nv, sgn), nn);
                let fn_ = np::pymod(dot3(cross3(refv, dirn), div3(hv, hn)).atan2(dot3(refv, dirn)), 2.0 * PI);
                let dt = if ev.is_some() {
                    Self::p05_t_to_f(a, e, f, fn_, mu)
                } else {
                    let rr = div3(r, rn);
                    np::pymod(fn_ - dot3(cross3(refv, rr), div3(hv, hn)).atan2(dot3(refv, rr)), 2.0 * PI) / (hn / (rn * rn))
                };
                if best.is_none() || dt < best.unwrap().0 {
                    best = Some((dt, sgn));
                }
            }
            let (bdt, bs) = best.unwrap();
            return self.p05_pf_burn(w, &c, &format!("node{}", bs as i64), bdt, "the node", P05Rule::NeedAt);
        }

        // 2. IN THE PLANE: the cheaper apsis (or now), then the other apsis at home
        let cost = |r1: f64| -> (f64, f64) {
            let v1 = p05_sqrt(mu * (2.0 / r1 - 1.0 / a));
            let a2 = 0.5 * (r1 + R);
            let d1 = (p05_sqrt(mu * (2.0 / r1 - 1.0 / a2)) - v1).abs();
            (d1, d1 + (p05_sqrt(mu / R) - p05_sqrt(mu * (2.0 / R - 1.0 / a2))).abs())
        };
        let used = p05_setdefault_dict(w, "guide_here");
        if g.g("pt").str_eq("one") && g.g("on").truthy() {
            return self.p05_pf_burn(w, &c, "one", 0.0, "its position (one burn)", P05Rule::OneBurn);
        }
        let pp = p.pt();
        let (xa, va) = (pp.xyz(), pp.vxyz());
        let one = Self::p05_pf_rule(&c, P05Rule::OneBurn, r, u);
        if used.g(T.clone()) != tm.g("t0") && self.p05_orbit_err(w, xa, add3(va, one), pm, R) < 0.7 * D_SHAPE
            && norm3(one) > done {
            if !g.g("pt").str_eq("one") {
                used.set(T.clone(), tm.g("t0"));
            }
            return self.p05_pf_burn(w, &c, "one", 0.0, "its position (one burn)", P05Rule::OneBurn);
        }
        if ev.is_none() || e < 1e-3 {
            return self.p05_pf_burn(w, &c, "here", 0.0, "its position", P05Rule::NeedAt);
        }
        let (rp, ra) = (a * (1.0 - e), a * (1.0 + e));
        let (dp, cp) = cost(rp);
        let (da, ca) = cost(ra);
        let apo = if dp < done {
            true
        } else if da < done {
            false
        } else if p05_in(&g.g("pt"), &["peri", "apo"]) {
            if g.gk("pt").str_eq("peri") { ca < 0.9 * cp } else { !(cp < 0.9 * ca) }
        } else {
            ca < cp
        };
        let d1 = if apo { da } else { dp };
        let now_dv = norm3(Self::p05_pf_rule(&c, P05Rule::NeedAt, r, u));
        if g.g("pt").str_eq("here") && g.g("on").truthy() {
            return self.p05_pf_burn(w, &c, "here", 0.0, "its position", P05Rule::NeedAt);
        }
        if used.g(T.clone()) != tm.g("t0") && d1 >= done && done <= now_dv && now_dv <= GUIDE_NOW * d1 {
            if !g.g("pt").str_eq("here") {
                used.set(T.clone(), tm.g("t0"));
            }
            return self.p05_pf_burn(w, &c, "here", 0.0, "its position", P05Rule::NeedAt);
        }
        let dt = Self::p05_t_to_f(a, e, f, if apo { PI } else { 0.0 }, mu);
        self.p05_pf_burn(w, &c, if apo { "apo" } else { "peri" }, dt, if apo { "apoapsis" } else { "periapsis" }, P05Rule::NeedAt)
    }

    /// `def _ql_elements(r, u, mu, sense):`  (reference line 4189)
    /// (a, e, i, theta, u_lat, omega, h, p, rn) with i measured from the ring plane in the target sense.
    pub fn _ql_elements(&mut self, r: &V, u: &V, mu: &V, sense: &V) -> V {
        let el = Self::p05_ql_elements(r.v3(), u.v3(), mu.f(), sense.f());
        V::tuple(el.iter().map(|x| V::F(*x)).collect())
    }

    /// `def _ql_Q(a, e, i, om, aT, mu, f, rpmin):`  (reference line 4211)
    /// pyqlaw's Keplerian quotient Q over (a, e, i) with targets (aT, 0, 0).
    pub fn _ql_Q(&mut self, a: &V, e: &V, i: &V, om: &V, aT: &V, mu: &V, f: &V, rpmin: &V) -> V {
        V::F(Self::p05_ql_Q(a.f(), e.f(), i.f(), om.f(), aT.f(), mu.f(), f.f(), rpmin.f()))
    }

    /// `def _ql_D(a, e, i, th, u_lat, om, h, p, aT, mu, f, rpmin):`  (reference line 4225)
    /// dQ/d(a, e, i) through the Gauss equations: the RTN vector whose negative is the push direction.
    pub fn _ql_D(&mut self, a: &V, e: &V, i: &V, th: &V, u_lat: &V, om: &V, h: &V, p: &V, aT: &V, mu: &V, f: &V, rpmin: &V) -> V {
        V::from(Self::p05_ql_D(a.f(), e.f(), i.f(), th.f(), u_lat.f(), om.f(), h.f(), p.f(), aT.f(), mu.f(), f.f(), rpmin.f()))
    }

    /// `def _ql_fix(w, T):`  (reference line 4243)
    /// -> (need, next, "now") from the Q-law, or None to leave it to the greedy push.
    pub fn _ql_fix(&mut self, w: &V, T: &V) -> V {
        let p = self.p05_pp(w, T);
        let pm = p.pt().m;
        let (r, u) = self.p05_rel(w, T);
        let mu = self.part(w, 0).pt().m + pm;
        let sense = if self.p05_is_retro(w, pm) { -1.0 } else { 1.0 };
        if 2.0 / norm3(r) - dot3(u, u) / mu <= 0.0 {
            return V::None;
        }
        let [a, e, i, th, u_lat, om, h, pl, rn] = Self::p05_ql_elements(r, u, mu, sense);
        if e > GUIDE_E_MAX || i > 0.5 * PI {
            return V::None;
        }
        let aT = self.target_a(w, T).f();
        let f = 2.0 * F_LASER / pm;
        let rpmin = QL_RPMIN * aT;
        let D = Self::p05_ql_D(a, e, i, th, u_lat, om, h, pl, aT, mu, f, rpmin);
        let Dn = norm3(D);
        if Dn <= 0.0 || !Dn.is_finite() {
            return V::None;
        }
        let Rh = div3(r, rn);
        let Nh = div3(cross3(r, u), h);
        let Th = cross3(Nh, Rh);
        let dirn = div3(neg3(add3(add3(scale3(Rh, D[0]), scale3(Th, D[1])), scale3(Nh, D[2]))), Dn);
        let qd_now = -f * Dn;
        let cache = p05_setdefault_dict(w, "ql_eff");
        let t = self.sim_t(w);
        if !cache.has(T.clone()) || t - cache.gk(T.clone()).at(0).f() > EFF_EVERY {
            let mut qs: Vec<f64> = Vec::with_capacity(24);
            for thk in p05_linspace(0.0, 2.0 * PI, 24, false) {
                let ul = thk + om;
                let Dk = Self::p05_ql_D(a, e, i, thk, ul, om, h, pl, aT, mu, f, rpmin);
                qs.push(-f * norm3(Dk));
            }
            let (mut mn, mut mx) = (qs[0], qs[0]);
            for q in qs.iter().skip(1) {
                mn = np::pymin(mn, *q);
                mx = np::pymax(mx, *q);
            }
            cache.set(T.clone(), tup![t, mn, mx]);
        }
        let ce = cache.gk(T.clone());
        let (qmin, qmax) = (np::pymin(ce.at(1).f(), qd_now), np::pymax(ce.at(2).f(), qd_now));
        let eta_r = if qmin < qmax { (qd_now - qmax) / (qmin - qmax) } else { 1.0 };
        let pp = p.pt();
        let size = self.p05_orbit_err(w, pp.xyz(), pp.vxyz(), pm, aT);
        if eta_r < QL_ETA_R {
            return tup![V::zeros3(), V::from(dirn), "now"];
        }
        tup![V::from(scale3(dirn, size)), V::from(scale3(dirn, size)), "now"]
    }

    /// `def _plume_fate(w, T, d, ej):`  (reference line 4291)
    /// Two-body score of a plume direction d (unit, star frame) at speed scale ej: the weighted share of the plume's speed
    /// quantiles whose orbit round the star is bound, clears the sublimation radius and stays inside R_EXIT; x1.5 when
    /// its size lands inside the ring (RING_VISC_TAU settles it there). C at 0.1: backward 1.25 vs radial 1.0; B at 0.27
    pub fn _plume_fate(&mut self, w: &V, T: &V, d: &V, ej: &V) -> V {
        V::F(self.p05_plume_fate(w, T, d.v3(), ej.f()))
    }

    /// `def _plume_hit(w, T, x):`  (reference line 4312)
    /// PLUME AIM (2026-10-28 RING RETURN, scope.md): the point on T's surface the beam should hit so that the vapour plume
    /// (it leaves along the surface normal there, the trim rule since 10-26) flies the way that keeps the debris in the
    /// system: BACKWARDS along T's motion when that drops it into the ring (C: a slow plume lowers the periapsis into the
    pub fn _plume_hit(&mut self, w: &V, T: &V, x: &V) -> V {
        let p = self.p05_pp(w, T);
        let pp = p.pt();
        let xT = pp.xyz();
        let mut to_s = sub3(x.v3(), xT);
        to_s = div3(to_s, np::pymax(norm3(to_s), 1e-9));
        let (r, v) = self.p05_rel(w, T);
        let hv = cross3(r, v);
        let (hn, rn) = (norm3(hv), norm3(r));
        let want;
        if hn > 1e-12 && rn > 1e-9 {
            let rh = div3(r, rn);
            let back = neg3(cross3(div3(hv, hn), rh));
            let ej = np::pymax(EJ_SPEED, PLUME_ESC_K * p05_sqrt(2.0 * pp.m / np::pymax(pp.r, 1e-6)));
            let cands = [(back, 0.05), (rh, 0.0), (neg3(rh), 0.0)];
            let mut bi = 0usize;
            let mut bk = 0.0;
            for (k, (cd, c1)) in cands.iter().enumerate() {
                let key = self.p05_plume_fate(w, T, *cd, ej) + c1 + 0.01 * dot3(*cd, to_s);
                if k == 0 || key > bk {
                    bi = k;
                    bk = key;
                }
            }
            want = cands[bi].0;
        } else {
            want = to_s;
        }
        let c = dot3(want, to_s);
        let n = if c < PLUME_COS {
            let perp = sub3(want, scale3(to_s, c));
            let pn = norm3(perp);
            if pn < 1e-9 {
                to_s
            } else {
                add3(scale3(to_s, PLUME_COS), div3(scale3(perp, p05_sqrt(1.0 - p05_pow(PLUME_COS, 2.0))), pn))
            }
        } else {
            want
        };
        tup![V::from(add3(xT, scale3(n, pp.r))), V::from(n)]
    }

    /// `def _c_trim_phis(w):`  (reference line 4347)
    /// 2026-11-05: the trim stations of C's DUAL RING trims -- BURN: ahead / behind (DUAL_BURN_PHI); KEEP TRIM: ahead /
    /// behind just inside C (DUAL_KEEP_PHI). None otherwise.
    pub fn _c_trim_phis(&mut self, w: &V) -> V {
        let st = p05_or_dict(w.g("star"));
        if !p05_in(&w.g("mode"), DUAL_KINDS) || !self.p05_alive(w, &V::s("C")) {
            return V::None;
        }
        let sg = st.g("stage");
        if sg.str_eq("burn") { p05_ftuple(DUAL_BURN_PHI) } else if sg.str_eq("keep") { p05_ftuple(DUAL_KEEP_PHI) } else { V::None }
    }

    /// `def _burn_trim(w, T):`  (reference line 4356)
    /// 2026-11-05 BURN SERVO (scope.md): in DUAL RING's BURN (and KEEP TRIM) the C trim uses _c_trim_phis stations and a
    /// servoed beam share instead of TRIM_P's. -> ship 0's share, or None (not such a trim).
    pub fn _burn_trim(&mut self, w: &V, T: &V) -> V {
        if !T.str_eq("C") || self._c_trim_phis(w).is_none() {
            return V::None;
        }
        let p = self.p05_pps(w, "C");
        let n = self.p05_star_need(w, false).0;
        let phis = self._c_trim_phis(w);
        let mut d0 = neg3(self.p05_trim_param(w, T, 0, &phis).0);
        d0 = div3(d0, np::pymax(norm3(d0), 1e-12));
        let full = 2.0 * F_LASER * DUAL_BURN_POWER * TRIM_RECOIL / np::pymax(p.pt().m, 1e-12);
        let x = dot3(n, d0) / DUAL_BURN_TAU / np::pymax(full, 1e-12);
        V::F(0.5 + 0.5 * np::pymax(-2.0 * DUAL_BURN_SHR, np::pymin(2.0 * DUAL_BURN_SHR, x)))
    }

    /// `def _trim_param(w, T, i, phis=None):`  (reference line 4370)
    /// TRIM DRILL geometry for ship i: (station offset from the moon, aim point on its disk). Frame: R radial out (in
    /// the ring plane), N the ring normal, A = N x R along the orbit.
    pub fn _trim_param(&mut self, w: &V, T: &V, i: &V, phis: &V) -> V {
        let (rel, aim) = self.p05_trim_param(w, T, i.i(), phis);
        tup![V::from(rel), V::from(aim)]
    }

    /// `def team_need(w, T):`  (reference line 4395)
    /// The push moon T needs RIGHT NOW (vector), the direction to get ready for next, and how the burn is gated
    /// ("eff": only where a push pays; "now": burn at once). Orbit shape (size / roundness / tilt) toward its target;
    /// then a fine size trim (the pair's dance needs its distances to ~0.2 %).
    pub fn team_need(&mut self, w: &V, T: &V) -> V {
        if p05_in(&w.g("mode"), STAR_KINDS) && T.str_eq("C") && !w.g("refill_catch").str_eq("C") {
            return self._star_need(w, &V::B(false));
        }
        let fds = p05_or_dict(w.g("feed"));
        if T.str_eq(FEED_SLOT) && fds.g("retro").truthy() && p05_in(&fds.g("phase"), &["sweep", "drop"]) && self.p05_alive(w, T) {
            return self._scoop_drop_need(w, &fds);
        }
        if *T == w.g("refill_catch") && self.p05_alive(w, T) {
            let (r, v) = self.p05_rel(w, T);
            let rn = norm3(r);
            let hv = cross3(r, v);
            let th = cross3(div3(hv, np::pymax(norm3(hv), 1e-12)), div3(r, np::pymax(rn, 1e-9)));
            let home = w.gk("home").get_or(T.clone(), rn).f();
            if dot3(r, v) > 0.0 && rn < 0.97 * home {
                return tup![V::zeros3(), V::from(th), "now"];
            }
            if T.str_eq(FEED_SLOT) && w.g("feed").og("retro").truthy() && rn < 0.9 * home {
                return tup![V::zeros3(), V::from(th), "now"];
            }
            let n_plv = self._plane_n(w, T);
            let thp = if n_plv.is_none() {
                scale3(div3([-r[1], r[0], 0.0], np::pymax(np::hypot2(r[0], r[1]), 1e-9)), if hv[2] >= 0.0 { 1.0 } else { -1.0 })
            } else {
                let s = if dot3(hv, n_plv.v3()) >= 0.0 { 1.0 } else { -1.0 };
                scale3(self._plane_tangent(&n_plv, &V::from(r)).v3(), s)
            };
            let need = sub3(scale3(thp, p05_sqrt(self.part(w, 0).pt().m / rn)), v);
            if norm3(need) < 0.02 {
                w.set("refill_catch", V::None);
                p05_log(w, format!("REFILL: catch complete -- {} caught at the top of its transfer orbit (r {})",
                    T.pystr(), pyfmt::fmt(rn, ".2f")));
                let a = self.moon_dv(w, T);
                let b = self.moon_dv(w, T);
                return tup![a, b, "eff"];
            }
            let nv = V::from(need);
            return tup![nv.clone(), nv, "now"];
        }
        let fd = w.g("feed");
        if fd.truthy() && fd.g("phase").str_eq("flip") && *T == fd.g("imp") {
            return self._feed_need(w, T);
        }
        let p = self.p05_pp(w, T);
        let mu = self.part(w, 0).pt().m + p.pt().m;
        let dv = self.p05_moon_dv(w, T);
        if norm3(dv) > D_SHAPE {
            if GUIDANCE == "planned" && !w.gk("team").g("cls").str_eq("danger") {
                let plan = self._planned_fix(w, T);
                if plan.is_some() {
                    return plan;
                }
            }
            if GUIDANCE == "qlaw" && !w.gk("team").g("cls").str_eq("danger") {
                let plan = self._ql_fix(w, T);
                if plan.is_some() {
                    return plan;
                }
            }
            let dvv = V::from(dv);
            return tup![dvv.clone(), dvv, "eff"];
        }
        let (r, v) = self.p05_rel(w, T);
        let rn = norm3(r);
        let rh = div3([r[0], r[1], 0.0], np::pymax(np::hypot2(r[0], r[1]), 1e-9));
        let th = [-rh[1], rh[0], 0.0];
        if self.size_err(w, T).f() >= SIZE_TOL {
            let vsz = sub3(scale3(th, p05_sqrt(mu * np::pymax(2.0 / rn - 1.0 / self.target_a(w, T).f(), 0.0))), v);
            let vv = V::from(vsz);
            return tup![vv.clone(), vv, "now"];
        }
        tup![V::zeros3(), V::from(th), "now"]
    }
}
