#![allow(unused_imports, unused_variables, unused_mut, unreachable_code)]
use crate::rb::{Api, Rb};
use crate::value::{V, V3};
use crate::consts::*;
use crate::np;
use crate::np::{add3, div3, dot3, neg3, norm3, scale3, sub3};
use crate::pyfmt;
use crate::{dict, list, tup};

// ---------------------------------------------------------------- private helpers (p06_)

/// d[k] += x for a float book (Python int/float + float -> float)
fn p06_addf(d: &V, k: &str, x: f64) {
    let o = d.gk(k).f();
    d.set(k, V::F(o + x));
}
/// d[k] += 1 (keeps an int an int)
fn p06_inc1(d: &V, k: &str) {
    let o = d.gk(k);
    let n = match o { V::I(i) => V::I(i + 1), V::B(b) => V::I(b as i64 + 1), x => V::F(x.f() + 1.0) };
    d.set(k, n);
}
/// w["flash"].append(item); w["flash"] = w["flash"][-4:]
fn p06_flash(w: &V, item: V) {
    let fl = w.gk("flash");
    fl.push(item);
    let s = w.gk("flash").slice(Some(-4), None);
    w.set("flash", s);
}
/// _clip(v, lim) on a typed vector
fn p06_clip(v: V3, lim: f64) -> V3 {
    let n = norm3(v);
    if n > lim { scale3(v, lim / n) } else { v }
}
/// _cross (Python floats: multiply, then subtract)
fn p06_cross(a: V3, b: V3) -> V3 { np::cross3(a, b) }
/// a 3-vector from [cos, sin, 0]-style literal times a scalar: s * np.array(u)
fn p06_rs(s: f64, u: V3) -> V3 { scale3(u, s) }

impl Rb {
    /// _pp(w, nm): the live particle view
    fn p06_pp(&self, w: &V, nm: &V) -> V { self.part(w, self.id_index(w, nm)) }
    /// _rel(w, nm) typed
    fn p06_rel(&self, w: &V, nm: &V) -> (V3, V3) {
        let st = self.part(w, 0).pt();
        let p = self.p06_pp(w, nm).pt();
        (sub3(p.xyz(), st.xyz()), sub3(p.vxyz(), st.vxyz()))
    }
    fn p06_grav(&mut self, w: &V, x: V3) -> V3 { self.grav(w, &V::from(x), &V::None).v3() }

    /// _keepout typed (EXT["keepout"] is always None in Rust)
    fn p06_keepout(&mut self, w: &V) -> f64 { self.part(w, 0).pt().r + STAR_ROUTE }

    fn p06_star_blocks(&mut self, w: &V, a: V3, b: V3) -> bool {
        let st = self.part(w, 0).pt();
        let c = st.xyz();
        let mut d = sub3(b, a);
        let L = norm3(d);
        d = div3(d, np::pymax(L, 1e-9));
        let t = np::clip(dot3(sub3(c, a), d), 0.0, L);
        let q = sub3(add3(a, scale3(d, t)), c);
        dot3(q, q) < st.r * st.r
    }

    /// _route typed: (point, is_waypoint); None as point = "S itself"
    fn p06_route(&mut self, w: &V, x: V3, S: V3) -> (Option<V3>, bool) {
        let st = self.part(w, 0).pt();
        let c = st.xyz();
        let d = sub3(S, x);
        let L = norm3(d);
        if L < 0.5 {
            return (None, false);
        }
        let dh = div3(d, L);
        let t = np::clip(dot3(sub3(c, x), dh), 0.0, L);
        let q = sub3(add3(x, scale3(dh, t)), c);
        let Rs = self.p06_keepout(w);
        if norm3(q) >= Rs || t <= 0.0 || t >= L {
            return (None, false);
        }
        let mut out = if norm3(q) > 1e-6 { q } else { p06_cross(dh, [0.0, 0.0, 1.0]) };
        out = div3(out, np::pymax(norm3(out), 1e-9));
        (Some(add3(c, scale3(scale3(out, Rs), 1.25))), true)
    }

    fn p06_route_round(x: V3, S: V3, c: V3, Rs: f64) -> (Option<V3>, bool) {
        let (mut u1, mut u2) = (sub3(x, c), sub3(S, c));
        let (n1, n2) = (norm3(u1), norm3(u2));
        if n1 < 1e-9 || n2 < 1e-9 {
            return (None, false);
        }
        u1 = div3(u1, n1);
        u2 = div3(u2, n2);
        if dot3(u1, u2) > 0.5 {
            return (None, false);
        }
        let mut mid = add3(u1, u2);
        if norm3(mid) < 0.1 {
            mid = p06_cross(u1, [0.0, 0.0, 1.0]);
            if norm3(mid) < 0.1 {
                mid = p06_cross(u1, [1.0, 0.0, 0.0]);
            }
        }
        mid = div3(mid, norm3(mid));
        (Some(add3(c, scale3(mid, np::pymax(Rs * 1.3, n2)))), true)
    }

    fn p06_avoid(&mut self, w: &V, x: V3, v: Option<V3>) -> V3 {
        let mut a = [0.0; 3];
        let bl = self.bodies(w);
        for b in bl.iter_vec() {
            let nm = b.at(0);
            let c = b.at(1).v3();
            let r = b.at(2).f();
            let k = b.at(5).us();
            let d = sub3(x, c);
            let dist = norm3(d);
            let is_star = nm.str_eq("star");
            let mg = if is_star { AVOID_STAR } else { AVOID };
            if dist < r + mg {
                let s = 2.0 * A_SHIP * (1.0 - np::pymax(dist - r, 0.0) / mg);
                a = add3(a, div3(scale3(d, s), np::pymax(dist, 1e-9)));
            }
            let v = match v { Some(v) if !is_star => v, _ => continue };
            let u = sub3(v, self.part(w, k).pt().vxyz());
            let uu = dot3(u, u);
            if uu < 1e-12 {
                continue;
            }
            let tca = -dot3(d, u) / uu;
            if 0.0 < tca && tca < 0.6 {
                let miss = add3(d, scale3(u, tca));
                let mn = norm3(miss);
                if mn < r + mg {
                    let mut side = if mn > 1e-6 { div3(miss, mn) } else { p06_cross(u, [0.0, 0.0, 1.0]) };
                    side = div3(side, np::pymax(norm3(side), 1e-9));
                    a = add3(a, scale3(sub3(side, div3(scale3(u, 0.5), uu.sqrt())), A_SHIP));
                }
            }
        }
        a
    }

    fn p06_fall_guard(&mut self, w: &V, x: V3, v: V3) -> Option<V3> {
        let st = self.part(w, 0).pt();
        let (xs, vs) = (st.xyz(), st.vxyz());
        let (r, u) = (sub3(x, xs), sub3(v, vs));
        let rn = norm3(r);
        if dot3(r, u) >= 0.0 {
            return None;
        }
        let mu = st.m;
        let hv = p06_cross(r, u);
        let h2 = dot3(hv, hv);
        let E = 0.5 * dot3(u, u) - mu / rn;
        let e = np::pymax(0.0, 1.0 + 2.0 * E * h2 / (mu * mu)).sqrt();
        let q = h2 / (mu * (1.0 + e));
        if q >= self.p06_keepout(w) - STAR_ROUTE + STAR_SAFE {
            return None;
        }
        let rh = div3(r, rn);
        let tang = sub3(u, scale3(rh, dot3(u, rh)));
        let tn = norm3(tang);
        let th = if tn > 1e-9 {
            div3(tang, tn)
        } else {
            div3(p06_cross(rh, [0.0, 0.0, 1.0]), np::pymax(norm3(p06_cross(rh, [0.0, 0.0, 1.0])), 1e-9))
        };
        let a = add3(th, scale3(rh, 0.5));
        Some(scale3(div3(a, norm3(a)), A_SHIP))
    }

    /// the station-keeping flight shared by _farm_step / _beam_follow / _herd_step: the route, the avoid, the fall
    /// guard (returns the acceleration). `g_s` = grav at S (callers evaluate it where Python does).
    fn p06_fly(&mut self, w: &V, x: V3, v: V3, S: V3, vS: V3, aS: Option<V3>) -> V3 {
        let (P, via) = self.p06_route(w, x, S);
        let P = P.unwrap_or(S);
        let mut a = if via {
            div3(sub3(p06_clip(scale3(sub3(P, x), K_POS), V_CLOSE), v), TAU_V)
        } else {
            let lhs = div3(sub3(add3(vS, p06_clip(scale3(sub3(S, x), K_POS), V_CLOSE)), v), TAU_V);
            let aS = match aS { Some(a) => a, None => self.p06_grav(w, S) };
            let gx = self.p06_grav(w, x);
            self.trv("grav", &gx);
            add3(lhs, sub3(aS, gx))
        };
        let av = self.p06_avoid(w, x, Some(v));
        self.trv("_avoid", &av);
        a = p06_clip(add3(a, av), A_SHIP);
        if let Some(fg) = self.p06_fall_guard(w, x, v) {
            a = fg;
        }
        a
    }

    fn p06_kick(p: &V, a: V3, h: f64) {
        p.pmut(|q| {
            q.vx += a[0] * h;
            q.vy += a[1] * h;
            q.vz += a[2] * h;
        });
    }

    fn p06_light_push(&mut self, w: &V, nm: &V, J: V3, heat: f64, recoil: f64) -> (f64, f64) {
        let p = self.p06_pp(w, nm);
        let Jm = norm3(J);
        if Jm <= 0.0 {
            return (0.0, 0.0);
        }
        let pm = p.pt().m;
        let dv = div3(scale3(J, recoil), pm);
        p.pmut(|q| {
            q.vx += dv[0];
            q.vy += dv[1];
            q.vz += dv[2];
        });
        let heatd = w.gk("heat");
        let h0 = heatd.get_or(nm.clone(), 0.0).f();
        let pm = p.pt().m;
        heatd.set(nm.clone(), V::F(h0 + heat * HEAT_FRAC * 0.5 * Jm * V_EJ / (HEAT_C * pm)));
        (Jm, 0.0)
    }

    fn p06_ablate(&mut self, w: &V, nm: &V, J: V3, recoil: f64, spray: f64, jet: &V, cone: &V) -> (f64, f64) {
        let p = self.p06_pp(w, nm);
        let mut J = J;
        let mut Jm = norm3(J);
        if Jm <= 0.0 {
            return (0.0, 0.0);
        }
        let mut dm = Jm / V_EJ;
        let pm = p.pt().m;
        if dm > 0.9 * pm {
            dm = 0.9 * pm;
            J = scale3(J, dm * V_EJ / Jm);
            Jm = dm * V_EJ;
        }
        let m0 = p.pt().m;
        let m1 = m0 - dm;
        let dv = div3(scale3(J, recoil), m1);
        p.pmut(|q| {
            q.vx += dv[0];
            q.vy += dv[1];
            q.vz += dv[2];
            q.m = m1;
            q.r = q.r * (m1 / m0).powf(1.0 / 3.0);
        });
        let heatd = w.gk("heat");
        let h0 = heatd.get_or(nm.clone(), 0.0).f();
        heatd.set(nm.clone(), V::F(h0 + HEAT_FRAC * 0.5 * Jm * V_EJ / (HEAT_C * m1)));
        let carry = w.gk("carry");
        let n = dm / GRAIN_MASS + carry.get_or(nm.clone(), 0.0).f();
        let ni = n.trunc() as i64;
        carry.set(nm.clone(), V::F(n - ni as f64));
        if ni > 0 {
            let pt = p.pt();
            let (x, v) = (pt.xyz(), pt.vxyz());
            let ejd: V3 = if jet.is_some() { jet.v3() } else { div3(scale3(J, spray), Jm) };
            let cs = if cone.is_none() { V::F(EJ_COS) } else { cone.clone() };
            let ej = np::pymax(EJ_SPEED, PLUME_ESC_K * (2.0 * pt.m / np::pymax(pt.r, 1e-6)).sqrt());
            let csf = cs.f();
            let tag = self._tag(nm);
            w.gk("emit").push(tup![x, v, ejd, pt.r, V::I(ni), cs, ej / (0.5 * (1.0 + csf)), tag]);
        }
        p06_addf(w, "dm_total", dm);
        p06_addf(w, "ring_mass", dm);
        (Jm, dm)
    }

    fn p06_star_push(&mut self, w: &V, J: V3) -> (f64, f64) {
        let st = self.part(w, 0);
        let Jm = norm3(J);
        if Jm <= 0.0 {
            return (0.0, 0.0);
        }
        let dm = Jm / V_EJ_STAR;
        let m1 = st.pt().m - dm;
        let dv = div3(J, m1);
        st.pmut(|q| {
            q.vx += dv[0];
            q.vy += dv[1];
            q.vz += dv[2];
            q.m = m1;
        });
        let n = (dm / GRAIN_MASS).trunc() as i64;
        if n > 0 {
            let pt = st.pt();
            let (x, v) = (pt.xyz(), pt.vxyz());
            w.gk("emit").push(tup![x, v, div3(neg3(J), Jm), pt.r, V::I(n), EJ_COS,
                                   V_EJ_STAR / (0.5 * (1.0 + EJ_COS)), V::I(5)]);
        }
        p06_addf(w, "dm_total", dm);
        p06_addf(w, "ring_mass", dm);
        (Jm, dm)
    }

    /// _herd_fire with max_r as Option<f64>
    fn p06_herd_fire(&mut self, w: &V, sn: &V, max_r: Option<f64>) {
        let t = self.sim_t(w);
        let st = self.part(w, 0);
        let hd = w.gk("herd");
        let s = w.gk("ships").gk(sn.clone());
        if !w.gk("ids").contains(sn) {
            return;
        }
        let stp = st.pt();
        let (xs, vs) = (stp.xyz(), stp.vxyz());
        let x = self.p06_pp(w, sn).pt().xyz();
        let dv = hd.gk("dv").v3();
        let dvn = norm3(dv);
        if dvn < HERD_DV_MIN || s.get_or("reload", 0.0).f() > t {
            return;
        }
        for nk in w.gk("nukes").values() {
            if nk.g("star_push").truthy() && nk.g("ship") == *sn {
                return;
            }
        }
        if let Some(mr) = max_r {
            if norm3(sub3(x, xs)) > mr {
                return;
            }
        }
        let pdir = div3(dv, dvn);
        let side = div3(sub3(x, xs), np::pymax(norm3(sub3(x, xs)), 1e-9));
        let cosang = dot3(side, neg3(pdir));
        if cosang < HERD_FIRE_COS {
            return;
        }
        let Jw = np::pymin(stp.m * dvn * HERD_SHARE / cosang, STAR_LIFT_J);
        let fp = 0.5;
        let Pb = add3(xs, scale3(side, stp.r));
        let mut aim = sub3(Pb, x);
        aim = div3(aim, np::pymax(norm3(aim), 1e-9));
        let vn = add3(vs, scale3(aim, NUKE_V));
        let xn = add3(x, scale3(scale3(aim, 2.0), SHIP_R + NUKE_R));
        p06_inc1(w, "n_nuke");
        let nm = format!("nuke{}", w.gk("n_nuke").pystr());
        self.sim_add(w, NUKE_M, NUKE_R, xn, vn);
        w.gk("ids").push(nm.as_str());
        w.gk("nukes").set(nm.as_str(), dict! {"target" => "star", "Jfull" => Jw / fp, "t0" => t, "prev" => V::None,
            "fuse" => 0.0, "near" => 0.03, "star_push" => true, "ship" => sn.clone()});
        s.set("reload", V::F(t + NUKE_RELOAD));
        p06_inc1(&hd, "shots");
        let stm = st.pt().m;
        w.gk("log").push(format!("STAR HERD: {} drops heavy charge {} on the far side (push {} toward home, {} on line)",
            sn.pystr(), nm, pyfmt::fmt(Jw / stm, ".4f"), pyfmt::fmt(cosang, ".2f")));
    }

    // ================================================================ the ported functions

    /// `def _sky_frac(R, d):`  (reference line 4452)
    /// Fraction of a blast's sky covered by a sphere of radius R at distance d (1/2 at contact).
    pub fn _sky_frac(&mut self, R: &V, d: &V) -> V {
        V::F(p06_sky_frac(R.f(), d.f()))
    }

    /// `def light_push(w, nm, J, heat=1.0, recoil=1.0):`  (reference line 4459)
    pub fn light_push(&mut self, w: &V, nm: &V, J: &V, heat: &V, recoil: &V) -> V {
        self.tr("light_push", w);
        let (a, b) = self.p06_light_push(w, nm, J.v3(), heat.f(), recoil.f());
        tup![a, b]
    }

    /// `def laser_push(w, nm, J, heat=1.0, recoil=1.0, spray=-1.0, jet=None, cone=None):`  (reference line 4476)
    pub fn laser_push(&mut self, w: &V, nm: &V, J: &V, heat: &V, recoil: &V, spray: &V, jet: &V, cone: &V) -> V {
        self.tr("laser_push", w);
        let Jv = J.v3();
        let (Ja, dma) = self.p06_ablate(w, nm, scale3(Jv, LASER_ABL), recoil.f(), spray.f(), jet, cone);
        if !w.gk("ids").contains(nm) {
            return tup![Ja, dma];
        }
        let (Jl, _) = self.p06_light_push(w, nm, scale3(Jv, 1.0 - LASER_ABL), heat.f(), recoil.f());
        tup![Ja + Jl, dma]
    }

    /// `def ablate(w, nm, J, recoil=1.0, spray=-1.0, jet=None, cone=None):`  (reference line 4486)
    pub fn ablate(&mut self, w: &V, nm: &V, J: &V, recoil: &V, spray: &V, jet: &V, cone: &V) -> V {
        self.tr("ablate", w);
        let (a, b) = self.p06_ablate(w, nm, J.v3(), recoil.f(), spray.f(), jet, cone);
        tup![a, b]
    }

    /// `def shatter(w, nm, J, e_spec):`  (reference line 4522)
    pub fn shatter(&mut self, w: &V, nm: &V, J: &V, e_spec: &V) -> V {
        self.tr("shatter", w);
        let Jv = J.v3();
        let e_spec = e_spec.f();
        w.set("demo_ok_t", V::F(self.sim_t(w) + DEMO_COOL));
        let k = self.id_index(w, nm);
        let p = self.part(w, k);
        let pt = p.pt();
        let m = pt.m;
        let (x, v) = (pt.xyz(), pt.vxyz());
        let v1 = add3(v, div3(Jv, m));
        let n = (m / GRAIN_MASS).trunc() as i64;
        let vf = (2.0 * np::pymax(e_spec - Q_STAR, 1e-6)).sqrt();
        let Jn = norm3(Jv);
        let tag = self._tag(nm);
        w.gk("emit").push(tup![x, v1, div3(Jv, np::pymax(Jn, 1e-30)), pt.r, V::I(n), -1.0, vf, tag]);
        let k2 = self.id_index(w, nm);
        self.sim_remove(w, k2);
        w.gk("ids").remove_item(nm);
        w.gk("heat").pop(nm.clone());
        p06_addf(w, "dm_total", m);
        p06_addf(w, "ring_mass", m);
        let ns = w.get_or("n_shatter", V::I(0));
        w.set("n_shatter", match ns { V::I(i) => V::I(i + 1), x => V::F(x.f() + 1.0) });
        p06_flash(w, tup![x, self.sim_t(w), 3.0 * J_NUKE_MAX]);
        let m0 = w.gk("mass0").get_or(nm.clone(), m).f();
        w.gk("log").push(format!("SHATTERED: {} ({} % of its start mass) took {} per unit mass > strength {} -> {} grains, fragments fly at ~{}",
            nm.pystr(), pyfmt::fmt(m / m0 * 100.0, ".0f"), pyfmt::fmt(e_spec, ".2f"), pyfmt::repr_f(Q_STAR), n,
            pyfmt::fmt(vf, ".2f")));
        // NOTE (faithful): Python's `p` is a ctypes view into the particle buffer; after sim.remove() that slot holds
        // the NEXT particle (or the stale removed one when it was the last) -> p.r below reads exactly that.
        let n_after = self.sim_n(w);
        let pr_after = if k < n_after { self.part(w, k).pt().r } else { pt.r };
        for (_dn, dk) in w.gk("nukes").items() {
            if dk.g("deflect").truthy() && dk.g("target") == *nm && dk.g("go").is_none() {
                let t = self.sim_t(w);
                dk.upd(&[("go", V::F(t)), ("dv", V::F(DEFLECT_K * (Jn / m + vf))), ("R", V::F(DEFLECT_R * pr_after))]);
            }
        }
        V::None
    }

    /// `def detonate(w, nm, pos, why):`  (reference line 4549)
    pub fn detonate(&mut self, w: &V, nm: &V, pos: &V, why: &V) -> V {
        self.tr("detonate", w);
        let nk = w.gk("nukes").pop(nm.clone());
        if w.gk("ids").contains(nm) {
            let k = self.id_index(w, nm);
            self.sim_remove(w, k);
            w.gk("ids").remove_item(nm);
        }
        if nk.is_none() {
            return V::None;
        }
        let posv = pos.v3();
        let mut hits: Vec<String> = Vec::new();
        if nk.g("Jset").truthy() && w.gk("ids").contains(&nk.g("target")) {
            let pT = self.p06_pp(w, &nk.gk("target")).pt();
            let dT = norm3(sub3(pT.xyz(), posv));
            if dT <= pT.r + FUSE_NEAR {
                let jset = nk.gk("Jset");
                let sf = p06_sky_frac(pT.r, dT);
                nk.set("Jfull", V::F(jset.f() / np::pymax(sf, 1e-6)));
            }
        }
        let st0 = self.part(w, 0).pt();
        let sc = st0.xyz();
        let mut p0 = posv;
        let rr = sub3(p0, sc);
        let rn = norm3(rr);
        if rn < st0.r + 0.005 {
            p0 = add3(sc, scale3(div3(rr, np::pymax(rn, 1e-9)), st0.r + 0.005));
        }
        let bl = self.bodies(w);
        let bl = bl.slice(Some(1), None);
        for b in bl.iter_vec() {
            let bn = b.at(0);
            let c = b.at(1).v3();
            let r = b.at(2).f();
            let m = b.at(3).f();
            let d = sub3(c, posv);
            let dist = norm3(d);
            if self.p06_star_blocks(w, p0, c) {
                continue;
            }
            let J = nk.gk("Jfull").f() * p06_sky_frac(r, dist);
            if J > 1e-12 {
                let e_spec = 0.5 * J * V_EJ / m;
                if e_spec > Q_STAR {
                    self.shatter(w, &bn, &V::from(scale3(div3(d, np::pymax(dist, 1e-9)), J)), &V::F(e_spec));
                    hits.push(format!("{} SHATTERED", bn.pystr()));
                    continue;
                }
                let (Jm, dm) = self.p06_ablate(w, &bn, scale3(div3(d, np::pymax(dist, 1e-9)), J), 1.0, -1.0, &V::None, &V::None);
                let bm1 = self.p06_pp(w, &bn).pt().m;
                let bm2 = self.p06_pp(w, &bn).pt().m;
                hits.push(format!("{} dv {} (mass -{} %, {} off its surface)", bn.pystr(), pyfmt::fmt(Jm / bm1, ".3f"),
                    pyfmt::fmt(dm / (bm2 + dm) * 100.0, ".1f"), pyfmt::fmt(dist - r, ".3f")));
                let team = w.gk("team");
                if bn == team.gk("target") {
                    p06_addf(&team, "J", Jm);
                    p06_addf(&team, "dm", dm);
                }
            }
        }
        if nk.g("star_push").truthy() {
            let st = self.part(w, 0);
            let stp = st.pt();
            let dd = sub3(stp.xyz(), posv);
            let dist = norm3(dd);
            if dist <= stp.r + FUSE + 0.12 {
                let J = scale3(scale3(div3(dd, np::pymax(dist, 1e-9)), nk.gk("Jfull").f()), p06_sky_frac(stp.r, dist));
                let (Jm, dm) = self.p06_star_push(w, J);
                let hd = w.g("herd");
                if hd.truthy() {
                    p06_addf(&hd, "J", Jm);
                    p06_addf(&hd, "dm", dm);
                }
                let sm1 = st.pt().m;
                let sm2 = st.pt().m;
                hits.push(format!("STAR PUSH dv {} (star mass -{} %)", pyfmt::fmt(Jm / sm1, ".4f"),
                    pyfmt::fmt(dm / (sm2 + dm) * 100.0, ".3f")));
            } else {
                hits.push("STAR PUSH MISS (blast not at the star)".to_string());
            }
        }
        if nk.g("star_lift").truthy() {
            let stp = self.part(w, 0).pt();
            let dist = norm3(sub3(posv, stp.xyz()));
            if dist <= stp.r + FUSE + 0.12 {
                let slot = self.lift_star(w, &nk.g("slot"), pos);
                hits.push(if slot.truthy() { format!("STAR LIFT -> {}", slot.pystr()) } else { "STAR LIFT failed (no free slot)".to_string() });
            } else {
                hits.push("STAR LIFT MISS (blast not at the star)".to_string());
            }
        }
        if nk.g("deflect").truthy() && nk.g("dv").truthy() {
            w.set("grain_blast", tup![posv, nk.gk("dv").f(), nk.gk("R").f()]);
            hits.push(format!("BLAST WAVE on the debris (dv {}, radius {})", pyfmt::fmt(nk.gk("dv").f(), ".3f"),
                pyfmt::fmt(nk.gk("R").f(), ".3f")));
        }
        let t = self.sim_t(w);
        p06_flash(w, tup![posv, t, nk.gk("Jfull")]);
        p06_inc1(w, "n_det");
        if hits.is_empty() || why.as_str().starts_with("timer") {
            p06_inc1(w, "n_miss");
        }
        let tail = if !hits.is_empty() { hits.join("; ") } else { "nothing near -- MISS".to_string() };
        w.gk("log").push(format!("NUKE {} {}: {}", nm.pystr(), why.pystr(), tail));
        V::None
    }

    /// `def wreck(w, sn, other):`  (reference line 4619)
    pub fn wreck(&mut self, w: &V, sn: &V, other: &V) -> V {
        self.tr("wreck", w);
        if !w.gk("ids").contains(sn) {
            return V::None;
        }
        let p = self.p06_pp(w, sn);
        let t = self.sim_t(w);
        p06_flash(w, tup![p.pt().xyz(), t, 2e-7]);
        let k = self.id_index(w, sn);
        self.sim_remove(w, k);
        w.gk("ids").remove_item(sn);
        let s = w.gk("ships").gk(sn.clone());
        let t = self.sim_t(w);
        s.upd(&[("laser", V::B(false)), ("beam", V::None), ("a", V::zeros3()), ("dead_until", V::F(t + SHIP_REBUILD))]);
        p06_inc1(w, "n_wreck");
        w.gk("log").push(format!("WRECK {} hit {} (toy rule 2: a new one in {} sim units)", sn.pystr(), other.pystr(),
            pyfmt::fmt(SHIP_REBUILD, ".0f")));
        V::None
    }

    /// `def _spring_accel(w, x, v, S, vS, aS, T):`  (reference line 4635)
    pub fn _spring_accel(&mut self, w: &V, x: &V, v: &V, S: &V, vS: &V, aS: &V, T: &V) -> V {
        let (xv, vv, mut Sv, vSv, aSv) = (x.v3(), v.v3(), S.v3(), vS.v3(), aS.v3());
        let (P, via) = self.p06_route(w, xv, Sv);
        let P = P.unwrap_or(Sv);
        let fd = w.g("feed");
        let fd = if fd.truthy() { fd } else { V::new_dict() };
        let sub = fd.g("sub");
        if fd.g("style").str_eq("plunge") && *T == fd.g("imp")
            && (sub.str_eq("plunge") || sub.str_eq("oberth") || sub.str_eq("guide")) {
            // Python: P, via = S, True (not read afterwards)
            let g = self.p06_grav(w, xv);
            let a = add3(div3(sub3(add3(vSv, p06_clip(scale3(sub3(Sv, xv), K_POS), V_CLOSE)), vv), TAU_V), sub3(aSv, g));
            return V::from(p06_clip(a, A_SHIP));
        }
        if !via {
            let q = self.p06_pp(w, T).pt();
            let (S2, _) = Self::p06_route_round(xv, Sv, q.xyz(), q.r + AVOID + 0.06);
            if let Some(s2) = S2 {
                Sv = s2;
            }
        }
        let a = if via {
            div3(sub3(p06_clip(scale3(sub3(P, xv), K_POS), V_CLOSE), vv), TAU_V)
        } else {
            let g = self.p06_grav(w, xv);
            add3(div3(sub3(add3(vSv, p06_clip(scale3(sub3(Sv, xv), K_POS), V_CLOSE)), vv), TAU_V), sub3(aSv, g))
        };
        V::from(p06_clip(a, A_SHIP))
    }

    /// `def _clip(v, lim):`  (reference line 4652)
    pub fn _clip(&mut self, v: &V, lim: &V) -> V {
        let vv = v.v3();
        let lim = lim.f();
        let n = norm3(vv);
        if n > lim { V::from(scale3(vv, lim / n)) } else { v.clone() }
    }

    /// `def _avoid(w, x, v=None):`  (reference line 4657)
    pub fn _avoid(&mut self, w: &V, x: &V, v: &V) -> V {
        let vo = if v.is_none() { None } else { Some(v.v3()) };
        V::from(self.p06_avoid(w, x.v3(), vo))
    }

    /// `def _keepout(w):`  (reference line 4685)
    pub fn _keepout(&mut self, w: &V) -> V {
        V::F(self.p06_keepout(w))
    }

    /// `def _star_blocks(w, a, b):`  (reference line 4692)
    pub fn _star_blocks(&mut self, w: &V, a: &V, b: &V) -> V {
        V::B(self.p06_star_blocks(w, a.v3(), b.v3()))
    }

    /// `def _route(w, x, S):`  (reference line 4703)
    pub fn _route(&mut self, w: &V, x: &V, S: &V) -> V {
        let (P, via) = self.p06_route(w, x.v3(), S.v3());
        match P { Some(p) => tup![p, via], None => tup![S.clone(), via] }
    }

    /// `def _route_round(x, S, c, Rs):`  (reference line 4723)
    pub fn _route_round(&mut self, x: &V, S: &V, c: &V, Rs: &V) -> V {
        let (P, via) = Self::p06_route_round(x.v3(), S.v3(), c.v3(), Rs.f());
        match P { Some(p) => tup![p, via], None => tup![S.clone(), via] }
    }

    /// `def _fall_guard(w, x, v):`  (reference line 4742)
    pub fn _fall_guard(&mut self, w: &V, x: &V, v: &V) -> V {
        match self.p06_fall_guard(w, x.v3(), v.v3()) { Some(a) => V::from(a), None => V::None }
    }

    /// `def _farm_step(w, h):`  (reference line 4767)
    pub fn _farm_step(&mut self, w: &V, h: &V) -> V {
        self.tr("_farm_step", w);
        let h = h.f();
        let f = w.g("farm");
        if w.g("sim").is_none() || f.is_none() {
            self._mode_set(w, &V::s(MODE_NORMAL), &V::None);
            return V::None;
        }
        let st = self.part(w, 0);
        if !w.gk("ids").contains(&f.g("launcher")) {
            let ids = w.gk("ids");
            let alive: Vec<&str> = SHIPS.iter().copied().filter(|sn| ids.contains_str(sn)).collect();
            if alive.is_empty() {
                return V::None;
            }
            f.set("launcher", alive[0]);
        }
        let launcher = f.gk("launcher");
        let phase = f.get_or("phase", "launch");
        for (si, sn0) in SHIPS.iter().enumerate() {
            let sn = V::s(sn0);
            let s = w.gk("ships").gk(sn.clone());
            if !w.gk("ids").contains(&sn) {
                continue;
            }
            let p = self.p06_pp(w, &sn);
            let pt = p.pt();
            let (x, v) = (pt.xyz(), pt.vxyz());
            if sn == launcher && phase.str_eq("launch") {
                let phi = f.get_or("phi", 0.0).f();
                let rs = FARM_STATION_R;
                let stp = st.pt();
                let om = (np::pymax(stp.m, 1e-9) / rs.powf(3.0)).sqrt();
                let t = self.sim_t(w);
                let ang = phi + om * (t - f.gk("t0").f());
                let S = add3(stp.xyz(), p06_rs(rs, [ang.cos(), ang.sin(), 0.0]));
                let vc = (np::pymax(stp.m, 1e-9) / rs).sqrt();
                let vS = add3(stp.vxyz(), p06_rs(vc, [-ang.sin(), ang.cos(), 0.0]));
                let aS = self.p06_grav(w, S);
                let a = self.p06_fly(w, x, v, S, vS, Some(aS));
                Self::p06_kick(&p, a, h);
                s.set("a", V::from(a));
                s.set("laser", false);
                s.set("beam", V::None);
                let off = norm3(sub3(x, S));
                let mut safe = true;
                if f.g("retro").truthy() {
                    let t = self.sim_t(w);
                    if t >= f.get_or("safe_next", -1.0).f() {
                        f.set("safe_next", V::F(t + RETRO_LIFT_EVERY));
                        let slot = f.gk("slot");
                        let tgt = self.lift_target(w, &slot);
                        let npl = self._plane_n(w, &slot);
                        let lp = self._lift_phase(w, &tgt, &V::F(-1.0), &V::B(true), &npl);
                        f.set("safe_clr", lp.at(1));
                        if f.gk("safe_clr").f() < RETRO_LIFT_CLEAR && !f.g("waited").truthy() {
                            f.set("waited", true);
                            w.gk("log").push(format!("RETRO LIFT of {}: no safe crossing of the moons' lanes now (clear {}) -- waiting",
                                f.gk("slot").pystr(), pyfmt::fmt(f.gk("safe_clr").f(), "+.2f")));
                        }
                    }
                    safe = f.get_or("safe_clr", -9.9).f() >= RETRO_LIFT_CLEAR;
                }
                if safe && off < 2.0 * FIRE_TOL && !w.gk("nukes").values().iter().any(|nk| nk.g("star_lift").truthy()) {
                    let stp = st.pt();
                    let mut aim = sub3(stp.xyz(), x);
                    let an = norm3(aim);
                    if an > 1e-9 {
                        aim = div3(aim, an);
                        p06_inc1(w, "n_nuke");
                        let nm = format!("nuke{}", w.gk("n_nuke").pystr());
                        let vn = add3(stp.vxyz(), scale3(aim, NUKE_V));
                        let xn = add3(x, scale3(scale3(aim, 2.0), SHIP_R + NUKE_R));
                        self.sim_add(w, NUKE_M, NUKE_R, xn, vn);
                        w.gk("ids").push(nm.as_str());
                        let t = self.sim_t(w);
                        w.gk("nukes").set(nm.as_str(), dict! {"target" => "star", "Jfull" => STAR_LIFT_J, "t0" => t,
                            "prev" => V::None, "fuse" => FUSE, "near" => 0.03, "star_lift" => true, "slot" => f.gk("slot")});
                        f.set("phase", "shot");
                        f.set("nuke", nm.as_str());
                        s.set("reload", V::F(t + NUKE_RELOAD));
                        w.gk("log").push(format!("REFILL: heavy charge {} launched by {} at the star ({} off station, yield x{})",
                            nm, sn0, pyfmt::fmt(off, ".2f"), pyfmt::fmt(STAR_LIFT_J / J_NUKE_MAX, ".0f")));
                    }
                }
                continue;
            }
            let wv = self.wanted_vel(w, &V::from(x), &V::F(R_PARK + R_PARK_STEP * si as f64), &V::F(pt.m)).v3();
            let dvp = sub3(wv, v);
            let mut a = if norm3(dvp) > PARK_DEAD { p06_clip(div3(dvp, TAU_V), A_SHIP) } else { [0.0; 3] };
            let av = self.p06_avoid(w, x, Some(v));
            a = p06_clip(add3(a, av), A_SHIP);
            if let Some(fg) = self.p06_fall_guard(w, x, v) {
                a = fg;
            }
            Self::p06_kick(&p, a, h);
            s.set("a", V::from(a));
            s.set("laser", false);
            s.set("beam", V::None);
        }
        V::None
    }

    /// `def _rosette_step(w, h):`  (reference line 4855)
    pub fn _rosette_step(&mut self, w: &V, h: &V) -> V {
        self.tr("_rosette_step", w);
        let hf = h.f();
        if !w.gk("ids").contains_str("A") {
            for sn in SHIPS {
                let ships = w.gk("ships");
                if ships.has(*sn) {
                    let s = ships.gk(*sn);
                    s.set("laser", false);
                    s.set("beam", V::None);
                }
            }
            return V::None;
        }
        let stp = self.part(w, 0).pt();
        let sx = stp.xyz();
        let sv = stp.vxyz();
        let A = self.p06_pp(w, &V::s("A")).pt();
        let ra = sub3(A.xyz(), sx);
        let va = sub3(A.vxyz(), sv);
        let rA = np::pymax(norm3(ra), 1e-9);
        let omA = (ra[0] * va[1] - ra[1] * va[0]) / (rA * rA);
        let ta = ra[1].atan2(ra[0]);
        for (i, sn0) in SHIPS.iter().enumerate() {
            let sn = V::s(sn0);
            let s = w.gk("ships").gk(sn.clone());
            if !w.gk("ids").contains(&sn) {
                continue;
            }
            let T = V::s(["B", "C"][i]);
            if !w.gk("ids").contains(&T) {
                s.set("laser", false);
                s.set("beam", V::None);
                continue;
            }
            let q = self.p06_pp(w, &T).pt();
            let (xT, vT) = (q.xyz(), q.vxyz());
            let (rel, vrel) = (sub3(xT, sx), sub3(vT, sv));
            let rT = np::pymax(np::hypot2(rel[0], rel[1]), 1e-9);
            let rhat = [rel[0] / rT, rel[1] / rT, 0.0];
            let that = [-rhat[1], rhat[0], 0.0];
            let (vr, vt) = (dot3(vrel, rhat), dot3(vrel, that));
            let ang = ta + ROSETTE_ANG * (if i == 0 { 1.0 } else { 2.0 });
            let mut e = np::pymod(rel[1].atan2(rel[0]) - ang + std::f64::consts::PI, 2.0 * std::f64::consts::PI) - std::f64::consts::PI;
            e *= if omA >= 0.0 { 1.0 } else { -1.0 };
            let r_des = ROSETTE_A * (1.0 + np::pymax(-ROSETTE_R_OFF, np::pymin(ROSETTE_R_OFF, ROSETTE_K_PHASE_R * e)));
            let vr_des = np::pymax(-ROSETTE_VR_MAX, np::pymin(ROSETTE_VR_MAX, ROSETTE_K_RAD * (r_des - rT)));
            let vt_des = (stp.m / rT).sqrt().copysign(if omA != 0.0 { omA } else { 1.0 });
            let inner = add3(scale3(rhat, vr_des - vr), scale3(that, vt_des - vt));
            let acc = sub3(scale3(inner, self.ROSETTE_KP),
                           [0.0, 0.0, self.ROSETTE_KD * vrel[2] + self.ROSETTE_KP * rel[2]]);
            let dv = p06_clip(scale3(acc, hf), ROSETTE_DV_LIMIT);
            let d0 = scale3(that, if omA >= 0.0 { 1.0 } else { -1.0 });
            self._beam_follow(w, h, &sn, &T, &V::from(dv), &V::from(d0), &V::None);
        }
        V::None
    }

    /// `def _beam_follow(w, h, sn, T, dv, d0=None, fire=None):`  (reference line 4902)
    pub fn _beam_follow(&mut self, w: &V, h: &V, sn: &V, T: &V, dv: &V, d0: &V, fire: &V) -> V {
        self.tr("_beam_follow", w);
        let h = h.f();
        let dvv = dv.v3();
        let s = w.gk("ships").gk(sn.clone());
        let sp = self.p06_pp(w, sn);
        let spt = sp.pt();
        let (x, v) = (spt.xyz(), spt.vxyz());
        let q = self.p06_pp(w, T);
        let qt = q.pt();
        let (xT, vT) = (qt.xyz(), qt.vxyz());
        let needn = norm3(dvv);
        let d0v = if d0.is_none() { div3(vT, np::pymax(norm3(vT), 1e-9)) } else { d0.v3() };
        let d = if needn > 1e-9 { div3(dvv, needn) } else { d0v };
        let S = sub3(xT, scale3(d, D_STAND));
        let vS = vT;
        let aS = self.p06_grav(w, S);
        self.trv("grav", &aS);
        let a = self.p06_fly(w, x, v, S, vS, Some(aS));
        self.trv("beam_a", &[a[0], a[1], a[2], h]);
        Self::p06_kick(&sp, a, h);
        s.set("a", V::from(a));
        let fire_b = if fire.is_none() {
            needn > (if s.gk("laser").truthy() { 0.0006 } else { 0.0040 })
        } else {
            fire.truthy()
        };
        let fire_out;
        if fire_b {
            let qm = q.pt().m;
            self.laser_push(w, T, &V::from(scale3(dvv, qm)), &V::F(1.0), &V::F(1.0), &V::F(-1.0), &V::None, &V::None);
            let f = sub3(xT, x);
            let fn_ = np::pymax(norm3(f), 1e-9);
            let qr = q.pt().r;
            s.set("beam", V::from(sub3(xT, scale3(div3(f, fn_), qr))));
            s.set("pw", 1.0);
            fire_out = true;
        } else {
            fire_out = false;
        }
        s.set("laser", fire_out);
        if !fire_out {
            s.set("beam", V::None);
        }
        V::None
    }

    /// `def star_push(w, J):`  (reference line 4945)
    pub fn star_push(&mut self, w: &V, J: &V) -> V {
        self.tr("star_push", w);
        let (a, b) = self.p06_star_push(w, J.v3());
        tup![a, b]
    }

    /// `def _herd_update(w):`  (reference line 4966)
    pub fn _herd_update(&mut self, w: &V) -> V {
        let t = self.sim_t(w);
        let st = self.part(w, 0);
        let mut ms = Vec::new();
        for nm in w.gk("ids").iter_vec() {
            if nm.str_eq("star") || self.kind(&nm).str_eq("moon") {
                ms.push(self.p06_pp(w, &nm).pt());
            }
        }
        let Ms = np::py_sum(&ms.iter().map(|p| p.m).collect::<Vec<_>>());
        // builtin sum(): 0 + a0 + a1 + ... elementwise (0 + a0 == a0)
        let mut sx = [0.0f64; 3];
        let mut sv = [0.0f64; 3];
        for (j, p) in ms.iter().enumerate() {
            let px = scale3(p.xyz(), p.m);
            let pv = scale3(p.vxyz(), p.m);
            if j == 0 { sx = add3([0.0; 3], px); sv = add3([0.0; 3], pv); } else { sx = add3(sx, px); sv = add3(sv, pv); }
        }
        if ms.is_empty() { panic!("ZeroDivisionError: float division by zero"); }
        let x = div3(sx, Ms);
        let v = div3(sv, Ms);
        let (d, vn) = (norm3(x), norm3(v));
        if w.g("mode").str_eq(MODE_FARM) {
            return V::B(false);
        }
        let mut hd = w.g("herd");
        if hd.is_none() {
            if !HERD_ON || d <= HERD_START || w.get_or("herd_cool", -1e9).f() > t {
                return V::B(false);
            }
            let stm = st.pt().m;
            hd = dict! {"t0" => t, "shots" => V::I(0), "J" => 0.0, "dm" => 0.0, "m0" => stm, "dv" => V::zeros3()};
            w.set("herd", hd.clone());
            w.gk("log").push(format!("STAR HERD: the star is {} from home, drifting {} -- both ships to the star",
                pyfmt::fmt(d, ".2f"), pyfmt::fmt(vn, ".4f")));
        } else {
            if d < HERD_DONE_R && vn < HERD_DONE_V {
                let stm = st.pt().m;
                let m0 = hd.gk("m0").f();
                w.gk("log").push(format!("STAR HERD done after {} sim units: star {} from home, drifting {}; {} charges, star lost {} %",
                    pyfmt::fmt(t - hd.gk("t0").f(), ".1f"), pyfmt::fmt(d, ".3f"), pyfmt::fmt(vn, ".5f"),
                    hd.gk("shots").pystr(), pyfmt::fmt((m0 - stm) / m0 * 100.0, ".3f")));
                w.set("herd", V::None);
                return V::B(false);
            }
            if t - hd.gk("t0").f() > HERD_TIMEOUT {
                w.gk("log").push(format!("STAR HERD gives up after {} sim units (star {} from home)",
                    pyfmt::fmt(HERD_TIMEOUT, ".0f"), pyfmt::fmt(d, ".2f")));
                w.set("herd", V::None);
                w.set("herd_cool", V::F(t + HERD_COOL));
                return V::B(false);
            }
        }
        for nm in w.gk("ids").iter_vec() {
            if self.kind(&nm).str_eq("moon") && self.peri(w, &nm).f() < DANGER_Q {
                return V::B(false);
            }
        }
        if w.g("mode").str_eq(MODE_ROSETTE) && d > HERD_ROSETTE_LOSE {
            self._mode_set(w, &V::s(MODE_NORMAL), &V::None);
            w.set("herd_restore", V::F(t));
            w.gk("log").push(format!("ROSETTE broken off: the star got {} from home -- the team restores the moons first, then herds the star",
                pyfmt::fmt(d, ".2f")));
            return V::B(false);
        }
        let rs0 = w.g("herd_restore");
        if rs0.is_some() {
            if t - rs0.f() < 5.0 || w.gk("team").gk("target").is_some() {
                return V::B(false);
            }
            w.set("herd_restore", V::None);
        }
        let vw = if d > 1e-9 { scale3(div3(neg3(x), d), np::pymin(HERD_K * d, HERD_VMAX)) } else { [0.0; 3] };
        hd.set("dv", V::from(sub3(vw, v)));
        V::B(true)
    }

    /// `def _herd_step(w, h):`  (reference line 5015)
    pub fn _herd_step(&mut self, w: &V, h: &V) -> V {
        self.tr("_herd_step", w);
        let h = h.f();
        let stp = self.part(w, 0).pt();
        let hd = w.gk("herd");
        let (xs, vs) = (stp.xyz(), stp.vxyz());
        let dv = hd.gk("dv").v3();
        let dvn = norm3(dv);
        let _pdir = if dvn > 1e-12 { Some(div3(dv, dvn)) } else { None };
        let rs = HERD_STATION_R;
        let om = (np::pymax(stp.m, 1e-9) / rs.powf(3.0)).sqrt();
        let vc = (np::pymax(stp.m, 1e-9) / rs).sqrt();
        for (i, sn0) in SHIPS.iter().enumerate() {
            let sn = V::s(sn0);
            if !w.gk("ids").contains(&sn) {
                continue;
            }
            let s = w.gk("ships").gk(sn.clone());
            let p = self.p06_pp(w, &sn);
            let pt = p.pt();
            let (x, v) = (pt.xyz(), pt.vxyz());
            let t = self.sim_t(w);
            let ang = std::f64::consts::PI * i as f64 + om * (t - hd.gk("t0").f());
            let S = add3(xs, p06_rs(rs, [ang.cos(), ang.sin(), 0.0]));
            let vS = add3(vs, p06_rs(vc, [-ang.sin(), ang.cos(), 0.0]));
            let a = self.p06_fly(w, x, v, S, vS, None);
            Self::p06_kick(&p, a, h);
            s.set("a", V::from(a));
            s.set("laser", false);
            s.set("beam", V::None);
            if norm3(sub3(x, S)) <= 2.0 * FIRE_TOL {
                self.p06_herd_fire(w, &sn, None);
            }
        }
        V::None
    }

    /// `def _herd_fire(w, sn, max_r=None):`  (reference line 5052)
    pub fn _herd_fire(&mut self, w: &V, sn: &V, max_r: &V) -> V {
        let mr = if max_r.is_none() { None } else { Some(max_r.f()) };
        self.p06_herd_fire(w, sn, mr);
        V::None
    }

    /// `def _inc(w, nm):`  (reference line 5096)
    pub fn _inc(&mut self, w: &V, nm: &V) -> V {
        let (r, v) = self.p06_rel(w, nm);
        let hv = p06_cross(r, v);
        V::F(np::degrees(np::pymax(-1.0, np::pymin(1.0, hv[2] / np::pymax(norm3(hv), 1e-12))).acos()))
    }

    /// `def _dive_pick(w, imp, tgt):`  (reference line 5102)
    pub fn _dive_pick(&mut self, w: &V, imp: &V, tgt: &V) -> V {
        let mu = self.part(w, 0).pt().m;
        let (ri, vi) = self.p06_rel(w, imp);
        let (rt, vt) = self.p06_rel(w, tgt);
        let amax = 2.0 * F_LASER / self.p06_pp(w, imp).pt().m * DIVE_EFF;
        let (riV, rtV, vtV) = (V::from(ri), V::from(rt), V::from(vt));
        let mut best = V::None;
        for &tof in DIVE_TOF {
            let pr = self.kepler_propagate(&rtV, &vtV, &V::F(tof), &V::F(mu));
            let (rtf, vtf) = (pr.at(0), pr.at(1));
            let sol = self.kepler_lambert(&riV, &rtf, &V::F(tof), &V::F(mu), &V::B(true));
            if sol.is_none() {
                continue;
            }
            let (V1, V2) = (sol.at(0), sol.at(1));
            let dv = norm3(sub3(V1.v3(), vi));
            if dv > np::pymin(self.DIVE_DV_MAX, amax * self.DIVE_DV_SHARE * (tof - DIVE_SETUP)) {
                continue;
            }
            let q = self.kepler_min_r_on_arc(&riV, &V1, &rtf, &V2, &V::F(mu));
            if q.f() < DIVE_QMIN {
                continue;
            }
            let vrel = norm3(sub3(V2.v3(), vtf.v3()));
            if best.is_none() || vrel > best.gk("vrel").f() {
                best = dict! {"tof" => tof, "dv" => dv, "q" => q, "vrel" => vrel};
            }
        }
        best
    }

    /// `def _dive_guide(w, imp, tgt, t_hit, retro=True):`  (reference line 5129)
    pub fn _dive_guide(&mut self, w: &V, imp: &V, tgt: &V, t_hit: &V, retro: &V) -> V {
        let T = t_hit.f() - self.sim_t(w);
        if T <= DIVE_COAST_T {
            return V::zeros3();
        }
        let mu = self.part(w, 0).pt().m;
        let (ri, vi) = self.p06_rel(w, imp);
        let (rt, vt) = self.p06_rel(w, tgt);
        let pr = self.kepler_propagate(&V::from(rt), &V::from(vt), &V::F(T), &V::F(mu));
        let rtf = pr.at(0);
        let sol = self.kepler_lambert(&V::from(ri), &rtf, &V::F(T), &V::F(mu), retro);
        if sol.is_none() { V::zeros3() } else { V::from(sub3(sol.at(0).v3(), vi)) }
    }
}

/// _sky_frac typed
fn p06_sky_frac(R: f64, d: f64) -> f64 {
    if d <= R {
        return 0.5;
    }
    0.5 * (1.0 - np::pymax(0.0, 1.0 - (R / d).powf(2.0)).sqrt())
}
