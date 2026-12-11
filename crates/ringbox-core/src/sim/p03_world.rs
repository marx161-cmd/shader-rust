#![allow(unused_imports, unused_variables, unused_mut, unreachable_code)]
use crate::rb::{Api, Rb};
use crate::value::{V, V3};
use crate::consts::*;
use crate::np;
use crate::np::{add3, cross3, div3, dot3, norm3, pymax, pymin, scale3, sub3};
use crate::pyfmt;
use crate::reb;
use crate::{dict, list, tup};
use std::cell::RefCell;
use std::os::raw::c_int;
use std::rc::Rc;

// ------------------------------------------------------------------ the REBOUND collision callback context
// Python: sim.collision_resolve = _merge_resolver(w) installs a closure over w. In Rust the C callback cannot capture,
// so phys_step (the only caller of sim.integrate) parks a raw pointer to the module (Rb) and a clone of the world dict
// (a shared reference, like the closure's w) here for the duration of integrate and clears it afterwards.
thread_local! {
    static P03_CTX: RefCell<Option<(*mut Rb, V)>> = const { RefCell::new(None) };
}

/// kind(nm) on a &str
fn p03_kind(nm: &str) -> &'static str {
    if nm == "star" { "star" } else if nm.starts_with("ship") { "ship" } else if nm.starts_with("nuke") { "nuke" } else { "moon" }
}

/// x + 1 for a Python int / float stored in a dict
fn p03_inc(x: &V) -> V {
    match x { V::I(i) => V::I(i + 1), V::B(b) => V::I(*b as i64 + 1), _ => V::F(x.f() + 1.0) }
}

/// w["k"] += x (float)
fn p03_addf(w: &V, k: &str, x: f64) {
    let v = w.gk(k).f() + x;
    w.set(k, v);
}

/// w["flash"].append(item); w["flash"] = w["flash"][-4:]
fn p03_flash(w: &V, item: V) {
    let fl = w.gk("flash");
    fl.push(item);
    w.set("flash", fl.slice(Some(-4), None));
}

/// index of nm in w["ids"] (None when absent)
fn p03_idx(w: &V, nm: &str) -> Option<usize> {
    let ids = w.gk("ids");
    let l = ids.lref();
    l.iter().position(|x| x.str_eq(nm))
}
fn p03_idx_k(w: &V, nm: &str) -> usize {
    p03_idx(w, nm).unwrap_or_else(|| panic!("ValueError: '{nm}' is not in list"))
}
fn p03_has(w: &V, nm: &str) -> bool { p03_idx(w, nm).is_some() }

/// a copy of particle k
fn p03_p(w: &V, k: usize) -> reb::Particle { *w.gk("sim").sim_rc().borrow().p(k) }

/// energy(w) as f64
fn p03_energy(w: &V) -> f64 {
    let s = w.gk("sim");
    if s.is_none() { 0.0 } else { s.sim_rc().borrow().energy() }
}
/// ang_mom(w) as a 3-vector
fn p03_angmom(w: &V) -> V3 {
    let s = w.gk("sim");
    if s.is_none() { [0.0; 3] } else { s.sim_rc().borrow().angular_momentum() }
}

/// _orbit_a for particle k -> (a, r)
fn p03_orbit_a_k(w: &V, k: usize) -> (f64, V3) {
    let sv = w.gk("sim");
    let s = sv.sim_rc().borrow();
    let st = s.p(0);
    let p = s.p(k);
    let r = sub3(p.xyz(), st.xyz());
    let u = sub3(p.vxyz(), st.vxyz());
    let inv_a = 2.0 / pymax(norm3(r), 1e-9) - dot3(u, u) / (st.m + p.m);
    (if inv_a > 1e-9 { 1.0 / inv_a } else { 1e9 }, r)
}
fn p03_orbit_a(w: &V, nm: &str) -> (f64, V3) { p03_orbit_a_k(w, p03_idx_k(w, nm)) }

fn p03_hs_f(th: f64) -> f64 { 1.0 / (2.0 * pymax((0.5 * th).sin(), 1e-3)) - th.cos() }

/// pair_state typed: [C, th, da, am, mA, mB, mu]
fn p03_pair_state(w: &V) -> Option<[f64; 7]> {
    if !PAIR.iter().all(|n| p03_has(w, n)) { return None; }
    let (aA, rA) = p03_orbit_a(w, PAIR[0]);
    let (aB, rB) = p03_orbit_a(w, PAIR[1]);
    let mA = p03_p(w, p03_idx_k(w, PAIR[0])).m;
    let mB = p03_p(w, p03_idx_k(w, PAIR[1])).m;
    let mu = (mA + mB) / p03_p(w, 0).m;
    let th = np::clip(dot3(rA, rB) / (norm3(rA) * norm3(rB)), -1.0, 1.0).acos();
    let am = (mA * aA + mB * aB) / (mA + mB);
    let da = aA - aB;
    Some([3.0 / (8.0 * mu) * (da / am).powf(2.0) + p03_hs_f(th), th, da, am, mA, mB, mu])
}

fn p03_ps_v(ps: &[f64; 7]) -> V { tup![ps[0], ps[1], ps[2], ps[3], ps[4], ps[5], ps[6]] }

/// _pair_hs_target typed
fn p03_hs_target(w: &V, nm: &str, ps: &[f64; 7]) -> f64 {
    let [C, th, da, am, mA, mB, mu] = *ps;
    let am_t = pymin(pymax(am, PAIR_A - LANE_TOL), PAIR_A + LANE_TOL);
    let lo = w.get_or("mode_c_lo", PAIR_C_LO).f();
    let hi = w.get_or("mode_c_hi", PAIR_C_HI).f();
    let mut C_t = pymin(pymax(C, lo + PAIR_AIM), hi - PAIR_AIM);
    if w.g("pair_entry").is_some() {
        C_t = 0.5 * (lo + hi);
    }
    let da_t = (am_t * pymax(0.0, 8.0 * mu / 3.0 * (C_t - p03_hs_f(th))).sqrt()).copysign(if da != 0.0 { da } else { 1.0 });
    if nm == PAIR[0] { am_t + da_t * mB / (mA + mB) } else { am_t - da_t * mA / (mA + mB) }
}

/// _orbit_e typed (r, u relative to the star, as _rel)
fn p03_orbit_e(w: &V, nm: &str) -> f64 {
    let k = p03_idx_k(w, nm);
    let (st, p) = (p03_p(w, 0), p03_p(w, k));
    let r = sub3(p.xyz(), st.xyz());
    let u = sub3(p.vxyz(), st.vxyz());
    let mu = st.m + p.m;
    let hv = cross3(r, u);
    norm3(sub3(div3(cross3(u, hv), mu), div3(r, pymax(norm3(r), 1e-9))))
}

/// peri typed for particle k
fn p03_peri_k(w: &V, k: usize) -> f64 {
    let (st, p) = (p03_p(w, 0), p03_p(w, k));
    let r = sub3(p.xyz(), st.xyz());
    let u = sub3(p.vxyz(), st.vxyz());
    let mu = st.m + p.m;
    let rn = norm3(r);
    let hv = cross3(r, u);
    let h2 = dot3(hv, hv);
    let E = 0.5 * dot3(u, u) - mu / rn;
    if E >= 0.0 && dot3(r, u) > 0.0 {
        return f64::INFINITY;
    }
    let e = pymax(0.0, 1.0 + 2.0 * E * h2 / (mu * mu)).sqrt();
    h2 / (mu * (1.0 + e))
}

/// The C collision callback REBOUND calls during integrate (Python: the resolve closure).
extern "C" fn p03_resolve(simp: *mut reb::RebSim, c: reb::Collision) -> c_int {
    let ctx = P03_CTX.with(|cx| cx.borrow().as_ref().map(|(p, w)| (*p, w.clone())));
    let Some((rbp, w)) = ctx else { return 0 };
    // SAFETY: phys_step set rbp = its own `&mut self` right before sim.integrate and does not touch self until
    // integrate returns; the callback runs synchronously inside that call on the same thread.
    let rb: &mut Rb = unsafe { &mut *rbp };
    rb.p03_resolve_body(simp, &w, c.p1, c.p2)
}

impl Rb {
    /// the body of _merge_resolver's resolve(simp, c). Reads / writes particles through the raw simulation pointer
    /// (the Sim's RefCell is mutably borrowed by integrate: no V::P views here).
    fn p03_resolve_body(&mut self, simp: *mut reb::RebSim, w: &V, p1: usize, p2: usize) -> c_int {
        let (i, j) = (p1, p2);
        let ids = w.gk("ids");
        if i >= ids.len() || j >= ids.len() {
            return 0;
        }
        let nmi = ids.at(i as i64);
        let nmj = ids.at(j as i64);
        let (ki, kj) = (p03_kind(nmi.as_str()), p03_kind(nmj.as_str()));
        let small_i = ki == "ship" || ki == "nuke";
        let small_j = kj == "ship" || kj == "nuke";
        // SAFETY: simp is the live simulation REBOUND passes to its own callback; N particles at rbx_particles.
        let (G, t_now, n) = unsafe { (reb::rbx_G(simp), reb::rbx_t(simp), reb::rbx_n(simp)) };
        let ps: &mut [reb::Particle] = unsafe { std::slice::from_raw_parts_mut(reb::rbx_particles(simp), n) };
        if small_i || small_j {
            if small_i && small_j {
                return 0;
            }
            let (s, o) = if small_i { (i, j) } else { (j, i) };
            let xyz = ps[s].xyz();
            w.gk("contacts").setdefault(ids.at(s as i64), tup![ids.at(o as i64), xyz]);
            return 0;
        }
        let (pi_m, pj_m) = (ps[i].m, ps[j].m);
        let nc = p03_inc(&w.get_or("n_coll", V::I(0)));
        w.set("n_coll", nc);
        let (k, d) = if pi_m >= pj_m { (i, j) } else { (j, i) };
        let pk = ps[k];
        let pd = ps[d];
        let (mk, md) = (pk.m, pd.m);
        let M = mk + md;
        let mu = mk * md / M;
        let vrel2 = (pk.vx - pd.vx).powf(2.0) + (pk.vy - pd.vy).powf(2.0) + (pk.vz - pd.vz).powf(2.0);
        let E = 0.5 * mu * vrel2;
        let dr = ((pk.x - pd.x).powf(2.0) + (pk.y - pd.y).powf(2.0) + (pk.z - pd.z).powf(2.0)).sqrt();
        p03_addf(w, "E_self", G * mk * md / pymax(dr, 1e-9));
        let nk = ids.at(k as i64);
        let nd = ids.at(d as i64);
        let xc: V3 = [(mk * pk.x + md * pd.x) / M, (mk * pk.y + md * pd.y) / M, (mk * pk.z + md * pd.z) / M];
        let vc: V3 = [(mk * pk.vx + md * pd.vx) / M, (mk * pk.vy + md * pd.vy) / M, (mk * pk.vz + md * pd.vz) / M];
        let xcv = V::from(xc);
        let vcv = V::from(vc);
        let R = (pk.r.powf(3.0) + pd.r.powf(3.0)).powf(1.0 / 3.0);
        let nk_star = nk.str_eq("star");
        let mut m_lr = M;
        let Q_R = E / M;
        if !nk_star {
            if Q_R < LS_SUPER * Q_STAR {
                m_lr = M * (1.0 - Q_R / (2.0 * Q_STAR));
            } else {
                m_lr = M * 0.1 * (Q_R / (LS_SUPER * Q_STAR)).powf(-1.5);
            }
            if m_lr < REMNANT_MIN {
                m_lr = 0.0;
            }
        }
        let mut m_ej = M - m_lr;
        let mut n_gr = (m_ej / GRAIN_MASS).trunc() as i64;
        if n_gr < 1 {
            m_lr = M;
            m_ej = 0.0;
            n_gr = 0;
        }
        let mut KE_ej = 0.0;
        let mut s_ej = 0.0;
        if m_ej > 0.0 {
            s_ej = EJ_FRAC_V * vrel2.sqrt();
            if m_ej * s_ej * s_ej > 0.5 * E {
                s_ej = (0.5 * E / m_ej).sqrt();
            }
            KE_ej = m_ej * s_ej * s_ej;
            let mut phi = 0.0;
            for q in 0..n {
                if q == k || q == d {
                    continue;
                }
                let po = ps[q];
                phi -= G * po.m / pymax(((po.x - xc[0]).powf(2.0) + (po.y - xc[1]).powf(2.0) + (po.z - xc[2]).powf(2.0)).sqrt(), 1e-9);
            }
            p03_addf(w, "E_grain", m_ej * (0.5 * dot3(vc, vc) + phi) + KE_ej);
            let r_b = if m_lr > 0.0 { R * (m_lr / M).powf(1.0 / 3.0) } else { R };
            let tag = self._tag(&nd);
            w.gk("emit").push(tup![xcv.clone(), vcv.clone(), [0.0, 0.0, 1.0], r_b, V::I(n_gr), -1.0, s_ej, tag]);
            p03_addf(w, "dm_total", m_ej);
            p03_addf(w, "ring_mass", m_ej);
            if m_ej > 0.02 * M {
                p03_flash(w, tup![xcv.clone(), t_now, if m_ej > 0.3 * M { 3.0 * J_NUKE_MAX } else { 0.5 * J_NUKE_MAX }]);
            }
        }
        p03_addf(w, "E_heat", E - KE_ej);
        let nm_ = p03_inc(&w.gk("n_merge"));
        w.set("n_merge", nm_);
        let rm = w.setdefault("pending_remove", V::list(vec![]));
        if m_lr <= 0.0 {
            for nm in [&nk, &nd] {
                w.gk("heat").pop(nm.clone());
            }
            rm.extend(vec![nk.clone(), nd.clone()]);
            let line = format!("COLLISION {} + {} at {}: Q_R {} >= {} x strength {} -> BOTH SHATTERED, {} grains (fragments ~{})",
                nd.pystr(), nk.pystr(), pyfmt::fmt(vrel2.sqrt(), ".3f"), pyfmt::fmt(Q_R, ".3f"), pyfmt::repr_f(LS_SUPER),
                pyfmt::repr_f(Q_STAR), n_gr, pyfmt::fmt(s_ej, ".2f"));
            w.gk("log").push(line);
            return 3;
        }
        {
            let p = &mut ps[k];
            p.x = xc[0]; p.y = xc[1]; p.z = xc[2];
            p.vx = vc[0]; p.vy = vc[1]; p.vz = vc[2];
            p.m = m_lr;
            p.r = R * (m_lr / M).powf(1.0 / 3.0);
        }
        let heat = w.gk("heat");
        if !nk_star {
            let tk = heat.get_or(nk.clone(), 0.0).f();
            let td = heat.get_or(nd.clone(), 0.0).f();
            heat.set(nk.clone(), (mk * tk + md * td) / M + (E - KE_ej) / (HEAT_C * m_lr));
        }
        heat.pop(nd.clone());
        let line = if nk_star {
            format!("SWALLOWED: moon {} hit the star at {}", nd.pystr(), pyfmt::fmt(vrel2.sqrt(), ".3f"))
        } else if m_ej > 0.0 {
            format!("COLLISION {} + {} at {}: Q_R {} (strength {}) -> {} keeps {} % of the pair, {} grains (~{}), heat +{}",
                nd.pystr(), nk.pystr(), pyfmt::fmt(vrel2.sqrt(), ".3f"), pyfmt::fmt(Q_R, ".4f"), pyfmt::repr_f(Q_STAR),
                nk.pystr(), pyfmt::fmt(m_lr / M * 100.0, ".1f"), n_gr, pyfmt::fmt(s_ej, ".2f"),
                pyfmt::fmt((E - KE_ej) / (HEAT_C * m_lr), ".2f"))
        } else {
            format!("MERGE {} -> {} (v_rel {}, heat +{})", nd.pystr(), nk.pystr(), pyfmt::fmt(vrel2.sqrt(), ".3f"),
                pyfmt::fmt(E / (HEAT_C * M), ".2f"))
        };
        w.gk("log").push(line);
        rm.push(nd);
        if d == i { 1 } else { 2 }
    }

    /// `def new_world():`  (reference line 1845)
    /// A fresh system: the star at rest at the centre, three moons on circular two-body orbits.
    pub fn new_world(&mut self) -> V {
        self.STAR_LUM = 1.0;
        let home = V::new_dict();
        let mass0 = V::new_dict();
        for m in MOONS {
            home.set(m.0, if PAIR.contains(&m.0) { PAIR_A } else { m.1 });
        }
        for m in MOONS {
            mass0.set(m.0, m.2);
        }
        let ships = V::new_dict();
        for s in SHIPS {
            ships.set(*s, dict! {"reload" => 0.0, "laser" => false, "a" => V::zeros3(), "beam" => V::None, "dead_until" => V::None});
        }
        let skin = self._load_skin();
        let w = dict! {
            "sim" => V::None, "ids" => V::list(vec![]), "heat" => V::new_dict(), "n_wall" => 0i64, "n_merge" => 0i64,
            "log" => V::list(vec![]), "E_heat" => 0.0, "E_self" => 0.0, "E_ext" => 0.0, "E_grain" => 0.0,
            "home" => home, "mass0" => mass0, "contacts" => V::new_dict(), "nukes" => V::new_dict(), "n_nuke" => 0i64,
            "ships" => ships,
            "team" => dict! {"target" => V::None, "dir" => V::None, "t0" => 0.0, "J" => 0.0, "dm" => 0.0},
            "emit" => V::list(vec![]), "carry" => V::new_dict(), "flash" => V::list(vec![]),
            "mode" => MODE_NORMAL, "mode_c_lo" => PAIR_C_LO, "mode_c_hi" => PAIR_C_HI,
            "mode_t0" => 0.0, "mode_seen" => false, "coast" => false, "retro" => V::None, "farm" => V::None,
            "refill_catch" => V::None,
            "star" => dict! {"phase" => "brake", "allow" => false, "last_check" => -1e9, "plan" => V::None, "t0" => 0.0},
            "star_lum" => 1.0, "star_spot" => 0.0, "star_mode" => skin, "flare" => V::None, "flare_next" => FLARE_FIRST,
            "n_flare" => 0i64, "rosette" => V::None, "ring_mass" => 0.0, "n_refill" => 0i64, "L_ext" => V::zeros3(),
            "n_det" => 0i64, "n_miss" => 0i64, "n_wreck" => 0i64, "dm_total" => 0.0
        };
        let gms: Vec<f64> = MOONS.iter().map(|m| m.2).collect();
        w.set("mass_total0", 1.0 + np::py_sum(&gms));
        w.upd(&[("ring_live", V::I(self.N_RING0)), ("ring_frac", V::F(1.0)), ("ring_in", V::F(0.0)),
                ("ring_in_star", V::F(0.0)), ("ring_stir", V::F(0.0)), ("ring_retro", V::F(0.0)), ("ring_polar", V::F(0.0))]);
        let sim = V::Sim(Rc::new(RefCell::new(reb::Sim::new_ringbox())));
        sim.sim_rc().borrow_mut().add(1.0, STAR_R, [0.0; 3], [0.0; 3]);
        for &(name, a, gm, rad, inc, ph) in MOONS {
            let (i, p) = (np::radians(inc), np::radians(ph));
            let v = ((1.0 + gm) / a).sqrt();
            let x = [a * p.cos(), a * p.sin() * i.cos(), a * p.sin() * i.sin()];
            let vv = [-v * p.sin(), v * p.cos() * i.cos(), v * p.cos() * i.sin()];
            sim.sim_rc().borrow_mut().add(gm, rad, x, vv);
            let te = self.t_eq(&V::F(a));
            w.gk("heat").set(name, te);
        }
        for (i, _sn) in SHIPS.iter().enumerate() {
            self._add_ship(&sim, &V::I(i as i64));
        }
        sim.sim_rc().borrow_mut().move_to_com();
        let mut ids: Vec<V> = vec![V::s("star")];
        for m in MOONS { ids.push(V::s(m.0)); }
        for s in SHIPS { ids.push(V::s(s)); }
        w.set("ids", V::list(ids));
        w.set("sim", sim);
        self._merge_resolver(&w);
        let e0 = self.energy(&w);
        w.set("E0", e0);
        let l0 = self.ang_mom(&w);
        w.set("L0", l0);
        w
    }

    /// `def _add_ship(sim, i):`  (reference line 1890)
    pub fn _add_ship(&mut self, sim: &V, i: &V) -> V {
        let fi = i.f();
        let ph = np::radians(60.0 + 180.0 * fi);
        let rp = R_PARK + R_PARK_STEP * fi;
        let rc = sim.sim_rc();
        let st = *rc.borrow().p(0);
        let v = (st.m / rp).sqrt();
        rc.borrow_mut().add(SHIP_M, SHIP_R, [st.x + rp * ph.cos(), st.y + rp * ph.sin(), st.z],
            [st.vx - v * ph.sin(), st.vy + v * ph.cos(), st.vz]);
        V::None
    }

    /// `def kind(nm):`  (reference line 1899)
    pub fn kind(&mut self, nm: &V) -> V {
        V::s(p03_kind(nm.as_str()))
    }

    /// `def t_eq(r):`  (reference line 1904)
    pub fn t_eq(&mut self, r: &V) -> V {
        V::F(T_STAR_EQ * (STAR_R / pymax(r.f(), STAR_R)).sqrt() * self.STAR_LUM.powf(0.25))
    }

    /// `def _merge_resolver(w):`  (reference line 1908)
    /// Rust: installs the C callback p03_resolve on w["sim"] (the world dict and the module reach it through P03_CTX,
    /// set by phys_step around sim.integrate) and returns None; `sim.collision_resolve = _merge_resolver(w)` -> this call.
    pub fn _merge_resolver(&mut self, w: &V) -> V {
        w.gk("sim").sim_rc().borrow_mut().set_resolve(Some(p03_resolve));
        V::None
    }

    /// `def tidal(w, nm):`  (reference line 2005)
    /// ROCHE (scope 2026-10-21 evening): a moon whose centre is inside ROCHE_R of the star is torn apart. All its mass
    /// becomes grains on its surface with its own velocity (no added spread: the star's tide shears them by itself).
    pub fn tidal(&mut self, w: &V, nm: &V) -> V {
        self.tr("tidal", w);
        let simv = w.gk("sim");
        let k = self.id_index(w, nm);
        let p = p03_p(w, k);
        let m = p.m;
        let (x, v) = (p.xyz(), p.vxyz());
        let mut phi = 0.0;
        {
            let s = simv.sim_rc().borrow();
            let G = s.G();
            for q in 0..s.n() {
                if q != k {
                    let po = s.p(q);
                    phi -= G * po.m / pymax(norm3(sub3(po.xyz(), x)), 1e-9);
                }
            }
        }
        p03_addf(w, "E_grain", m * (0.5 * dot3(v, v) + phi));
        let n = (m / GRAIN_MASS).trunc() as i64;
        let xv = V::from(x);
        let vv = V::from(v);
        let tag = self._tag(nm);
        w.gk("emit").push(tup![xv.clone(), vv, [0.0, 0.0, 1.0], p.r, V::I(n), -1.0, 1e-6, tag]);
        self.sim_remove(w, k);
        w.gk("ids").remove_item(nm);
        w.gk("heat").pop(nm.clone());
        p03_addf(w, "dm_total", m);
        p03_addf(w, "ring_mass", m);
        let t = self.sim_t(w);
        p03_flash(w, tup![xv, t, 0.5 * J_NUKE_MAX]);
        let st = p03_p(w, 0);
        let line = format!("TORN APART: {} came within {} of the star (Roche limit {}) -> {} grains", nm.pystr(),
            pyfmt::fmt(norm3(sub3(x, st.xyz())), ".3f"), pyfmt::repr_f(ROCHE_R), n);
        w.gk("log").push(line);
        V::None
    }

    /// `def peri(w, nm):`  (reference line 2033)
    /// Closest approach to the star on the moon's current two-body orbit (inf if it is leaving on an open orbit).
    pub fn peri(&mut self, w: &V, nm: &V) -> V {
        let k = self.id_index(w, nm);
        V::F(p03_peri_k(w, k))
    }

    /// `def _books(w):`  (reference line 2050)
    /// Everything the energy check adds up (sim energy + heat - pair binding - external + grains).
    pub fn _books(&mut self, w: &V) -> V {
        V::F(p03_energy(w) + w.gk("E_heat").f() - w.gk("E_self").f() - w.gk("E_ext").f() + w.gk("E_grain").f())
    }

    /// `def phys_step(w, h):`  (reference line 2055)
    /// Advance the world by h sim units: gravity + collisions (REBOUND: merge / chip / shatter), then the Roche limit,
    /// then the walls (toy rule 1).
    pub fn phys_step(&mut self, w: &V, h: &V) -> V {
        self.tr("phys_step", w);
        let simv = w.gk("sim");
        let hf = h.f();
        if simv.is_none() || hf <= 0.0 {
            return V::None;
        }
        self.ring_kick(w, h);
        let coll0 = w.get_or("n_coll", V::I(0));
        let b0 = self._books(w).f();
        let rc = simv.sim_rc().clone();
        let t1 = rc.borrow().t() + hf;
        // the collision callback reaches the module and the world through P03_CTX (see p03_resolve)
        let me: *mut Rb = self as *mut Rb;
        P03_CTX.with(|c| *c.borrow_mut() = Some((me, w.clone())));
        let _status = rc.borrow_mut().integrate(t1);
        P03_CTX.with(|c| *c.borrow_mut() = None);
        let pend = w.pop_or("pending_remove", V::list(vec![]));
        for nd in pend.iter_vec() {
            let ids = w.gk("ids");
            if ids.contains(&nd) {
                ids.remove_item(&nd);
            }
        }
        if w.get_or("n_coll", V::I(0)) != coll0 {
            let d = self._books(w).f() - b0;
            p03_addf(w, "E_heat", -d);
            let eg = w.get_or("E_geom", 0.0).f() + d;
            w.set("E_geom", eg);
        }
        let tide = w.setdefault("tide", V::new_dict());
        let mut torn: Vec<V> = Vec::new();
        {
            let st = p03_p(w, 0);
            let ids = w.gk("ids").iter_vec();
            for (k, nm) in ids.iter().enumerate() {
                if p03_kind(nm.as_str()) != "moon" {
                    continue;
                }
                let p = p03_p(w, k);
                let r2 = (p.x - st.x).powf(2.0) + (p.y - st.y).powf(2.0) + (p.z - st.z).powf(2.0);
                if r2 < ROCHE_R * ROCHE_R {
                    let tv = tide.get_or(nm.clone(), 0.0).f() + (st.m / (r2 * r2.sqrt())).sqrt() * hf;
                    tide.set(nm.clone(), tv);
                    if tide.gk(nm.clone()).f() >= TIDAL_SWEEP {
                        torn.push(nm.clone());
                    }
                } else {
                    tide.pop(nm.clone());
                }
            }
        }
        for nm in &torn {
            tide.pop(nm.clone());
            self.tidal(w, nm);
        }
        let mut gone: Vec<V> = Vec::new();
        {
            let st = p03_p(w, 0);
            let n = self.sim_n(w);
            let ids = w.gk("ids");
            for k in 1..n {
                let p = p03_p(w, k);
                let (dx, dy, dz) = (p.x - st.x, p.y - st.y, p.z - st.z);
                let r2 = dx * dx + dy * dy + dz * dz;
                let nm_k = ids.at(k as i64);
                let powered = SHIPS.iter().any(|s| nm_k.str_eq(s)) || nm_k.str_eq(PLAYER);
                if r2 > (if powered { 2.0 * R_EXIT } else { R_EXIT }).powf(2.0) {
                    let (ux, uy, uz) = (p.vx - st.vx, p.vy - st.vy, p.vz - st.vz);
                    if !powered || (0.5 * (ux * ux + uy * uy + uz * uz) >= (st.m + p.m) / r2.sqrt()
                        && dx * ux + dy * uy + dz * uz > 0.0) {
                        gone.push(ids.at(k as i64));
                    }
                }
            }
        }
        for nm in &gone {
            self.leave(w, nm);
        }
        V::None
    }

    /// `def leave(w, nm):`  (reference line 2107)
    /// THE EXIT (2026-10-24): a body on an open orbit beyond R_EXIT leaves the system. Mass -> mass_out; the energy and
    /// angular momentum it carries away -> E_ext / L_ext (booked). A ship leaving = a wreck (rebuilt on the park orbit).
    pub fn leave(&mut self, w: &V, nm: &V) -> V {
        self.tr("leave", w);
        if !w.gk("ids").contains(nm) {
            return V::None;
        }
        if SHIPS.iter().any(|s| nm.str_eq(s)) || nm.str_eq(PLAYER) {
            self.wreck(w, nm, &V::s("nothing -- it flew out of the system"));
            return V::None;
        }
        let (e0, L0) = (p03_energy(w), p03_angmom(w));
        let k = self.id_index(w, nm);
        let pk = p03_p(w, k);
        let m = pk.m;
        let r = norm3(sub3(pk.xyz(), p03_p(w, 0).xyz()));
        self.sim_remove(w, k);
        w.gk("ids").remove_item(nm);
        w.gk("heat").pop(nm.clone());
        w.gk("nukes").pop(nm.clone());
        p03_addf(w, "E_ext", p03_energy(w) - e0);
        let le = w.get_or("L_ext", V::zeros3()).v3();
        w.set("L_ext", add3(le, sub3(p03_angmom(w), L0)));
        let mo = w.get_or("mass_out", 0.0).f() + m;
        w.set("mass_out", mo);
        let nl = p03_inc(&w.get_or("n_left", V::I(0)));
        w.set("n_left", nl);
        if p03_kind(nm.as_str()) == "moon" {
            let line = format!("LEFT THE SYSTEM: {} ({}) at {} from the star -- its slot is free", nm.pystr(),
                pyfmt::fmt(m, ".1e"), pyfmt::fmt(r, ".1f"));
            w.gk("log").push(line);
        }
        V::None
    }

    /// `def recenter(api, w):`  (reference line 2132)
    /// STAR-CENTRED FRAME (2026-10-24): shift every body and every grain by minus the star's position and velocity.
    /// Gravity sees only relative positions, so nothing feels it; the frame-dependent books are booked (E_ext, L_ext).
    pub fn recenter(&mut self, api: &mut dyn Api, w: &V) -> V {
        self.tr("recenter", w);
        let simv = w.gk("sim");
        if simv.is_none() {
            return V::None;
        }
        let st = p03_p(w, 0);
        let dx = st.xyz();
        let dv = st.vxyz();
        if norm3(dx) < 1e-9 && norm3(dv) < 1e-12 {
            return V::None;
        }
        let (e0, L0) = (p03_energy(w), p03_angmom(w));
        {
            let mut s = simv.sim_rc().borrow_mut();
            for p in s.particles_mut().iter_mut() {
                p.x -= dx[0]; p.y -= dx[1]; p.z -= dx[2];
                p.vx -= dv[0]; p.vy -= dv[1]; p.vz -= dv[2];
            }
        }
        p03_addf(w, "E_ext", p03_energy(w) - e0);
        let le = w.get_or("L_ext", V::zeros3()).v3();
        w.set("L_ext", add3(le, sub3(p03_angmom(w), L0)));
        let s = self.s.clone();
        if s.g("k_shift").is_some() {
            for (P, Vv, n) in [(s.gk("gpos"), s.gk("gvel"), self.GW), (s.gk("epos"), s.gk("evel"), self.EW)] {
                let g = np::idiv(n + 15, 16);
                let uni = dict! {"u_shX" => tup![dx[0], dx[1], dx[2]], "u_shV" => tup![dv[0], dv[1], dv[2]],
                                 "u_shN" => tup![V::I(n), V::I(n)]};
                api.run(&s.gk("k_shift"), (g, g, 1), &[(0, P), (1, Vv)], &[], &uni);
            }
        }
        V::from(dx)
    }

    /// `def cool(w, dt_real):`  (reference line 2157)
    /// Heat relaxes toward the star-light equilibrium (COOL_TAU real seconds; declared speed-up).
    pub fn cool(&mut self, w: &V, dt_real: &V) -> V {
        self.tr("cool", w);
        let simv = w.gk("sim");
        if simv.is_none() {
            return V::None;
        }
        let st = p03_p(w, 0);
        let a = 1.0 - (-dt_real.f() / COOL_TAU).exp();
        let n = self.sim_n(w);
        let ids = w.gk("ids");
        let heat = w.gk("heat");
        for k in 1..n {
            let p = p03_p(w, k);
            let r = ((p.x - st.x).powf(2.0) + (p.y - st.y).powf(2.0) + (p.z - st.z).powf(2.0)).sqrt();
            let nm = ids.at(k as i64);
            if p03_kind(nm.as_str()) != "moon" {
                continue;
            }
            let te = self.t_eq(&V::F(r)).f();
            let T = heat.get_or(nm.clone(), te).f();
            let te2 = self.t_eq(&V::F(r)).f();
            heat.set(nm, T + (te2 - T) * a);
        }
        V::None
    }

    /// `def energy(w):`  (reference line 2174)
    pub fn energy(&mut self, w: &V) -> V {
        V::F(p03_energy(w))
    }

    /// `def ang_mom(w):`  (reference line 2179)
    pub fn ang_mom(&mut self, w: &V) -> V {
        V::from(p03_angmom(w))
    }

    /// `def hand_kick(w, k, dv):`  (reference line 2184)
    /// YOUR HAND (boop): add dv to body k's velocity. Logged.
    pub fn hand_kick(&mut self, w: &V, k: &V, dv: &V) -> V {
        self.tr("hand_kick", w);
        let ki = k.us();
        let p = self.part(w, ki);
        let d = dv.v3();
        let q = p.pt();
        let e0 = 0.5 * q.m * (q.vx.powf(2.0) + q.vy.powf(2.0) + q.vz.powf(2.0));
        let q = p.pmut(|q| { q.vx += d[0]; q.vy += d[1]; q.vz += d[2]; *q });
        p03_addf(w, "E_ext", 0.5 * q.m * (q.vx.powf(2.0) + q.vy.powf(2.0) + q.vz.powf(2.0)) - e0);
        let line = format!("HAND boop {} dv {}", w.gk("ids").at(ki as i64).pystr(), pyfmt::fmt(norm3(d), ".3f"));
        w.gk("log").push(line);
        V::None
    }

    /// `def hand_set_vel(w, k, v):`  (reference line 2193)
    /// YOUR HAND (grab drag / throw): set body k's velocity. Logged by the caller.
    pub fn hand_set_vel(&mut self, w: &V, k: &V, v: &V) -> V {
        self.tr("hand_set_vel", w);
        let p = self.part(w, k.us());
        let d = v.v3();
        let q = p.pt();
        let e0 = 0.5 * q.m * (q.vx.powf(2.0) + q.vy.powf(2.0) + q.vz.powf(2.0));
        let q = p.pmut(|q| { q.vx = d[0]; q.vy = d[1]; q.vz = d[2]; *q });
        p03_addf(w, "E_ext", 0.5 * q.m * (q.vx.powf(2.0) + q.vy.powf(2.0) + q.vz.powf(2.0)) - e0);
        V::None
    }

    /// `def bodies(w):`  (reference line 2201)
    /// [(id, xyz, radius, mass, heat, particle index)] for the star (first) and the moons; ships / nukes left out.
    pub fn bodies(&mut self, w: &V) -> V {
        let simv = w.gk("sim");
        let mut out: Vec<V> = Vec::new();
        if simv.is_none() {
            return V::list(out);
        }
        let ids = w.gk("ids");
        let heat = w.gk("heat");
        let s = simv.sim_rc().borrow();
        let n = s.n();
        let il = ids.lref();
        for k in 0..n {
            let nm = &il[k];
            let kd = p03_kind(nm.as_str());
            if kd != "star" && kd != "moon" {
                continue;
            }
            let p = s.p(k);
            let ht = heat.get_or(nm.clone(), 0.0);
            out.push(tup![nm.clone(), p.xyz(), p.r, p.m, ht, V::I(k as i64)]);
        }
        V::list(out)
    }

    /// `def refill_slot(w):`  (reference line 2217)
    /// The first missing moon slot, or None when A/B/C are all alive. The user can keep the system empty.
    pub fn refill_slot(&mut self, w: &V) -> V {
        for nm in REFILL_ORDER {
            if !p03_has(w, nm) {
                return V::s(nm);
            }
        }
        V::None
    }

    /// `def _lift_phase(w, target=None, sense=1.0, with_clear=False, n_pl=None):`  (reference line 2225)
    /// Pick the spawn angle. 2026-10-24 (user: calculate, never simulate): the transfer is a known half ellipse
    /// (periapsis r0 at the spawn angle, apocenter = the slot). For each angle: when it crosses each moon's distance
    /// (Kepler's equation) and where that moon is then on its own orbit (+- a short window, by formula) -> the clearance;
    pub fn _lift_phase(&mut self, w: &V, target: &V, sense: &V, with_clear: &V, n_pl: &V) -> V {
        let st = p03_p(w, 0);
        let M0 = pymax(st.m, 1e-9);
        let target = if target.is_none() { 2.55 } else { target.f() };
        let sense = sense.f();
        let r0 = pymax(LIFT_R0, st.r + 0.12);
        let a_mid = 0.5 * (r0 + target);
        let v0 = (M0 * pymax(2.0 / r0 - 1.0 / a_mid, 0.0)).sqrt();
        let t_end = std::f64::consts::PI * (pymax(a_mid, 1e-6).powf(3.0) / M0).sqrt() * 1.12 + 0.2;
        let mut moons: Vec<(V, V, f64)> = Vec::new();
        for nm in w.gk("ids").iter_vec() {
            if p03_kind(nm.as_str()) != "moon" {
                continue;
            }
            let rel = self._rel(w, &nm);
            let rm = p03_p(w, p03_idx_k(w, nm.as_str())).r;
            moons.push((rel.at(0), rel.at(1), rm));
        }
        let retro = sense < 0.0 || n_pl.is_some();
        let (e1, e2): (V3, V3) = if n_pl.is_none() { ([0.0; 3], [0.0; 3]) } else {
            let b = self._plane_basis(n_pl);
            (b.at(0).v3(), b.at(1).v3())
        };
        let dts: &[f64] = if retro { &[-RETRO_LIFT_DT, -0.3, -0.15, 0.0, 0.15, 0.3, RETRO_LIFT_DT] } else { &[-0.3, -0.15, 0.0, 0.15, 0.3] };
        let drs: &[f64] = if retro { &[-RETRO_LIFT_DR, 0.0, RETRO_LIFT_DR] } else { &[0.0] };
        let need = if retro { RETRO_LIFT_CLEAR } else { 0.12 };
        let wc = with_clear.truthy();
        let (mut best, mut best_clear) = (0.0f64, -9.9f64);
        let M0v = V::F(M0);
        for i in 0..24 {
            let a = 2.0 * std::f64::consts::PI * (i as f64) / 24.0;
            let (x, v): (V3, V3) = if n_pl.is_none() {
                (scale3([a.cos(), a.sin(), 0.0], r0), scale3([-a.sin(), a.cos(), 0.0], sense * v0))
            } else {
                (scale3(add3(scale3(e1, a.cos()), scale3(e2, a.sin())), r0),
                 scale3(add3(scale3(e1, -a.sin()), scale3(e2, a.cos())), v0))
            };
            let (xv, vv) = (V::from(x), V::from(v));
            let mut clear = 9.9f64;
            for (xm, vm, rm) in &moons {
                let R = norm3(xm.v3());
                for dr in drs {
                    let tcs = self.kepler_crossing_times(&xv, &vv, &M0v, &V::F(R + dr), &V::F(t_end));
                    for tc in tcs.iter_vec() {
                        for dt in dts {
                            let t = V::F(pymax(tc.f() + dt, 0.0));
                            let xl = self.kepler_propagate(&xv, &vv, &t, &M0v).at(0).v3();
                            let xo = self.kepler_propagate(xm, vm, &t, &M0v).at(0).v3();
                            clear = pymin(clear, norm3(sub3(xl, xo)) - rm - LIFT_R);
                        }
                    }
                }
            }
            if clear > best_clear {
                best = a;
                best_clear = clear;
            }
            if clear > need {
                return if wc { tup![a, clear] } else { V::F(a) };
            }
        }
        if wc { tup![best, best_clear] } else { V::F(best) }
    }

    /// `def lift_star(w, slot=None, pos=None):`  (reference line 2270)
    /// REFILL SHOT: take LIFT_M from the star and put it on the transfer orbit (periapsis LIFT_R0, apocenter = the
    /// missing slot's home). Momentum is conserved by the star's tiny recoil; the angular momentum the new orbit carries
    /// is booked in L_ext (a point star has no spin to absorb it). The normal team then catches it at apocenter.
    pub fn lift_star(&mut self, w: &V, slot: &V, pos: &V) -> V {
        self.tr("lift_star", w);
        let simv = w.gk("sim");
        if simv.is_none() {
            return V::None;
        }
        let slot = if slot.is_none() { self.refill_slot(w) } else { slot.clone() };
        if slot.is_none() || w.gk("ids").contains(&slot) {
            return V::None;
        }
        let st = p03_p(w, 0);
        let M0 = st.m;
        let mt = self.mass_target(&slot);
        let mut m_d = if mt.truthy() { mt.f() } else { LIFT_M };
        let mut m = pymin(self.LIFT_X * m_d, 0.25 * M0);
        if slot.str_eq(FEED_SLOT) {
            let gg = self.GW * self.GH;
            let room = 0.9 * pymax(gg as f64 - w.get_or("ring_alive", V::I(gg)).f(), 0.0) * self.RING_GRAIN_M;
            m = pymin(m, room);
            if m < 0.2 * LIFT_M {
                w.gk("log").push(format!("RING FEED: no room in the ring for a feed moon ({}) -- no lift", pyfmt::fmt(room, ".1e")));
                return V::None;
            }
            m_d = m;
        }
        if m < 0.5 * m_d {
            w.gk("log").push("REFILL: the star is too light for another lift");
            return V::None;
        }
        let home = w.gk("home").get_or(slot.clone(), 2.55);
        let target = self.lift_target(w, &slot).f();
        let r0 = pymax(LIFT_R0, st.r + 0.12);
        let a_mid = 0.5 * (r0 + target);
        let v0 = (M0 * pymax(2.0 / r0 - 1.0 / a_mid, 0.0)).sqrt();
        let farm = w.g("farm");
        let sense = if (slot.str_eq(FEED_SLOT) && w.g("feed").og("retro").truthy())
            || (farm.og("retro").truthy() && farm.og("slot") == slot) { -1.0 } else { 1.0 };
        let n_pl = self._plane_n(w, &slot);
        let lp = self._lift_phase(w, &V::F(target), &V::F(sense), &V::B(true), &n_pl);
        let (phi, clr) = (lp.at(0).f(), lp.at(1).f());
        if sense < 0.0 && clr < RETRO_LIFT_CLEAR {
            w.gk("log").push(format!("RETRO LIFT of {}: no safe crossing of the moons' lanes at the blast (clear {}) -- no lift",
                slot.pystr(), pyfmt::fmt(clr, "+.2f")));
            return V::None;
        }
        let (xs, vs) = (st.xyz(), st.vxyz());
        let (x, v): (V3, V3) = if n_pl.is_none() {
            (add3(xs, scale3([phi.cos(), phi.sin(), 0.0], r0)), add3(vs, scale3([-phi.sin(), phi.cos(), 0.0], sense * v0)))
        } else {
            let b = self._plane_basis(&n_pl);
            let (e1, e2) = (b.at(0).v3(), b.at(1).v3());
            (add3(xs, scale3(add3(scale3(e1, phi.cos()), scale3(e2, phi.sin())), r0)),
             add3(vs, scale3(add3(scale3(e1, -phi.sin()), scale3(e2, phi.cos())), v0)))
        };
        let L0 = p03_angmom(w);
        let vst = div3(sub3(scale3(vs, M0), scale3(v, m)), M0 - m);
        {
            let pst = self.part(w, 0);
            pst.pmut(|q| { q.m = M0 - m; q.vx = vst[0]; q.vy = vst[1]; q.vz = vst[2]; });
        }
        let r_d = MOONS.iter().find(|mm| slot.str_eq(mm.0)).map(|mm| mm.3);
        let r_l = match r_d { None => LIFT_R, Some(rd) => rd * (m / m_d).powf(1.0 / 3.0) };
        self.sim_add(w, m, r_l, x, v);
        w.gk("ids").push(slot.clone());
        let te = self.t_eq(&V::F(r0));
        w.gk("heat").set(slot.clone(), te);
        w.gk("home").set(slot.clone(), home);
        let mt2 = self.mass_target(&slot);
        w.gk("mass0").set(slot.clone(), if mt2.truthy() { mt2 } else { V::F(m) });
        let t = self.sim_t(w);
        w.set("demo_ok_t", t + DEMO_COOL);
        let nr = p03_inc(&w.gk("n_refill"));
        w.set("n_refill", nr);
        {
            let dl = sub3(p03_angmom(w), L0);
            let le = w.gk("L_ext");
            let mut a = le.arr_mut();                    // in place, like numpy's +=
            for j in 0..3 { a.data[j] += dl[j]; }
        }
        let q = if pos.is_none() { V::from(p03_p(w, 0).xyz()) } else { V::arr1(pos.fvec()) };
        p03_flash(w, tup![q, t, STAR_LIFT_J]);
        w.gk("log").push(format!("REFILL: lifted {} ({} % of its design) from the star -> {} at r {}, transfer apocenter {}, launch speed {}; waiting for the catch",
            pyfmt::fmt(m, ".2e"), pyfmt::fmt(m / m_d * 100.0, ".0f"), slot.pystr(), pyfmt::fmt(r0, ".2f"),
            pyfmt::fmt(target, ".2f"), pyfmt::fmt(v0, ".3f")));
        slot
    }

    /// `def _pp(w, nm):`  (reference line 2345)
    pub fn _pp(&mut self, w: &V, nm: &V) -> V {
        let k = p03_idx_k(w, nm.as_str());
        self.part(w, k)
    }

    /// `def _xv(p):`  (reference line 2349)
    pub fn _xv(&mut self, p: &V) -> V {
        let q = p.pt();
        tup![q.xyz(), q.vxyz()]
    }

    /// `def grav(w, x, skip=None):`  (reference line 2353)
    /// Gravity of the star + moons at x (what every body feels; ships use it to plan).
    pub fn grav(&mut self, w: &V, x: &V, skip: &V) -> V {
        let mut a = self.ring_acc(w, x).v3();
        let xx = x.v3();
        let simv = w.gk("sim");
        if simv.is_some() {
            let ids = w.gk("ids");
            let il = ids.lref();
            let s = simv.sim_rc().borrow();
            for k in 0..s.n() {
                let nm = &il[k];
                let kd = p03_kind(nm.as_str());
                if kd != "star" && kd != "moon" {
                    continue;
                }
                if nm == skip {
                    continue;
                }
                let p = s.p(k);
                let d = sub3(p.xyz(), xx);
                let r2 = pymax(dot3(d, d), 1e-9);
                let den = r2 * r2.sqrt();
                let m = p.m;
                for j in 0..3 { a[j] += m * d[j] / den; }
            }
        }
        V::from(a)
    }

    /// `def wanted_vel(w, x, a_home, m_self):`  (reference line 2365)
    /// The home-orbit velocity field: circular speed at the body's distance, plus a capped pull back to radius a_home
    /// and to the ring plane. The ships push a moon toward this (and fly their own park orbit with it).
    pub fn wanted_vel(&mut self, w: &V, x: &V, a_home: &V, m_self: &V) -> V {
        let st = p03_p(w, 0);
        let (xs, vs) = (st.xyz(), st.vxyz());
        let rel = sub3(x.v3(), xs);
        let rho = pymax(np::hypot2(rel[0], rel[1]), 1e-6);
        let er = [rel[0] / rho, rel[1] / rho, 0.0];
        let et = [-er[1], er[0], 0.0];
        let vc = ((st.m + m_self.f()) / rho).sqrt();
        let vr = np::clip(-K_HOME * (rho - a_home.f()), -VR_MAX, VR_MAX);
        let vz = np::clip(-K_HOME * rel[2], -VR_MAX, VR_MAX);
        V::from(add3(add3(add3(vs, scale3(et, vc)), scale3(er, vr)), [0.0, 0.0, vz]))
    }

    /// `def _orbit_a(w, nm):`  (reference line 2386)
    pub fn _orbit_a(&mut self, w: &V, nm: &V) -> V {
        let (a, r) = p03_orbit_a(w, nm.as_str());
        tup![a, r]
    }

    /// `def _hs_f(th):`  (reference line 2395)
    pub fn _hs_f(&mut self, th: &V) -> V {
        V::F(p03_hs_f(th.f()))
    }

    /// `def pair_state(w):`  (reference line 2399)
    /// (C, theta, da, mean a, masses) of the horseshoe pair, or None if one of them is gone.
    pub fn pair_state(&mut self, w: &V) -> V {
        match p03_pair_state(w) { Some(ps) => p03_ps_v(&ps), None => V::None }
    }

    /// `def _pair_hs_target(w, nm, ps):`  (reference line 2412)
    /// The horseshoe lane moon nm (A or B) should be on right now, from the pair state ps.
    pub fn _pair_hs_target(&mut self, w: &V, nm: &V, ps: &V) -> V {
        let p: [f64; 7] = [ps.atf(0), ps.atf(1), ps.atf(2), ps.atf(3), ps.atf(4), ps.atf(5), ps.atf(6)];
        V::F(p03_hs_target(w, nm.as_str(), &p))
    }

    /// `def _orbit_e(w, nm):`  (reference line 2425)
    /// Eccentricity of moon nm's orbit round the star (osculating).
    pub fn _orbit_e(&mut self, w: &V, nm: &V) -> V {
        V::F(p03_orbit_e(w, nm.as_str()))
    }

    /// `def _pair_opening(w):`  (reference line 2433)
    /// Is the pair's angle apart growing? A ahead of B (signed phi) and A on the inner (faster) lane -> A pulls away.
    pub fn _pair_opening(&mut self, w: &V) -> V {
        let o = self._ovt_state(w);
        V::B(o.atf(0) * o.atf(1) < 0.0)
    }

    /// `def pair_entry(w):`  (reference line 2439)
    /// PAIR LANE ENTRY (2026-10-28): the pair member off its lane by more than PAIR_FAR_SIZE and what it does now:
    /// ("park", nm) = it waits PAIR_PARK inside / outside the horseshoe lane; ("cross", nm) = it crosses into the lane
    /// (started with the partner > PAIR_INSERT_DEG away and opening; latched until it is in the lane or PAIR_ENTRY_MAX).
    pub fn pair_entry(&mut self, w: &V) -> V {
        let Some(ps) = p03_pair_state(w) else {
            w.set("pair_entry", V::None);
            return V::None;
        };
        let t = self.sim_t(w);
        let mut far: Vec<(f64, &'static str)> = Vec::new();
        for nm in PAIR {
            let err = (p03_orbit_a(w, nm).0 / p03_hs_target(w, nm, &ps) - 1.0).abs();
            if err > PAIR_FAR_SIZE {
                far.push((err, nm));
            }
        }
        let pe = w.g("pair_entry");
        if pe.is_some() {
            let pm = pe.gk("moon");
            let in_far = far.iter().any(|f| pm.str_eq(f.1));
            let pt0 = pe.gk("t0").f();
            if in_far && t - pt0 <= PAIR_ENTRY_MAX {
                return tup!["cross", pm];
            }
            w.gk("log").push(format!("PAIR ENTRY: {} is {} after {} su", pm.pystr(),
                if !in_far { "in the horseshoe lane" } else { "still off its lane" }, pyfmt::fmt(t - pt0, ".1f")));
            w.set("pair_entry", V::None);
        }
        if far.is_empty() {
            w.set("pair_park", V::None);
            return V::None;
        }
        // max(far): tuples (err, nm) compared lexicographically, the first maximum kept
        let mut mx = far[0];
        for f in &far[1..] {
            if f.0 > mx.0 || (f.0 == mx.0 && f.1 > mx.1) {
                mx = *f;
            }
        }
        let nm = mx.1;
        let e = p03_orbit_e(w, nm);
        let partner = if nm == PAIR[0] { PAIR[1] } else { PAIR[0] };
        let p_ok = (p03_orbit_a(w, partner).0 / p03_hs_target(w, partner, &ps) - 1.0).abs() < PAIR_BAND_SIZE
            && p03_orbit_e(w, partner) < PAIR_ENTRY_E;
        if ps[1] > np::radians(PAIR_INSERT_DEG) && self._pair_opening(w).truthy() && e < PAIR_ENTRY_E && p_ok {
            w.set("pair_entry", dict! {"moon" => nm, "t0" => t});
            w.set("pair_park", V::None);
            let line = format!("PAIR ENTRY: {} crosses into the horseshoe lane ({} deg from its partner and opening; lane {} -> {})",
                nm, pyfmt::fmt(np::degrees(ps[1]), ".0f"), pyfmt::fmt(p03_orbit_a(w, nm).0, ".2f"),
                pyfmt::fmt(p03_hs_target(w, nm, &ps), ".2f"));
            w.gk("log").push(line);
            return tup!["cross", nm];
        }
        if !w.g("pair_park").str_eq(nm) {
            w.set("pair_park", nm);
            let inside = p03_orbit_a(w, nm).0 < p03_hs_target(w, nm, &ps);
            let tail = if p_ok { String::new() } else { format!("; {partner} is off its own lane and gets fixed first") };
            let line = format!("PAIR ENTRY: {} is {} % off its lane (e {}) -- it parks {} {} until it is round (e < {}) and its partner is {} deg away and opening ({} deg now{})",
                nm, pyfmt::fmt(mx.0 * 100.0, ".0f"), pyfmt::fmt(e, ".2f"), pyfmt::fmt(PAIR_PARK, ".2f"),
                if inside { "inside" } else { "outside" }, pyfmt::repr_f(PAIR_ENTRY_E), pyfmt::fmt(PAIR_INSERT_DEG, ".0f"),
                pyfmt::fmt(np::degrees(ps[1]), ".0f"), tail);
            w.gk("log").push(line);
        }
        tup!["park", nm]
    }

    /// `def pair_exempt(w, nm):`  (reference line 2484)
    /// The pair gate never pauses the lane entry (a member parking or crossing) nor the fix of a member inside the
    /// death band (PAIR_BAND_SIZE off the horseshoe lane): coasting through the pass there IS the collision.
    pub fn pair_exempt(&mut self, w: &V, nm: &V) -> V {
        let pe = self.pair_entry(w);
        if pe.is_some() && pe.at(1) == *nm {
            return V::B(true);
        }
        let ps = p03_pair_state(w);
        let Some(ps) = ps else { return V::B(false) };
        if !PAIR.iter().any(|n| nm.str_eq(n)) {
            return V::B(false);
        }
        let aT = p03_hs_target(w, nm.as_str(), &ps);
        let p = p03_p(w, p03_idx_k(w, nm.as_str()));
        if (p03_orbit_a(w, nm.as_str()).0 / aT - 1.0).abs() > PAIR_BAND_SIZE {
            return V::B(true);
        }
        let oe = self.orbit_err(w, &V::from(p.xyz()), &V::from(p.vxyz()), &V::F(p.m), &V::F(aT)).f();
        V::B(oe > 2.0 * D_SHAPE)
    }

    /// `def target_a(w, nm):`  (reference line 2499)
    /// The orbit size moon nm should have right now (see above); a single moon: its home distance.
    pub fn target_a(&mut self, w: &V, nm: &V) -> V {
        if PAIR.iter().any(|n| nm.str_eq(n)) {
            if let Some(ps) = p03_pair_state(w) {
                let n = nm.as_str();
                let aT = p03_hs_target(w, n, &ps);
                let pe = self.pair_entry(w);
                if pe.is_some() && pe.at(0).str_eq("park") && pe.at(1) == *nm {
                    let aP = p03_orbit_a(w, if n == PAIR[0] { PAIR[1] } else { PAIR[0] }).0;
                    return V::F(if p03_orbit_a(w, n).0 < aP { aP - PAIR_PARK } else { aP + PAIR_PARK });
                }
                return V::F(aT);
            }
        }
        w.gk("home").get_or(nm.clone(), 1.0)
    }

    /// `def lift_target(w, slot):`  (reference line 2513)
    /// The lift's transfer apocenter: the slot's home; a pair member whose partner is alive is caught on the parking
    /// lane inside the horseshoe lane and joins it by the PAIR LANE ENTRY rule.
    pub fn lift_target(&mut self, w: &V, slot: &V) -> V {
        if PAIR.iter().any(|n| slot.str_eq(n)) && p03_has(w, if slot.str_eq(PAIR[0]) { PAIR[1] } else { PAIR[0] }) {
            return V::F(PAIR_A - PAIR_PARK);
        }
        w.gk("home").get_or(slot.clone(), 2.55)
    }

    /// `def _pair_sep(w):`  (reference line 2521)
    pub fn _pair_sep(&mut self, w: &V) -> V {
        if !PAIR.iter().all(|n| p03_has(w, n)) {
            return V::F(9.9);
        }
        let a = p03_p(w, p03_idx_k(w, PAIR[0])).xyz();
        let b = p03_p(w, p03_idx_k(w, PAIR[1])).xyz();
        V::F(norm3(sub3(a, b)))
    }

    /// `def pair_busy(w):`  (reference line 2528)
    /// PAIR GATE (2026-10-28): the horseshoe pair is inside its swap window (< PAIR_GATE_DEG apart): no fix / trim
    /// pushes on either of them (a danger rescue ignores this).
    pub fn pair_busy(&mut self, w: &V) -> V {
        V::B(matches!(p03_pair_state(w), Some(ps) if ps[1] < np::radians(PAIR_GATE_DEG)))
    }

    /// `def pair_over_budget(w):`  (reference line 2535)
    /// PAIR BUDGET (2026-10-28): the pair member to trim first (the fatter vs its design), or None.
    pub fn pair_over_budget(&mut self, w: &V) -> V {
        if !PAIR.iter().all(|n| p03_has(w, n)) {
            return V::None;
        }
        for n in PAIR {
            if !self.mass_target(&V::s(n)).truthy() {
                return V::None;
            }
        }
        let mA = p03_p(w, p03_idx_k(w, PAIR[0])).m;
        let mB = p03_p(w, p03_idx_k(w, PAIR[1])).m;
        if mA + mB <= PAIR_BUDGET {
            return V::None;
        }
        // max(PAIR, key=...): the first maximum wins
        let mut best: Option<(f64, &str)> = None;
        for n in PAIR {
            let key = p03_p(w, p03_idx_k(w, n)).m / self.mass_target(&V::s(n)).f();
            match best {
                None => best = Some((key, n)),
                Some((bk, _)) => if key > bk { best = Some((key, n)) },
            }
        }
        V::s(best.unwrap().1)
    }

    /// `def _danger_moons(w):`  (reference line 2544)
    /// 2026-11-05 (user: B lost twice in DUAL RING): the moons heading for the star -- the team's DANGER rule (periapsis
    /// < DANGER_Q), minus a PLANNED dive (the feed impactor above Roche, the star mode's own moon in its sling). -> {nm: q}
    pub fn _danger_moons(&mut self, w: &V) -> V {
        let out = V::new_dict();
        let fdv = { let f = w.g("feed"); if f.truthy() { f } else { V::new_dict() } };
        let st = { let s = w.g("star"); if s.truthy() { s } else { V::new_dict() } };
        let farm = w.g("farm");
        let ids = w.gk("ids").iter_vec();
        for (k, nm) in ids.iter().enumerate() {
            if p03_kind(nm.as_str()) != "moon" {
                continue;
            }
            let sub = fdv.g("sub");
            if *nm == fdv.g("imp") && ["guide", "brake", "plunge", "oberth"].iter().any(|s| sub.str_eq(s)) {
                continue;
            }
            let mode = w.g("mode");
            let phase = st.g("phase");
            if STAR_KINDS.iter().any(|s| mode.str_eq(s)) && *nm == st.get_or("moon", "C")
                && !(phase.str_eq("hold") || phase.is_none()) {
                continue;
            }
            if *nm == w.g("refill_catch") || *nm == farm.og("slot") {
                continue;
            }
            let q = p03_peri_k(w, p03_idx_k(w, nm.as_str()));
            if q < DANGER_Q {
                out.set(nm.clone(), q);
            }
        }
        out
    }

    /// `def _pair_off(w):`  (reference line 2565)
    /// 2026-11-05 (12:27 test: the pair's C sank to 1.13 in DUAL RING -- the team held C or trimmed, never fixed the
    /// pair): the horseshoe out of its C band, judged away from the close pass, as the team's pair_off_start.
    pub fn _pair_off(&mut self, w: &V) -> V {
        let Some(ps) = p03_pair_state(w) else { return V::B(false) };
        if w.g("coast").truthy() || ps[1] <= np::radians(60.0) || self.pair_entry(w).is_some() {
            return V::B(false);
        }
        let lo = w.get_or("mode_c_lo", PAIR_C_LO).f() - PAIR_HYST;
        let hi = w.get_or("mode_c_hi", PAIR_C_HI).f() + PAIR_HYST;
        V::B(!(lo <= ps[0] && ps[0] <= hi))
    }

    /// `def _pair_fat(w):`  (reference line 2574)
    /// 2026-11-05: a pair member above PAIR_FEED_WAIT x its design mass, or the horseshoe out of its C band (the retro
    /// feed waits for the trim / the fix: a feed takes the team away and the pair collided, 12:16 test).
    pub fn _pair_fat(&mut self, w: &V) -> V {
        if let Some(ps) = p03_pair_state(w) {
            let lo = w.get_or("mode_c_lo", PAIR_C_LO).f() - PAIR_HYST;
            let hi = w.get_or("mode_c_hi", PAIR_C_HI).f() + PAIR_HYST;
            if !(lo <= ps[0] && ps[0] <= hi) {
                return V::B(true);
            }
        }
        for n in PAIR {
            if !p03_has(w, n) {
                continue;
            }
            let mt = self.mass_target(&V::s(n));
            if !mt.truthy() {
                continue;
            }
            if p03_p(w, p03_idx_k(w, n)).m > PAIR_FEED_WAIT * self.mass_target(&V::s(n)).f() {
                return V::B(true);
            }
        }
        V::B(false)
    }
}
