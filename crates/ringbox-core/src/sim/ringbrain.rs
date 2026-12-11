//! ringbrain.py -- the RL BRAIN: goal sheet, reward Ledger, observation, the numpy MLP forward, the tick.
//! _B = self.rb_B (a V dict, see ringbrain_init_state); the Ledger object = a V dict in _B["ledger"].
//!
//! Differences from the Python (documented):
//!  - _B["rng"] (numpy default_rng) is a private xorshift64* stream (V::L([V::I(state)]), seeded from the clock); it is
//!    only used for NON-greedy actions (farm training), never on the live greedy brain.
//!  - the Ledger.step `try/except` in tick is not mirrored for Rust panics (a Python exception in the reward would be
//!    logged as "BRAIN ledger error"; here it panics) -- no such exception path is known in the live code.
//!  - S._ovt_lanes does not exist in sim.py: goal_sheet in slingshot mode with an overtake panics with the same
//!    AttributeError the Python raises.
//!  - np.exp of a float32 log_std is computed in f32 (Rust's expf, may differ from numpy's by an ulp).
#![allow(unused_imports, unused_variables, unused_mut, unreachable_code)]
use crate::rb::{Api, Rb};
use crate::value::{Arr, V, V3};
use crate::consts::*;
use crate::np;
use crate::pyfmt;
use crate::{dict, list, tup};
use super::losslog::{ll_write_npz, LlNpy};
use std::f64::consts::PI;

const N_SLOT: usize = RB_N_SLOT as usize;
const SLOT_F: usize = RB_SLOT_F as usize;
const OBS_N: usize = RB_OBS_N as usize;
const N_DISC: usize = RB_N_DISC as usize;
const N_CONT: usize = RB_N_CONT as usize;

fn rb_in(v: &V, list: &[&str]) -> bool { matches!(v, V::S(s) if list.contains(&&**s)) }
/// `x or {}`
fn rb_or_dict(x: V) -> V { if x.truthy() { x } else { V::new_dict() } }
fn rb_dtype(d: &str) -> &'static str {
    match &d[1..] {
        "f8" => "f8", "f4" => "f4", "f2" => "f2", "i8" => "i8", "i4" => "i4", "i2" => "i2", "i1" => "i1",
        "u8" => "u8", "u4" => "u4", "u2" => "u2", "u1" => "u1", "b1" => "?", _ => "f8",
    }
}
/// str(OSError) for a path: "[Errno 2] No such file or directory: '/x'"
fn rb_oserr(e: &std::io::Error, path: &str) -> String {
    match e.raw_os_error() {
        Some(n) => {
            let msg = e.to_string();
            let msg = msg.split(" (os error").next().unwrap_or("").to_string();
            format!("[Errno {n}] {msg}: {}", pyfmt::repr_str(path))
        }
        None => e.to_string(),
    }
}
/// os.path.getmtime
fn rb_mtime(path: &str) -> Result<f64, String> {
    let md = std::fs::metadata(path).map_err(|e| rb_oserr(&e, path))?;
    let m = md.modified().map_err(|e| rb_oserr(&e, path))?;
    let d = m.duration_since(std::time::UNIX_EPOCH).map_err(|_| "bad mtime".to_string())?;
    Ok(d.as_secs() as f64 + d.subsec_nanos() as f64 * 1e-9)
}
fn rb_arr(x: &V) -> Vec<f64> { x.fvec() }

impl Rb {
    // ------------------------------------------------------------ rng (non-greedy actions only)
    fn rb_next(&mut self, rng: &V) -> f64 {
        let mut x = match rng { V::L(_) => rng.at(0).i() as u64, _ => 0x9e3779b97f4a7c15 };
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        if let V::L(_) = rng { rng.set_at(0, V::I(x as i64)); }
        (x.wrapping_mul(0x2545f4914f6cdd1d) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn rb_normal(&mut self, rng: &V) -> f64 {
        // Box-Muller
        let u1 = 1.0 - self.rb_next(rng);
        let u2 = self.rb_next(rng);
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }

    /// ringbrain.py module level: `_B = dict(net=None, mtime=None, poll=-1e9, t=-1e9, greedy=True, rec=None, prev=None, rng=..., ...)` -- the initial state dict
    pub fn ringbrain_init_state(&mut self) -> V {
        let seed = (self.clock.time().to_bits() ^ (self.clock.monotonic().to_bits().rotate_left(29)) ^ 0x9e3779b97f4a7c15) | 1;
        let b = dict! {"net" => V::None, "mtime" => V::None, "poll" => -1e9, "t" => -1e9, "greedy" => true, "rec" => V::None,
            "prev" => V::None, "rng" => list![V::I(seed as i64)], "ledger" => V::None, "ledger_err" => -1e9};
        self.rb_B = b.clone();
        b
    }

    /// `def move_busy(S, w):`  (reference line 55)
    /// Is the team on a move right now? (a job target, a ring feed or a herd)
    pub fn ringbrain_move_busy(&mut self, S: &V, w: &V) -> V {
        let tm = rb_or_dict(w.g("team"));
        V::B(tm.g("target").truthy() || w.g("feed").truthy())
    }

    /// `def stir_charge(S, w, now, st):`  (reference line 61)
    /// One decision's disturbance charge in tolerance units (0..GAP_CAP). st = dict(stir=None, busy_t=-1e9), updated.
    pub fn ringbrain_stir_charge(&mut self, S: &V, w: &V, now: &V, st: &V) -> V {
        let stir = w.get_or("ring_stir", 0.0).f();
        let now = now.f();
        if self.ringbrain_move_busy(S, w).truthy() {
            st.set("busy_t", now);
        }
        let prev = st.g("stir");
        st.set("stir", stir);
        if prev.is_none() || now - st.gk("busy_t").f() > RB_STIR_TAIL {
            return V::F(0.0);
        }
        V::F(np::pymin(np::pymax(0.0, stir - prev.f()) / RB_TOL_STIR, RB_GAP_CAP))
    }

    // ------------------------------------------------------------ class Ledger
    fn rb_ledger_new(&mut self) -> V {
        dict! {"t" => V::None, "stir" => dict!{"stir" => V::None, "busy_t" => -1e9}, "present" => V::None,
            "over" => V::new_dict(), "out_since" => V::new_dict(), "mode" => V::None, "formed" => true,
            "ring_prev" => V::None, "wreck_prev" => V::None,
            "comps" => dict!{"orb" => 0.0, "mass" => 0.0, "ring" => 0.0, "stir" => 0.0, "wreck" => 0.0, "lift" => 0.0,
                "feed" => 0.0, "trim" => 0.0, "recover" => 0.0, "form" => 0.0}}
    }

    /// Ledger.step(S, w, now) -> (reward, parts)
    fn rb_ledger_step(&mut self, S: &V, L: &V, w: &V, now: f64) -> (f64, V) {
        let lt = L.gk("t");
        let dt = if lt.is_none() { 0.0 } else { np::pymax(0.0, now - lt.f()) };
        L.set("t", now);
        let g = self.ringbrain_goal_sheet(S, w);
        let gp_parts = self.ringbrain_gap(S, w, &g);
        let parts = gp_parts.at(1);
        let c_orb = RB_W_ORB * parts.gk("orb").f() * dt;
        let c_mass = RB_W_MASS * parts.gk("mass").f() * dt;
        let c_ring = RB_W_RING * parts.gk("ring").f() * dt;
        let st = L.gk("stir");
        let c_stir = RB_W_STIR * self.ringbrain_stir_charge(S, w, &V::F(now), &st).f()
            * (if w.g("feed").truthy() { RB_STIR_FEED } else { 1.0 });
        let nw = w.get_or("n_wreck", 0i64).i();
        let wp = L.gk("wreck_prev");
        let dw = if wp.is_none() { 0 } else { std::cmp::max(0, nw - wp.i()) };
        L.set("wreck_prev", nw);
        let c_wreck = RB_P_WRECK * dw as f64;
        let ev = dict! {"lift" => 0.0, "feed" => 0.0, "trim" => 0.0, "recover" => 0.0, "form" => 0.0};
        let add = |k: &str, x: f64| { let v = ev.gk(k).f(); ev.set(k, v + x); };
        let rf = w.get_or("ring_frac", 1.0).f();
        let ring = g.gk("ring");
        let (lo, hi) = (ring.at(0).f(), ring.at(1).f());
        let moons = V::new_set();
        for nm in w.gk("ids").iter_vec() {
            if self.kind(&nm).str_eq("moon") { moons.push(nm); }
        }
        let slots = g.gk("slots");
        let present = L.gk("present");
        if present.is_some() {
            for nm in moons.keys() {
                if present.contains(&nm) { continue; }
                if nm.str_eq(FEED_SLOT) {
                    let rp = L.gk("ring_prev");
                    if rp.is_some() && rp.f() < lo {
                        add("lift", RB_B_LIFT);
                    }
                } else if slots.has(nm.clone()) && slots.gk(nm.clone()).gk("keep").truthy() {
                    add("lift", RB_B_LIFT);
                }
            }
        }
        L.set("present", moons);
        let rp = L.gk("ring_prev");
        if rp.is_some() {
            add("feed", RB_B_FEED * np::pymax(0.0, np::pymin(rf, lo) - np::pymin(rp.f(), lo)) / 0.10);
        }
        L.set("ring_prev", rf);
        let over = L.gk("over");
        let out_since = L.gk("out_since");
        let ids = w.gk("ids");
        for (nm, e) in slots.items() {
            if e.gk("mass").is_none() || !ids.contains(&nm) {
                out_since.pop(nm.clone());
                continue;
            }
            let p = self._pp(w, &nm);
            let ratio = p.pt().m / e.gk("mass").f();
            if ratio > self.TRIM_HI {
                let o = np::pymax(over.get_or(nm.clone(), 0.0).f(), ratio);
                over.set(nm.clone(), o);
            } else if over.has(nm.clone()) && ratio <= self.TRIM_LO + RB_TRIM_PAY_MARGIN {
                let peak = over.pop(nm.clone()).f();
                add("trim", RB_B_TRIM * np::pymax(0.0, peak - np::pymax(ratio, 1.0)) / 0.10);
            }
            if !e.gk("keep").truthy() {
                out_since.pop(nm.clone());
                continue;
            }
            let og = self.ringbrain_slot_err(S, w, &nm, &e).f() / RB_TOL_ORB;
            if og > 1.0 {
                out_since.setdefault(nm.clone(), now);
            } else if og < 0.5 && out_since.has(nm.clone()) {
                if now - out_since.pop(nm.clone()).f() >= RB_RECOVER_MIN_OUT {
                    add("recover", RB_B_RECOVER);
                }
            }
        }
        let mode = g.gk("mode");
        if mode != L.gk("mode") {
            let was_none = L.gk("mode").is_none();
            L.set("mode", mode.clone());
            L.set("formed", was_none);
        }
        if !L.gk("formed").truthy() && parts.gk("orb").f() < 1.0 && parts.gk("mass").f() < 1.0
            && slots.items().iter().filter(|(_, e)| e.gk("keep").truthy()).all(|(nm, _)| ids.contains(nm)) {
            L.set("formed", true);
            add("form", RB_B_FORM);
        }
        let evs: Vec<f64> = ev.values().iter().map(|x| x.f()).collect();
        let r = -(c_orb + c_mass + c_ring + c_stir + c_wreck) + np::py_sum(&evs);
        let comps = L.gk("comps");
        for (k, v) in [("orb", c_orb), ("mass", c_mass), ("ring", c_ring), ("stir", c_stir), ("wreck", c_wreck)] {
            let c = comps.gk(k).f();
            comps.set(k, c - v);
        }
        for (k, v) in ev.items() {
            let c = comps.gk(k.clone()).f();
            comps.set(k, c + v.f());
        }
        (r, parts)
    }

    /// `def slot_names(S):`  (reference line 149)
    pub fn ringbrain_slot_names(&mut self, S: &V) -> V {
        let mut v: Vec<V> = MOONS.iter().map(|m| V::s(m.0)).collect();
        v.extend(RB_EXTRA_SLOTS.iter().map(|s| V::s(s)));
        v.truncate(N_SLOT);
        V::list(v)
    }

    /// `def _wrap(a):`  (reference line 153)
    pub fn ringbrain__wrap(&mut self, a: &V) -> V {
        V::F(np::pymod(a.f() + PI, 2.0 * PI) - PI)
    }

    /// `def goal_sheet(S, w):`  (reference line 161)
    pub fn ringbrain_goal_sheet(&mut self, S: &V, w: &V) -> V {
        let mode = w.get_or("mode", MODE_NORMAL);
        let fd = rb_or_dict(w.g("feed"));
        let tm = w.gk("team");
        let ids = w.gk("ids");
        let ros = mode.str_eq(MODE_ROSETTE) && w.g("rosette").is_some();
        let pair = PAIR.iter().all(|n| ids.contains_str(n));
        let ovt = mode.str_eq(MODE_SLING) && w.g("overtake").is_some() && pair;
        if ovt {
            panic!("AttributeError: '_NS' object has no attribute '_ovt_lanes'");
        }
        let lanes = V::new_dict();
        let late = 0.0;
        let star = if rb_in(&mode, STAR_KINDS) { rb_or_dict(w.g("star")) } else { V::new_dict() };
        let form = rb_in(&mode, TRACK_MODES) && w.g("form").is_some();
        let g = V::new_dict();
        for nm in self.ringbrain_slot_names(S).iter_vec() {
            let mt = self.mass_target(&nm);
            let e = dict! {"keep" => mt.is_some(), "a" => V::None, "phase" => V::None, "mass" => mt.clone(),
                "verr" => V::None, "late" => 0.0, "ph_err" => V::None, "goaled" => false};
            if mt.is_none() {
                g.set(nm.clone(), e);
                continue;
            }
            let fg = if form { self._form_goal(w, &nm, &V::None).at(0) } else { V::None };
            if fg.is_some() {
                let en = self._form_need(w, &nm, &V::B(true));
                let (err, ph) = (en.at(0), en.at(1));
                e.upd(&[("a", fg.at(0)), ("verr", V::F(np::normn(&rb_arr(&err)))), ("ph_err", ph), ("goaled", V::B(true))]);
            } else if ros {
                e.set("a", ROSETTE_A);
                if nm.str_eq("B") || nm.str_eq("C") {
                    e.set("phase", ROSETTE_ANG * (if nm.str_eq("B") { 1.0 } else { 2.0 }));
                }
            } else if ovt && lanes.has(nm.clone()) {
                e.set("a", lanes.gk(nm.clone()));
                e.set("late", late);
            } else {
                let a = if ids.contains(&nm) { self.target_a(w, &nm) } else { w.gk("home").g(nm.clone()) };
                e.set("a", a);
            }
            if star.truthy() && nm.str_eq("C") && ids.contains(&nm) {
                let ph = star.get_or("phase", "brake");
                let verr = if ph.str_eq("plunge") { 0.0 } else {
                    let sn = self._star_need(w, &V::B(true)).at(0);
                    np::normn(&rb_arr(&sn))
                };
                e.set("verr", verr);
            }
            if nm == fd.g("imp") || (tm.g("mode").str_eq("demolish") && tm.g("target") == nm) {
                e.set("keep", false); // sacrificed on purpose
            }
            g.set(nm.clone(), e);
        }
        dict! {"slots" => g, "ring" => tup![0.6, 1.2], "mode" => mode}
    }

    /// `def slot_err(S, w, nm, e):`  (reference line 202)
    /// The slot's orbit gap in SPEED units (farm Score) -- orbit error vs its target a (or the mode's verr), + its
    /// phase error and overtake lateness converted at TOL_ORB per tolerance.
    pub fn ringbrain_slot_err(&mut self, S: &V, w: &V, nm: &V, e: &V) -> V {
        let p = self._pp(w, nm);
        let verr = e.g("verr");
        let o = if verr.is_some() { verr.f() } else {
            let xv = self._xv(&p);
            let m = V::F(p.pt().m);
            self.orbit_err(w, &xv.at(0), &xv.at(1), &m, &e.gk("a")).f()
        };
        let ph = e.g("ph_err");
        let ph = if ph.is_some() { ph.f().abs() } else { self.ringbrain__phase_err(S, w, nm, &e.gk("phase")).f().abs() };
        V::F(o + RB_TOL_ORB * (ph / RB_TOL_PHASE + e.get_or("late", 0.0).f()))
    }

    fn rb_elements(&mut self, w: &V, nm: &V) -> (V, V3, f64, f64, f64) {
        let st = self.part(w, 0).pt();
        let p = self._pp(w, nm);
        let pp = p.pt();
        let r = np::sub3(pp.xyz(), st.xyz());
        let u = np::sub3(pp.vxyz(), st.vxyz());
        let mu = st.m + pp.m;
        let rn = np::pymax(np::norm3(r), 1e-9);
        let inv_a = 2.0 / rn - np::dot3(u, u) / mu;
        let h = self._cross(&V::from(r), &V::from(u)).v3();
        let hn = np::pymax(np::norm3(h), 1e-12);
        let cu = self._cross(&V::from(u), &V::from(h)).v3();
        let ev = np::sub3(np::div3(cu, mu), np::div3(r, rn));
        let inc = np::pymax(-1.0, np::pymin(1.0, h[2] / hn)).acos();
        (p, r, inv_a, np::norm3(ev), inc)
    }

    /// `def _elements(S, w, nm):`  (reference line 212)
    pub fn ringbrain__elements(&mut self, S: &V, w: &V, nm: &V) -> V {
        let (p, r, inv_a, e, inc) = self.rb_elements(w, nm);
        tup![p, V::from(r), inv_a, e, inc]
    }

    /// `def _phase_err(S, w, nm, ph):`  (reference line 226)
    pub fn ringbrain__phase_err(&mut self, S: &V, w: &V, nm: &V, ph: &V) -> V {
        let ids = w.gk("ids");
        if ph.is_none() || !ids.contains_str("A") || !ids.contains(nm) {
            return V::F(0.0);
        }
        let st = self.part(w, 0).xyz();
        let ra = np::sub3(self._pp(w, &V::s("A")).xyz(), st);
        let rn = np::sub3(self._pp(w, nm).xyz(), st);
        let a = rn[1].atan2(rn[0]) - (ra[1].atan2(ra[0]) + ph.f());
        self.ringbrain__wrap(&V::F(a))
    }

    /// `def gap(S, w, g):`  (reference line 234)
    /// -> (weighted gap, parts) in tolerances, each capped at GAP_CAP. 0 = the goal sheet is met.
    pub fn ringbrain_gap(&mut self, S: &V, w: &V, g: &V) -> V {
        let mut orb: Vec<f64> = Vec::new();
        let mut mass: Vec<f64> = Vec::new();
        let ids = w.gk("ids");
        for (nm, e) in g.gk("slots").items() {
            if !e.gk("keep").truthy() { continue; }
            if !ids.contains(&nm) {
                mass.push(RB_GAP_CAP);
                continue;
            }
            let p = self._pp(w, &nm);
            orb.push(np::pymin(self.ringbrain_slot_err(S, w, &nm, &e).f() / RB_TOL_ORB, RB_GAP_CAP));
            mass.push(np::pymin((p.pt().m / e.gk("mass").f() - 1.0).abs() / RB_TOL_MASS, RB_GAP_CAP));
        }
        let rf = w.get_or("ring_frac", 1.0).f();
        let ring = g.gk("ring");
        let (lo, hi) = (ring.at(0).f(), ring.at(1).f());
        let ringg = np::pymin((np::pymax(0.0, lo - rf) + np::pymax(0.0, rf - hi)) / RB_TOL_RING, RB_GAP_CAP);
        let po = if orb.is_empty() { 0.0 } else { np::np_mean(&orb) };
        let pm = if mass.is_empty() { 0.0 } else { np::np_mean(&mass) };
        tup![RB_W_ORB * po + RB_W_MASS * pm + RB_W_RING * ringg, dict! {"orb" => po, "mass" => pm, "ring" => ringg}]
    }

    /// `def observe(S, w, g):`  (reference line 255)
    pub fn ringbrain_observe(&mut self, S: &V, w: &V, g: &V) -> V {
        let simt = self.sim_t(w);
        let tm = w.gk("team");
        let ids = w.gk("ids");
        let mut o = vec![0.0f64; OBS_N];
        let mut mask = vec![false; N_DISC];
        mask[0] = true;
        mask[1] = true;
        let slots = g.gk("slots");
        for (k, nm) in self.ringbrain_slot_names(S).iter_vec().iter().enumerate() {
            let e = slots.gk(nm.clone());
            let b = k * SLOT_F;
            if !ids.contains(nm) || e.gk("mass").is_none() {
                o[b + 1] = if e.gk("keep").truthy() { 1.0 } else { 0.0 };
                continue;
            }
            let (p, r, inv_a, ecc, inc) = self.rb_elements(w, nm);
            let a = if inv_a > 1e-9 { 1.0 / inv_a } else { 1e3 };
            o[b] = 1.0;
            o[b + 1] = if e.gk("keep").truthy() { 1.0 } else { 0.0 };
            o[b + 2] = np::pymin(np::pymax(p.pt().m / e.gk("mass").f() - 1.0, -1.0), 3.0);
            o[b + 3] = (self.ringbrain_slot_err(S, w, nm, &e).f() / D_SHAPE).ln_1p();
            o[b + 4] = (self.size_err(w, nm).f() / SIZE_TOL).ln_1p();
            o[b + 5] = np::pymin(np::pymax(a / e.gk("a").f() - 1.0, -1.0), 2.0);
            o[b + 6] = np::pymin(ecc, 2.0);
            o[b + 7] = np::pymin(inc / 0.3, 4.0);
            o[b + 8] = np::pymin(np::pymax(self.peri(w, nm).f() - DANGER_Q, -1.0), 2.0);
            let ph_e = e.g("ph_err");
            let ph = if ph_e.is_some() { ph_e.f() } else { self.ringbrain__phase_err(S, w, nm, &e.gk("phase")).f() };
            o[b + 9] = ph / PI;
            o[b + 10] = if e.gk("phase").is_some() || ph_e.is_some() { 1.0 } else { 0.0 };
            let tgt = tm.g("target");
            o[b + 11] = if tgt == *nm { 1.0 } else { 0.0 };
            o[b + 12] = if tgt == *nm && tm.g("mode").str_eq("trim") { 1.0 } else { 0.0 };
            o[b + 13] = np::pymin(w.gk("heat").get_or(nm.clone(), 0.0).f(), 3.0);
            if e.gk("keep").truthy() && g.get_or("mode", MODE_NORMAL).str_eq(MODE_NORMAL) {
                mask[2 + k] = true;
                mask[2 + N_SLOT + k] = true;
            } else if e.g("goaled").truthy() {
                mask[2 + k] = true;
            }
        }
        let b = N_SLOT * SLOT_F;
        o[b] = 1.0;
        o[b + 1] = w.get_or("ring_frac", 1.0).f();
        let mode = w.get_or("mode", MODE_NORMAL);
        if rb_in(&mode, RB_MODES) {
            let mi = RB_MODES.iter().position(|m| mode.str_eq(m)).unwrap();
            o[if mi < 6 { b + 2 + mi } else { b + 19 + mi - 6 }] = 1.0;
        }
        let fd = rb_or_dict(w.g("feed"));
        o[b + 8] = if fd.truthy() { 1.0 } else { 0.0 };
        o[b + 9] = if fd.g("phase").str_eq("flip") { 1.0 } else { 0.0 };
        o[b + 10] = if tm.get_or("reload", 0.0).f() <= simt { 1.0 } else { 0.0 };
        o[b + 11] = if w.g("herd").truthy() { 1.0 } else { 0.0 };
        o[b + 12] = SHIPS.iter().filter(|sn| ids.contains_str(sn)).count() as f64 / SHIPS.len() as f64;
        let st = self.part(w, 0).pt();
        o[b + 13] = np::pymin((st.x.powf(2.0) + st.y.powf(2.0) + st.z.powf(2.0)).sqrt() / 0.4, 4.0);
        o[b + 14] = np::pymin(np::pymax(w.get_or("feed_cool", -1e9).f() - simt, 0.0) / FEED_COOL, 2.0);
        o[b + 15] = if simt >= w.get_or("demo_ok_t", DEMO_COOL).f() { 1.0 } else { 0.0 };
        let ov = w.g("overtake");
        o[b + 16] = if mode.str_eq(MODE_SLING) && ov.truthy() {
            np::pymin(np::pymax(0.0, simt - ov.gk("t_pass").f()) / RB_OVT_LATE, 3.0)
        } else { 0.0 };
        let sp = rb_or_dict(w.g("star")).g("phase");
        o[b + 17] = if rb_in(&mode, STAR_KINDS) && rb_in(&sp, RB_STAR_PHASES) {
            (RB_STAR_PHASES.iter().position(|x| sp.str_eq(x)).unwrap() + 1) as f64 / RB_STAR_PHASES.len() as f64
        } else { 0.0 };
        o[b + 18] = np::pymin(w.get_or("ring_stir", 0.0).f() / 0.2, 3.0);
        if !mode.str_eq(MODE_NORMAL) && !rb_in(&mode, FORM_MODES) {
            mask[1] = false; // outside normal mode the job choice does nothing: RULES only
        }
        let m = Arr { dtype: "?", shape: vec![N_DISC], data: mask.iter().map(|x| *x as u8 as f64).collect() };
        tup![V::arr1(o), V::arr(m)]
    }

    fn rb_load(&mut self, path: &str) -> Result<V, String> {
        let z = crate::npz::Npz::open(path).map_err(|e| rb_oserr(&e, path))?;
        let net = V::new_dict();
        for k in z.files.clone() {
            let a = z.get(&k).map_err(|e| e.to_string())?;
            let data = a.to_f64().map_err(|e| e.to_string())?;
            net.set(k.as_str(), V::arr(Arr { dtype: rb_dtype(&a.descr), shape: a.shape.clone(), data }));
        }
        let w1 = net.g("W1");
        if w1.is_none() {
            return Err(format!("'W1 is not a file in the archive'"));
        }
        let n0 = w1.arr_ref().shape[0];
        if n0 != OBS_N {
            return Err(format!("policy has {n0} inputs, this sim observes {OBS_N}"));
        }
        Ok(net)
    }

    /// `def load(path):`  (reference line 316)
    pub fn ringbrain_load(&mut self, path: &V) -> V {
        match self.rb_load(path.as_str()) {
            Ok(n) => n,
            Err(e) => panic!("{e}"),
        }
    }

    /// `def forward(net, obs):`  (reference line 324)
    pub fn ringbrain_forward(&mut self, net: &V, obs: &V) -> V {
        let lin = |x: &[f64], wn: &str, bn: &str| -> Vec<f64> {
            let W = net.gk(wn);
            let Wr = W.arr_ref();
            let k = Wr.shape[1];
            let b = net.gk(bn).fvec();
            np::vec_mat(x, &Wr.data, k).iter().zip(b.iter()).map(|(a, c)| a + c).collect()
        };
        let o = obs.fvec();
        let mu = net.gk("obs_mu").fvec();
        let sd = net.gk("obs_sd").fvec();
        let x: Vec<f64> = (0..o.len()).map(|i| (o[i] - mu[i]) / sd[i]).collect();
        let h: Vec<f64> = lin(&x, "W1", "b1").iter().map(|v| crate::nptanh::tanh(*v)).collect();
        let h: Vec<f64> = lin(&h, "W2", "b2").iter().map(|v| crate::nptanh::tanh(*v)).collect();
        tup![V::arr1(lin(&h, "Wd", "bd")), V::arr1(lin(&h, "Wc", "bc"))]
    }

    /// `def act(net, obs, mask, greedy, rng):`  (reference line 331)
    pub fn ringbrain_act(&mut self, net: &V, obs: &V, mask: &V, greedy: &V, rng: &V) -> V {
        let f = self.ringbrain_forward(net, obs);
        let logits = f.at(0).fvec();
        let mu = f.at(1).fvec();
        let mk = mask.fvec();
        let logits: Vec<f64> = logits.iter().zip(mk.iter()).map(|(l, m)| if *m != 0.0 { *l } else { -1e9 }).collect();
        let mut mx = logits[0];
        for x in &logits[1..] { if *x > mx || x.is_nan() { mx = *x; } }
        let lp: Vec<f64> = logits.iter().map(|x| x - mx).collect();
        let ex: Vec<f64> = lp.iter().map(|x| x.exp()).collect();
        let ls = np::np_sum(&ex).ln();
        let lp: Vec<f64> = lp.iter().map(|x| x - ls).collect();
        let lsv = net.gk("log_std");
        let f32_std = lsv.arr_ref().dtype == "f4";
        let log_std = lsv.fvec();
        let std: Vec<f64> = log_std.iter().map(|x| if f32_std { (*x as f32).exp() as f64 } else { x.exp() }).collect();
        let (d, c): (usize, Vec<f64>) = if greedy.truthy() {
            let mut d = 0;
            for i in 1..lp.len() { if lp[i] > lp[d] { d = i; } }
            (d, mu.clone())
        } else {
            let p: Vec<f64> = lp.iter().map(|x| x.exp()).collect();
            let u = self.rb_next(rng);
            let mut acc = 0.0;
            let mut d = N_DISC - 1;
            for (i, pi) in p.iter().enumerate() {
                acc += pi;
                if u < acc { d = i; break; }
            }
            let c: Vec<f64> = (0..N_CONT).map(|i| { let z = self.rb_normal(rng); mu[i] + std[i] * z }).collect();
            (d, c)
        };
        let k = 0.5 * (2.0 * PI).ln();
        let terms: Vec<f64> = (0..c.len()).map(|i| {
            let q = (c[i] - mu[i]) / std[i];
            -0.5 * (q * q) - log_std[i] - k
        }).collect();
        let logp = lp[d] + np::np_sum(&terms);
        tup![V::I(d as i64), V::arr1(c), logp]
    }

    /// `def job_of(S, d):`  (reference line 346)
    pub fn ringbrain_job_of(&mut self, S: &V, d: &V) -> V {
        let names = self.ringbrain_slot_names(S);
        let d = d.i();
        if d == 0 { return V::None; }
        if d == 1 { return tup!["hold", V::None]; }
        let k = d - 2;
        if k < N_SLOT as i64 { tup!["fix", names.at(k)] } else { tup!["trim", names.at(k - N_SLOT as i64)] }
    }

    fn rb_poll_inner(&mut self) -> Result<(), String> {
        let B = self.rb_B.clone();
        let policy = std::env::var("RINGBOX_BRAIN_POLICY").ok().filter(|s| !s.is_empty());
        if let Some(pol) = policy {
            if B.gk("net").is_none() {
                let greedy_env = std::env::var("RINGBOX_BRAIN_GREEDY").ok().filter(|s| !s.is_empty()).is_some();
                let net = self.rb_load(&pol)?;
                B.set("net", net);
                B.set("greedy", greedy_env);
                B.set("rec", if greedy_env { V::None } else {
                    dict! {"obs" => list![], "mask" => list![], "d" => list![], "c" => list![], "logp" => list![],
                        "r" => list![], "t" => list![]}
                });
            }
            return Ok(());
        }
        if !std::path::Path::new(&RB_BRAIN_ON()).exists() {
            B.set("net", V::None);
            return Ok(());
        }
        let bf = RB_BRAIN_FILE();
        let mt = rb_mtime(&bf)?;
        if V::F(mt) != B.gk("mtime") {
            let net = self.rb_load(&bf)?;
            B.set("net", net.clone());
            B.set("mtime", mt);
            B.set("greedy", true);
            let ver = net.get_or("version", -1i64).f() as i64;
            self.eprint(format!("ringbox: BRAIN v{ver} live (greedy)"));
        }
        Ok(())
    }

    /// `def _poll(now):`  (reference line 357)
    pub fn ringbrain__poll(&mut self, now: &V) -> V {
        let B = self.rb_B.clone();
        let now = now.f();
        if now - B.gk("poll").f() < 2.0 {
            return V::None;
        }
        B.set("poll", now);
        if let Err(e) = self.rb_poll_inner() {
            B.set("net", V::None);
            match rb_mtime(&RB_BRAIN_FILE()) {
                Ok(m) => B.set("mtime", m),
                Err(_) => B.set("mtime", V::None),
            }
            self.eprint(format!("ringbox: BRAIN load failed: {e}"));
        }
        V::None
    }

    /// `def active():`  (reference line 383)
    pub fn ringbrain_active(&mut self) -> V {
        V::B(self.rb_B.gk("net").is_some())
    }

    /// `def tick(S, w, now):`  (reference line 387)
    pub fn ringbrain_tick(&mut self, S: &V, w: &V, now: &V) -> V {
        self.tr("ringbrain_tick", w);
        self.ringbrain__poll(now);
        let B = self.rb_B.clone();
        if B.gk("net").is_none() {
            if w.g("brain_job").is_some() {
                w.set("brain_job", V::None);
            }
            return V::None;
        }
        if w.gk("sim").is_none() || self.sim_t(w) - B.gk("t").f() < RB_EVERY {
            return V::None;
        }
        let simt = self.sim_t(w);
        B.set("t", simt);
        let g = self.ringbrain_goal_sheet(S, w);
        let rec = B.gk("rec");
        if B.gk("ledger").is_none() {
            let l = self.rb_ledger_new();
            B.set("ledger", l);
        }
        let ledger = B.gk("ledger");
        let (r, parts) = self.rb_ledger_step(S, &ledger, w, simt);
        if B.gk("prev").is_some() && rec.is_some() {
            rec.gk("r").push(r);
        }
        B.set("prev", true);
        let om = self.ringbrain_observe(S, w, &g);
        let (obs, mask) = (om.at(0), om.at(1));
        let net = B.gk("net");
        let greedy = B.gk("greedy");
        let rng = B.gk("rng");
        let a = self.ringbrain_act(&net, &obs, &mask, &greedy, &rng);
        let (d, c, logp) = (a.at(0), a.at(1), a.at(2));
        if rec.is_some() {
            for (k, v) in [("obs", obs.clone()), ("mask", mask.clone()), ("d", d.clone()), ("c", c.clone()),
                           ("logp", logp.clone()), ("t", V::F(simt))] {
                rec.gk(k).push(v);
            }
        }
        let th = V::arr1(c.fvec().iter().map(|x| crate::nptanh::tanh(*x)).collect());
        let vals = self.knob_values(&th);
        self.knob_globals(&vals);
        let job = self.ringbrain_job_of(S, &d);
        if job != w.g("brain_job") {
            let txt = if job.is_none() { "rules pick".to_string() } else {
                let j1 = job.at(1);
                format!("{}{}", job.at(0).pystr(), if j1.truthy() { format!(" {}", j1.pystr()) } else { String::new() })
            };
            w.gk("log").push(format!("BRAIN: {txt}"));
        }
        w.set("brain_job", job);
        w.set("brain_gap", parts);
        V::None
    }

    /// `def finish(S, w, cap, broken, path):`  (reference line 426)
    /// Farm: close the record (the reward after the last action; no terminal penalty, 2026-10-25) and save it.
    pub fn ringbrain_finish(&mut self, S: &V, w: &V, cap: &V, broken: &V, path: &V) -> V {
        let B = self.rb_B.clone();
        let rec = B.gk("rec");
        if rec.is_none() || !rec.gk("d").truthy() {
            return V::None;
        }
        let ledger = B.gk("ledger");
        let last = if ledger.is_some() { let t = self.sim_t(w); self.rb_ledger_step(S, &ledger, w, t).0 } else { 0.0 };
        rec.gk("r").push(last);
        let n = rec.gk("d").len();
        let rows = |k: &str| -> (Vec<f64>, usize) {
            let l = rec.gk(k).iter_vec();
            let w = if l.is_empty() { 0 } else { l[0].len() };
            (l.iter().flat_map(|x| x.fvec()).collect(), w)
        };
        let (obs, ow) = rows("obs");
        let (mask, mw) = rows("mask");
        let (c, cw) = rows("c");
        let scal = |k: &str| -> Vec<f64> { rec.gk(k).iter_vec().iter().map(|x| x.f()).collect() };
        let mut r = scal("r");
        r.truncate(n);
        let net = B.gk("net");
        let version = net.get_or("version", 0i64).f() as i64;
        let arrs = vec![
            LlNpy::f32("obs", &[n, ow], &obs),
            LlNpy::bool("mask", &[n, mw], &mask.iter().map(|x| *x != 0.0).collect::<Vec<_>>()),
            LlNpy::i64("d", &[n], &rec.gk("d").iter_vec().iter().map(|x| x.i()).collect::<Vec<_>>()),
            LlNpy::f32("c", &[n, cw], &c),
            LlNpy::f32("logp", &[n], &scal("logp")),
            LlNpy::f32("r", &[r.len()], &r),
            LlNpy::f32("t", &[n], &scal("t")),
            LlNpy::bool("terminal", &[], &[broken.truthy()]),
            LlNpy::i64("version", &[], &[version]),
        ];
        let mut p = path.pystr();
        if !p.ends_with(".npz") { p.push_str(".npz"); }
        if let Err(e) = ll_write_npz(&p, &arrs, false) {
            panic!("{}", super::losslog::ll_err_repr(&e));
        }
        V::I(n as i64)
    }
}
