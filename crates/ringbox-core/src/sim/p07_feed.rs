#![allow(unused_imports, unused_variables, unused_mut, unreachable_code)]
use crate::rb::{Api, Rb};
use crate::value::{py_cmp, V, V3};
use crate::consts::*;
use crate::np;
use crate::np::{add3, cross3, div3, dot3, neg3, norm3, pymax, pymin, scale3, sub3};
use crate::pyfmt;
use crate::pyfmt::fmt;
use crate::{dict, list, tup};
use std::f64::consts::PI;

/// w["log"].append(text)
fn p07_log(w: &V, s: String) { w.gk("log").push(V::from(s)); }
/// 2026-11-21 POLAR SENSE: w.get("polar_sense") == -1
fn p01_sense_neg_f(w: &V) -> bool { let s = w.g("polar_sense"); s.is_some() && s.f() == -1.0 }
/// nm in w["ids"]
fn p07_in_ids(w: &V, nm: &V) -> bool { w.gk("ids").contains(nm) }
/// mode in DUAL_KINDS
fn p07_dual(mode: &V) -> bool { DUAL_KINDS.iter().any(|k| mode.str_eq(k)) }
/// min(d, key=d.get) (first minimum, like Python)
fn p07_min_key(d: &V) -> V {
    let mut best: Option<(V, f64)> = None;
    for (k, v) in d.items() {
        let x = v.f();
        match &best {
            None => best = Some((k, x)),
            Some((_, b)) => if x < *b { best = Some((k, x)) },
        }
    }
    best.expect("min() arg is an empty sequence").0
}
/// numpy's arange (start, start + step, then start + i * delta with delta = buffer[1] - buffer[0])
fn p07_arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let len = ((stop - start) / step).ceil();
    if !(len > 0.0) { return Vec::new(); }
    let n = len as usize;
    let mut out = Vec::with_capacity(n);
    out.push(start);
    if n > 1 { out.push(start + step); }
    let delta = if n > 1 { out[1] - out[0] } else { 0.0 };
    for i in 2..n { out.push(start + (i as f64) * delta); }
    out
}
/// np.round(x, 2): rint(x * 100) / 100
fn p07_npround2(x: f64) -> f64 { (x * 100.0).round_ties_even() / 100.0 }
/// sorted(set of names)
fn p07_sorted(s: &V) -> V {
    let mut k = s.keys();
    k.sort_by(py_cmp);
    V::list(k)
}

impl Rb {
    fn p07_rel(&mut self, w: &V, nm: &V) -> (V3, V3) {
        let t = self._rel(w, nm);
        (t.at(0).v3(), t.at(1).v3())
    }
    /// float(w["sim"].particles[0].m)
    fn p07_mu(&self, w: &V) -> f64 { self.part(w, 0).pt().m }
    /// _pp(w, nm).m
    fn p07_m(&mut self, w: &V, nm: &V) -> f64 { self._pp(w, nm).pt().m }
    fn p07_prop(&mut self, r: &V, v: &V, dt: f64, mu: f64) -> (V3, V3) {
        let t = self.kepler_propagate(r, v, &V::F(dt), &V::F(mu));
        (t.at(0).v3(), t.at(1).v3())
    }
    /// [_orbit_a(w, nm)[0] for nm in w["ids"] if kind(nm) == "moon" and nm != skip]
    fn p07_moon_a(&mut self, w: &V, skip: &V) -> Vec<f64> {
        let mut out = Vec::new();
        for nm in w.gk("ids").iter_vec() {
            if self.kind(&nm).str_eq("moon") && nm != *skip {
                out.push(self._orbit_a(w, &nm).at(0).f());
            }
        }
        out
    }

    /// `def _feed_sense_edge(w, sense):`  (reference line 5142)
    pub fn _feed_sense_edge(&mut self, w: &V, sense: &V) -> V {
        let prof = w.g("rad_prof");
        if prof.is_none() {
            return V::None;
        }
        let rc = prof.at(0).fvec();
        let dd = prof.at(1).fvec();
        let ff = prof.at(2).fvec();
        let sn = sense.f();
        let mut hit: Vec<f64> = Vec::new();
        for k in 0..rc.len() {
            let den = if sn < 0.0 { dd[k] * ff[k] } else { dd[k] * (1.0 - ff[k]) };
            if den >= FEED_EDGE_D {
                hit.push(rc[k]);
            }
        }
        if hit.is_empty() {
            return V::None;
        }
        // numpy max / min (NaN propagates)
        let mut m = hit[0];
        for &x in &hit[1..] {
            if x.is_nan() || m.is_nan() { m = f64::NAN; continue; }
            if sn > 0.0 { if x > m { m = x } } else if x < m { m = x }
        }
        V::F(m)
    }

    /// `def _feed_blast_dir(w, fd, T):`  (reference line 5157)
    pub fn _feed_blast_dir(&mut self, w: &V, fd: &V, T: &V) -> V {
        let r = self.p07_rel(w, T).0;
        let mut rh = [r[0], r[1], 0.0];
        let rn = pymax(norm3(rh), 1e-9);
        rh = div3(rh, rn);
        if fd.g("blast_s").is_none() {
            let moon_a = self.p07_moon_a(w, T);
            let room = |sg: f64| -> f64 {
                let rs = rn - sg * D_STAND;
                let mut vals: Vec<f64> = moon_a.iter().map(|a| (rs - a).abs()).collect();
                vals.push(rs - DANGER_Q);
                let mut m = vals[0];
                for &x in &vals[1..] { m = pymin(m, x); }
                m
            };
            fd.set("blast_s", if room(1.0) >= room(-1.0) { 1.0 } else { -1.0 });
            let tag = if fd.g("retro").truthy() { self._feed_tag(w) } else { "RING FEED".to_string() };
            let side = if fd.gk("blast_s").f() > 0.0 { "inside" } else { "outside" };
            p07_log(w, format!("{tag}: the ships blast the feed moon from {side} (a radial shove keeps the debris on its lane)"));
        }
        let vh0 = self.p07_rel(w, T).1;
        let vh = div3(vh0, pymax(norm3(vh0), 1e-9));
        let bs = fd.gk("blast_s").f();
        let d = sub3(scale3(rh, bs), scale3(vh, FEED_BLAST_BACK));
        V::from(div3(d, pymax(norm3(d), 1e-9)))
    }

    /// `def _lane_near_moon(w, L, clear=None):`  (reference line 5179)
    pub fn _lane_near_moon(&mut self, w: &V, L: &V, clear: &V) -> V {
        let clear = if clear.is_none() { FEED_LANE_CLEAR } else { clear.f() };
        let L = L.f();
        for nm in w.gk("ids").iter_vec() {
            if !self.kind(&nm).str_eq("moon") || nm.str_eq(FEED_SLOT) {
                continue;
            }
            let g = self._osc_goal(w, &nm);
            let a = g.at(0).f();
            let e = g.at(1).f();
            let i = g.at(2).f();
            let wp = g.at(4).f();
            let e = pymin(pymax(e, 0.0), 0.95);
            if i < LANE_FLAT_I || i > 180.0 - LANE_FLAT_I {
                if a * (1.0 - e) - clear < L && L < a * (1.0 + e) + clear {
                    return nm;
                }
            } else {
                let pl = a * (1.0 - e * e);
                let cw = np::radians(wp).cos();
                for rn in [pl / pymax(1.0 + e * cw, 1e-6), pl / pymax(1.0 - e * cw, 1e-6)] {
                    if (L - rn).abs() < clear {
                        return nm;
                    }
                }
            }
        }
        V::None
    }

    /// `def _feed_lane(w):`  (reference line 5205)
    pub fn _feed_lane(&mut self, w: &V) -> V {
        let prof = { let p = w.g("rad_prof"); if p.truthy() { p } else { w.g("ring_prof_d") } };
        let rc = w.g("ring_cells");
        if prof.is_none() && rc.is_none() {
            return tup![FEED_LANE, "no density map yet"];
        }
        let mut r: Vec<f64> = Vec::new();
        let mut M: Vec<f64> = Vec::new();
        if rc.is_some() {
            let P = rc.at(0);
            M = rc.at(1).fvec();
            let xs = self.part(w, 0).xyz();
            let pa = P.arr_ref();
            let wd: usize = pa.shape[1..].iter().product();
            let k = pa.shape[0];
            r = (0..k).map(|j| (pa.data[j * wd] - xs[0]).hypot(pa.data[j * wd + 1] - xs[1])).collect();
        }
        let edge = self._feed_sense_edge(w, &V::F(-1.0));
        let mut best: Option<(f64, f64)> = None;
        for &L in FEED_LANES {
            if (L - PAIR_A).abs() < FEED_PAIR_CLEAR || self._lane_near_moon(w, &V::F(L), &V::None).truthy() {
                continue;
            }
            if edge.is_some() && L > edge.f() - FEED_SENSE_CLEAR {
                continue;
            }
            let mut dens: Option<f64> = None;
            if prof.is_some() {
                let prc = prof.at(0).fvec();
                let pdd = prof.at(1).fvec();
                let sel: Vec<f64> = prc.iter().zip(pdd.iter()).filter(|(c, _)| (*c - L).abs() < 0.1).map(|(_, d)| *d).collect();
                if !sel.is_empty() {
                    dens = Some(np::np_mean(&sel));
                }
            }
            let dens = match dens {
                Some(d) => d,
                None => {
                    if rc.is_none() {
                        continue;
                    }
                    let (lo, hi) = (L - 0.1, L + 0.1);
                    let sel: Vec<f64> = r.iter().zip(M.iter()).filter(|(x, _)| **x >= lo && **x < hi).map(|(_, m)| *m).collect();
                    np::np_sum(&sel) / (PI * (hi * hi - lo * lo))
                }
            };
            if best.is_none() || dens < best.unwrap().1 {
                best = Some((L, dens));
            }
        }
        let Some(best) = best else {
            return tup![FEED_LANE, "every lane is next to a moon"];
        };
        let why = if prof.is_some() {
            format!("the emptiest lane, x{} of a fresh ring (radial profile)", fmt(best.1, ".2f"))
        } else {
            format!("the emptiest lane, {} per unit area", fmt(best.1, ".1e"))
        };
        tup![best.0, why]
    }

    /// `def _feed_lane_retro(w):`  (reference line 5247)
    pub fn _feed_lane_retro(&mut self, w: &V) -> V {
        let polar = w.g("mode").str_eq(MODE_POLAR);
        let prof = if polar {                                // 2026-11-21 POLAR SENSE: the polar density in the mode's sense
            let pp = w.g("polar_prof");
            if pp.is_none() { V::None } else {
                let rcp = pp.at(0).fvec();
                let ff = if p01_sense_neg_f(w) { pp.at(2) } else { pp.at(1) };
                tup![V::arr1(rcp.clone()), V::arr1(vec![1.0; rcp.len()]), V::None, V::arr1(ff.fvec())]
            }
        } else { w.g("rad_prof") };
        let mut moon_a = self.p07_moon_a(w, &V::s(FEED_SLOT));
        moon_a.push(DUAL_KEEP_A);
        let mut c_a = vec![DUAL_KEEP_A];
        if p07_in_ids(w, &V::s("C")) {
            c_a.push(self._orbit_a(w, &V::s("C")).at(0).f());
        }
        let lanes: Vec<f64> = p07_arange(RING_BAND[0] + 0.1, RING_BAND[1] - 0.1 + 1e-9, 0.05)
            .into_iter()
            .map(p07_npround2)
            .filter(|&L| {
                !((L - PAIR_A).abs() < FEED_PAIR_CLEAR
                    || moon_a.iter().any(|a| (L - a).abs() < FEED_LANE_CLEAR)
                    || c_a.iter().any(|a| (L - a).abs() < DUAL_FEED_C_CLEAR)
                    || L > DUAL_KEEP_A - DUAL_FEED_C_CLEAR
                    || L < PAIR_A + FEED_PAIR_CLEAR
                    || L < PAIR_A + DUAL_RETRO_PAIR_CLEAR)
            })
            .collect();
        if lanes.is_empty() {
            return tup![V::None, "no outer lane clear of C / the moons"];
        }
        let mut best: Option<(f64, f64)> = None;
        if prof.is_some() {
            let rc = prof.at(0).fvec();
            let dd = prof.at(1).fvec();
            let ff = if polar && prof.len() > 3 { prof.at(3).fvec() } else { prof.at(2).fvec() };
            let rd: Vec<f64> = dd.iter().zip(ff.iter()).map(|(a, b)| a * b).collect();
            for &L in &lanes {
                let sel: Vec<f64> = rc.iter().zip(rd.iter()).filter(|(c, _)| (*c - L).abs() < 0.1).map(|(_, d)| *d).collect();
                let dens = if !sel.is_empty() { np::np_mean(&sel) } else { 0.0 };
                if best.is_none() || dens > best.unwrap().1 {
                    best = Some((L, dens));
                }
            }
        }
        let pname = if polar { self._polar_word(w) } else { "retrograde".to_string() };
        if best.is_none() || best.unwrap().1 < DUAL_FEED_MIN {
            let mut L = lanes[0];
            for &x in &lanes[1..] {
                if (x - DUAL_FEED_LANE).abs() < (L - DUAL_FEED_LANE).abs() { L = x; }
            }
            let head = if prof.is_none() {
                "no packing profile yet".to_string()
            } else {
                let b = best.unwrap();
                format!("no {pname} ring in the profile (best x{} at r {})", fmt(b.1, ".3f"), fmt(b.0, ".2f"))
            };
            return tup![L, format!("{head} -- the clear lane nearest {}", fmt(DUAL_FEED_LANE, ".2f"))];
        }
        let b = best.unwrap();
        tup![b.0, format!("the densest {pname} lane, x{} of a fresh ring's density", fmt(b.1, ".2f"))]
    }

    /// `def _scoop_out(w):`  (reference line 5284)
    pub fn _scoop_out(&mut self, w: &V) -> V {
        let ro = w.g("ring_retro_out");
        let v = if ro.truthy() { ro.fvec() } else { vec![0.0] };
        V::F(np::py_sum(&v))
    }

    /// `def _scoop_lane(w):`  (reference line 5289)
    pub fn _scoop_lane(&mut self, w: &V) -> V {
        let ro = w.g("ring_retro_out");
        let sh: Vec<f64> = if ro.truthy() { ro.fvec() } else { Vec::new() };
        let tot = np::py_sum(&sh);
        if sh.len() != 4 || tot < DUAL_SCOOP_MIN {
            return tup![V::None, format!("no stray retrograde material outside the ring ({} % < {} %)",
                                         fmt(100.0 * tot, ".1f"), fmt(100.0 * DUAL_SCOOP_MIN, ".0f"))];
        }
        let mut edges = vec![RING_BAND[1]];
        edges.extend_from_slice(DUAL_SCOOP_EDGES);
        edges.push(R_EXIT);
        let (want, mut acc, mut edge) = (DUAL_SCOOP_Q * tot, 0.0, edges[edges.len() - 1]);
        for k in 0..4 {
            if acc + sh[k] >= want && sh[k] > 0.0 {
                edge = edges[k] + (want - acc) / sh[k] * (edges[k + 1] - edges[k]);
                break;
            }
            acc += sh[k];
        }
        let lane = np::pyround_n(pymin(edge + DUAL_SCOOP_OUT, DUAL_SCOOP_AMAX), 2);
        let moon_a = self.p07_moon_a(w, &V::s(FEED_SLOT));
        if moon_a.iter().any(|a| (lane - a).abs() < FEED_LANE_CLEAR) {
            return tup![V::None, format!("the sweep lane {} is next to a moon", fmt(lane, ".2f"))];
        }
        tup![lane, format!("stray retro material {} % of a fresh ring, outer edge r {}", fmt(100.0 * tot, ".1f"), fmt(edge, ".2f"))]
    }

    /// `def _scoop_period(w, a):`  (reference line 5311)
    pub fn _scoop_period(&mut self, w: &V, a: &V) -> V {
        let m = self.p07_mu(w);
        V::F(2.0 * PI * (pymax(a.f(), 1e-6).powf(3.0) / pymax(m, 1e-12)).sqrt())
    }

    /// `def _scoop_busy(w):`  (reference line 5315)
    pub fn _scoop_busy(&mut self, w: &V) -> V {
        let fd = w.g("feed");
        let ph = fd.og("phase");
        V::B(fd.og("retro").truthy() && (ph.str_eq("sweep") || ph.str_eq("drop")))
    }

    /// `def _scoop_drop_need(w, fd):`  (reference line 5321)
    pub fn _scoop_drop_need(&mut self, w: &V, fd: &V) -> V {
        let fs = V::s(FEED_SLOT);
        let (r, v) = self.p07_rel(w, &fs);
        let rn = pymax(norm3(r), 1e-9);
        let mu = self.p07_mu(w);
        let n_pl = self._plane_n(w, &fs);
        let (rh, th);
        if n_pl.is_none() {
            rh = div3([r[0], r[1], 0.0], pymax(np::hypot2(r[0], r[1]), 1e-9));
            th = neg3([-rh[1], rh[0], 0.0]);
        } else {
            rh = div3(r, rn);
            th = self._plane_tangent(&n_pl, &V::from(r)).v3();
        }
        let vr = dot3(v, rh);
        if fd.g("phase").str_eq("sweep") {
            let vt = pymax(mu * (2.0 / rn - 1.0 / fd.gk("sweep").f()), 0.0).sqrt();
            let need = V::from(sub3(scale3(th, vt), v));
            return tup![need.clone(), need, "now"];
        }
        let lane = fd.gk("lane").f();
        if fd.g("xfer").truthy() && ((rn - lane).abs() < DUAL_LIFT_TOL || (vr > 0.0 && rn < lane + 3.0 * DUAL_LIFT_TOL)) {
            let t = self.sim_t(w);
            fd.set("xfer", false);
            fd.set("t_arr", t);
            let ft = self._feed_tag(w);
            p07_log(w, format!("{ft}: F arrived at r {} (lane {}) -- rounding its orbit there", fmt(rn, ".2f"), fmt(lane, ".2f")));
        }
        let want;
        if fd.g("xfer").truthy() {
            let Q = fd.gk("x_q").f();
            let hm = (2.0 * mu * lane * Q / pymax(lane + Q, 1e-9)).sqrt();
            want = add3(scale3(th, hm / rn), scale3(rh, vr));
        } else {
            want = scale3(th, (mu / rn).sqrt());
        }
        let need = V::from(sub3(want, v));
        tup![need.clone(), need, "now"]
    }

    /// `def _scoop_drop(w, fd, why):`  (reference line 5357)
    pub fn _scoop_drop(&mut self, w: &V, fd: &V, why: &V) -> V {
        let fs = V::s(FEED_SLOT);
        let rn = norm3(self.p07_rel(w, &fs).0);
        let mut why = why.pystr();
        if !fd.has("t_drop") {
            let lr = self._feed_lane_retro(w);
            let (lane, lwhy) = (lr.at(0), lr.at(1));
            if lane.is_some() {
                fd.set("lane", lane);
                why += &format!("; lane: {}", lwhy.pystr());
            }
        }
        let t = self.sim_t(w);
        fd.upd(&[("phase", V::s("drop")), ("xfer", V::B(true)), ("x_q", V::F(rn)), ("t_x", V::F(t))]);
        fd.setdefault("t_drop", self.sim_t(w));
        w.gk("home").set(FEED_SLOT, fd.gk("lane"));
        let ft = self._feed_tag(w);
        p07_log(w, format!("{ft}: {why} -- F drops from r {} to the retro ring lane {} (Hohmann half-ellipse)",
                           fmt(rn, ".2f"), fmt(fd.gk("lane").f(), ".2f")));
        V::None
    }

    /// `def _scoop_sweep(w, fd):`  (reference line 5372)
    pub fn _scoop_sweep(&mut self, w: &V, fd: &V) -> V {
        let t = self.sim_t(w);
        let P = self._scoop_period(w, &V::F(fd.gk("sweep").f())).f();
        if t - fd.gk("t_mark").f() < P {
            return V::None;
        }
        let out = self._scoop_out(w).f();
        let n_orb = fd.get_or("n_orb", 0i64).i() + 1;
        fd.set("n_orb", n_orb);
        let om = fd.gk("out_mark").f();
        let fell = (om - out) / pymax(om, 1e-9);
        let fs = V::s(FEED_SLOT);
        let m = self.p07_m(w, &fs);
        let ft = self._feed_tag(w);
        p07_log(w, format!("{ft}: sweep orbit {n_orb} -- stray retro {} % (fell {} %), F {} % mass",
                           fmt(100.0 * out, ".1f"), fmt(100.0 * fell, ".0f"),
                           fmt(m / fd.gk("m_sw0").f() * 100.0 - 100.0, "+.0f")));
        fd.set("t_mark", t);
        fd.set("out_mark", out);
        if n_orb >= DUAL_SCOOP_ORB_MAX || (n_orb >= DUAL_SCOOP_ORB_MIN && fell < DUAL_SCOOP_STALL) || out < DUAL_SCOOP_MIN {
            let m = self.p07_m(w, &fs);
            let why = format!("sweep done after {n_orb} orbits (scooped {}e-4)", fmt((m - fd.gk("m_sw0").f()) * 1e4, ".3f"));
            self._scoop_drop(w, fd, &V::from(why));
        }
        V::None
    }

    /// `def _feed_retro_on(w):`  (reference line 5391)
    pub fn _feed_retro_on(&mut self, w: &V) -> V {
        let star = w.g("star");
        if !w.g("feed").og("retro").truthy() {
            return V::B(false);
        }
        if !p07_dual(&w.g("mode")) {
            return V::B(false);
        }
        let dual = star.og("dual");
        if !dual.truthy() {
            return dual;
        }
        if !star.og("phase").str_eq("hold") {
            return V::B(false);
        }
        V::B(star.og("stage").str_eq("keep"))
    }

    /// `def _feed_retro_unset(w):`  (reference line 5398)
    pub fn _feed_retro_unset(&mut self, w: &V) -> V {
        let rs = self._retro_set(w).shallow_copy();
        rs.discard(&V::s(FEED_SLOT));
        let nv = if !rs.truthy() { V::None } else if rs.len() == 1 { rs.keys()[0].clone() } else { p07_sorted(&rs) };
        w.set("retro", nv);
        self._plane_set(w, &V::s(FEED_SLOT), &V::None);
        V::None
    }

    /// `def _feed_retro_end(w, why):`  (reference line 5405)
    pub fn _feed_retro_end(&mut self, w: &V, why: &V) -> V {
        let f = w.g("farm");
        let nm = f.og("nuke");
        if nm.is_some() && (p07_in_ids(w, &nm) || w.gk("nukes").has(nm.clone())) {
            w.gk("nukes").pop(nm.clone());
            if p07_in_ids(w, &nm) {
                let k = self.id_index(w, &nm);
                self.sim_remove(w, k);
                w.gk("ids").remove_item(&nm);
            }
            let ft = self._feed_tag(w);
            p07_log(w, format!("{ft}: charge {} scuttled with the abort", nm.pystr()));
        }
        w.set("farm", V::None);
        if w.g("refill_catch").str_eq(FEED_SLOT) {
            w.set("refill_catch", V::None);
        }
        self._feed_retro_unset(w);
        let tail = if p07_in_ids(w, &V::s(FEED_SLOT)) { " (the feed moon stays where it is, the normal rules have it)" } else { "" };
        let ft = self._feed_tag(w);
        p07_log(w, format!("{ft} gives up: {}{tail}", why.pystr()));
        w.set("feed", V::None);
        w.set("feed_cool", self.sim_t(w) + FEED_COOL);
        V::None
    }

    /// `def _feed_retro_check(w):`  (reference line 5426)
    pub fn _feed_retro_check(&mut self, w: &V) -> V {
        let fd = w.g("feed");
        if fd.truthy() && fd.g("retro").truthy() && !self._feed_retro_on(w).truthy() {
            self._feed_retro_end(w, &V::s("DUAL RING left mid-feed"));
        }
        V::None
    }

    /// `def _feed_retro_hold_c(w):`  (reference line 5434)
    pub fn _feed_retro_hold_c(&mut self, w: &V) -> V {
        let fd = { let f = w.g("feed"); if f.truthy() { f } else { V::new_dict() } };
        if !p07_in_ids(w, &V::s("C")) {
            return V::B(false);
        }
        let n = norm3(self._star_need(w, &V::B(false)).at(0).v3());
        if !fd.g("c_hold").truthy() && n > DUAL_FEED_C_HI {
            fd.set("c_hold", true);
            let ft = self._feed_tag(w);
            p07_log(w, format!("{ft}: C's hold is off by {} -- the team holds C first, the feed waits", fmt(n, ".3f")));
        } else if fd.g("c_hold").truthy() && n < DUAL_FEED_C_LO {
            fd.set("c_hold", false);
            let ft = self._feed_tag(w);
            p07_log(w, format!("{ft}: C back on its lane ({}) -- the team goes on with the feed", fmt(n, ".3f")));
        }
        V::B(fd.g("c_hold").truthy())
    }

    /// _feed_retro_update / _feed_free_update: F lifted -> the team catches it (farm off, refill_catch, team.update(...)).
    fn p07_team_catch(&mut self, w: &V, t: f64) {
        w.set("farm", V::None);
        w.set("refill_catch", FEED_SLOT);
        w.gk("team").upd(&[("target", V::s(FEED_SLOT)), ("mode", V::s("fix")), ("cls", V::s("shape")), ("dir", V::None),
                           ("t0", V::F(t)), ("J", V::F(0.0)), ("dm", V::F(0.0)), ("prevS", V::new_dict())]);
    }

    /// `def _feed_retro_update(w, start=True):`  (reference line 5449)
    pub fn _feed_retro_update(&mut self, w: &V, start: &V) -> V {
        let t = self.sim_t(w);
        let fs = V::s(FEED_SLOT);
        let fd = w.g("feed");
        if fd.is_none() {
            let rf = w.get_or("ring_frac", 1.0).f();
            if !start.truthy() || !w.get_or("farm_on", true).truthy() || w.g("herd").truthy()
                || w.get_or("feed_cool", -1e9).f() > t
                || rf >= self.RING_LOW || p07_in_ids(w, &fs) || w.g("refill_catch").truthy() || w.g("mode_trim").is_some()
                || w.g("sys_req").truthy() || !p07_in_ids(w, &V::s("C")) || self._pair_fat(w).truthy()
                || self._danger_moons(w).truthy()
                || norm3(self._star_need(w, &V::B(false)).at(0).v3()) > DUAL_FEED_C_HI
            {
                return V::None;
            }
            let lr = self._feed_lane_retro(w);
            let (lane, why) = (lr.at(0), lr.at(1));
            if lane.is_none() {
                w.set("feed_cool", t + DUAL_CHECK);
                return V::None;
            }
            let sl = self._scoop_lane(w);
            let (mut sw, mut swhy) = (sl.at(0), sl.at(1));
            let star_ = { let s = w.g("star"); if s.truthy() { s } else { V::new_dict() } };
            if sw.is_some() && star_.get_or("sweeps", 0i64).i() >= DUAL_SCOOP_MAX_SWEEPS {
                sw = V::None;
                swhy = V::from(format!("{DUAL_SCOOP_MAX_SWEEPS} sweeps done this DUAL RING -- C shepherds the rest"));
            } else if sw.is_some() {
                star_.set("sweeps", star_.get_or("sweeps", 0i64).i() + 1);
            }
            let polar = star_.g("polar").truthy();
            w.set("feed", dict! {"phase" => "lift", "style" => "demolish", "retro" => true, "t0" => t, "rf0" => rf,
                                 "lane" => lane.clone(), "c_hold" => false, "sweep" => sw.clone(), "polar" => polar});
            let pn = if star_.g("polar").truthy() { self._polar_n(w) } else { V::None };   // (11-21 POLAR SENSE)
            self._plane_set(w, &fs, &pn);
            w.gk("home").set(FEED_SLOT, if sw.is_none() { lane.clone() } else { sw.clone() });
            let msg = if sw.is_some() {
                format!("SCOOP first -- sweep lane r {} ({})", fmt(sw.f(), ".2f"), swhy.pystr())
            } else {
                format!("no sweep ({})", swhy.pystr())
            };
            let ft = self._feed_tag(w);
            p07_log(w, format!("{ft}: {msg}"));
            let rs = self._retro_set(w).shallow_copy();
            rs.push(fs.clone());
            w.set("retro", p07_sorted(&rs));
            let tgt = self.lift_target(w, &fs);
            let npl = self._plane_n(w, &fs);
            let phi = self._lift_phase(w, &tgt, &V::F(-1.0), &V::B(false), &npl);
            w.set("farm", dict! {"phase" => "launch", "slot" => FEED_SLOT, "t0" => t, "phi" => phi, "launcher" => V::None,
                                 "nuke" => V::None, "retro" => true});
            let rr = w.get_or("ring_retro", 0.0).f();
            let dw = self._dual_word(w);
            let ft = self._feed_tag(w);
            p07_log(w, format!("{ft}: the ring is down to {} % (retro {} %) -- lifting a feed moon {dw} to r {} \
                                to break it up there ({}); DUAL RING stays on",
                               fmt(rf * 100.0, ".0f"), fmt(rr * 100.0, ".0f"), fmt(lane.f(), ".2f"), why.pystr()));
            return V::None;
        }
        if !fd.g("retro").truthy() {
            return V::None;
        }
        if !w.get_or("farm_on", true).truthy() {
            self._feed_retro_end(w, &V::s("RING FARM OFF"));
            return V::None;
        }
        let f = w.g("farm");
        if f.is_some() {
            if p07_in_ids(w, &fs) {
                self.p07_team_catch(w, t);
                let (r_, v_) = self.p07_rel(w, &fs);
                let lz = cross3(r_, v_)[2];
                let ft = self._feed_tag(w);
                let dw = self._dual_word(w);
                p07_log(w, format!("{ft}: {FEED_SLOT} lifted (Lz {}) -- the team catches it {dw} at the top, r {}",
                                   fmt(lz, "+.3f"), fmt(w.gk("home").gk(FEED_SLOT).f(), ".2f")));
            } else if f.g("phase").str_eq("shot") && !p07_in_ids(w, &f.g("nuke")) {
                self._feed_retro_end(w, &V::s("the charge missed the star -- no feed moon"));
            } else if t - f.gk("t0").f() > FARM_TIMEOUT {
                self._feed_retro_end(w, &V::from(format!("the lift timed out ({} su)", fmt(FARM_TIMEOUT, ".0f"))));
            }
            return V::None;
        }
        self._feed_demolish(w, &fd);
        V::None
    }

    /// `def _feed_free_update(w):`  (reference line 5516)
    pub fn _feed_free_update(&mut self, w: &V) -> V {
        let t = self.sim_t(w);
        let fs = V::s(FEED_SLOT);
        let fd = w.g("feed");
        if fd.is_none() {
            let rf = w.get_or("ring_frac", 1.0).f();
            if !FREE_FEED || !w.get_or("farm_on", true).truthy() || w.g("herd").truthy()
                || w.get_or("feed_cool", -1e9).f() > t
                || rf >= self.RING_LOW || p07_in_ids(w, &fs) || w.g("refill_catch").truthy() || w.g("mode_trim").is_some()
                || w.g("sys_req").truthy() || self._danger_moons(w).truthy()
            {
                return V::None;
            }
            let lr = self._feed_lane(w);
            let (lane, why) = (lr.at(0), lr.at(1));
            w.set("feed", dict! {"phase" => "lift", "style" => "demolish", "free" => true, "t0" => t, "rf0" => rf,
                                 "lane" => lane.clone()});
            self._plane_set(w, &fs, &V::None);
            w.gk("home").set(FEED_SLOT, lane.clone());
            let tgt = self.lift_target(w, &fs);
            let npl = self._plane_n(w, &fs);
            let phi = self._lift_phase(w, &tgt, &V::F(1.0), &V::B(false), &npl);
            w.set("farm", dict! {"phase" => "launch", "slot" => FEED_SLOT, "t0" => t, "phi" => phi, "launcher" => V::None,
                                 "nuke" => V::None});
            p07_log(w, format!("RING FEED (free): the ring is down to {} % -- lifting a feed moon to r {} \
                                to break it up there ({}); FREE stays on, the goal orbits stay held",
                               fmt(rf * 100.0, ".0f"), fmt(lane.f(), ".2f"), why.pystr()));
            return V::None;
        }
        if !fd.g("free").truthy() {
            return V::None;
        }
        if !w.get_or("farm_on", true).truthy() {
            self._feed_free_end(w, &V::s("RING FARM OFF"));
            return V::None;
        }
        let dz = self._danger_moons(w);
        if dz.truthy() && !p07_min_key(&dz).str_eq(FEED_SLOT) {
            let who = p07_min_key(&dz);
            self._feed_free_end(w, &V::from(format!("{} is heading for the star -- the feed yields", who.pystr())));
            return V::None;
        }
        let f = w.g("farm");
        if f.is_some() {
            if p07_in_ids(w, &fs) {
                self.p07_team_catch(w, t);
                p07_log(w, format!("RING FEED (free): {FEED_SLOT} lifted -- the team catches it at the top, r {}",
                                   fmt(w.gk("home").gk(FEED_SLOT).f(), ".2f")));
            } else if f.g("phase").str_eq("shot") && !p07_in_ids(w, &f.g("nuke")) {
                self._feed_free_end(w, &V::s("the charge missed the star -- no feed moon"));
            } else if t - f.gk("t0").f() > FARM_TIMEOUT {
                self._feed_free_end(w, &V::from(format!("the lift timed out ({} su)", fmt(FARM_TIMEOUT, ".0f"))));
            }
            return V::None;
        }
        self._feed_demolish(w, &fd);
        V::None
    }

    /// `def _feed_free_end(w, why):`  (reference line 5566)
    pub fn _feed_free_end(&mut self, w: &V, why: &V) -> V {
        let f = w.g("farm");
        let nm = f.og("nuke");
        if nm.is_some() && (p07_in_ids(w, &nm) || w.gk("nukes").has(nm.clone())) {
            w.gk("nukes").pop(nm.clone());
            if p07_in_ids(w, &nm) {
                let k = self.id_index(w, &nm);
                self.sim_remove(w, k);
                w.gk("ids").remove_item(&nm);
            }
        }
        w.set("farm", V::None);
        if w.g("refill_catch").str_eq(FEED_SLOT) {
            w.set("refill_catch", V::None);
        }
        w.set("feed", V::None);
        w.set("feed_cool", self.sim_t(w) + FEED_COOL);
        p07_log(w, format!("RING FEED (free): {}", why.pystr()));
        V::None
    }

    /// `def _feed_demolish(w, fd):`  (reference line 5583)
    pub fn _feed_demolish(&mut self, w: &V, fd: &V) -> V {
        let t = self.sim_t(w);
        let fs = V::s(FEED_SLOT);
        let there = p07_in_ids(w, &fs);
        let mut done: Option<String> = None;
        let rv = fd.g("retro").truthy();
        let mut tag = if rv { self._feed_tag(w) } else { "RING FEED".to_string() };
        let mode = w.get_or("mode", MODE_NORMAL);
        let md_ok = if rv { p07_dual(&mode) } else if fd.g("free").truthy() { mode.str_eq(MODE_FREE) } else { mode.str_eq(MODE_NORMAL) };
        if fd.g("free").truthy() {
            tag = "RING FEED (free)".to_string();
        }
        let phase = fd.gk("phase");
        if phase.str_eq("lift") {
            if there && !w.g("refill_catch").truthy() && md_ok && fd.g("sweep").is_some() {
                let (r_, _v_) = self.p07_rel(w, &fs);
                let slots: Vec<V> = self.bodies(w).slice(Some(1), Some(5)).iter_vec().iter().map(|b| b.at(0)).collect();
                if slots.iter().any(|s| s.str_eq(FEED_SLOT)) {
                    let o1 = self._scoop_out(w);
                    let o2 = self._scoop_out(w);
                    let m0 = self.p07_m(w, &fs);
                    fd.upd(&[("phase", V::s("sweep")), ("t_sw", V::F(t)), ("t_mark", V::F(t)), ("out_mark", o1), ("out0", o2),
                             ("n_orb", V::I(0)), ("m_sw0", V::F(m0))]);
                    let oa = self._orbit_a(w, &fs).at(0).f();
                    let so = self._scoop_out(w).f();
                    let ft = self._feed_tag(w);
                    let dw = self._dual_word(w);
                    p07_log(w, format!("{ft}: F caught {dw} on the sweep lane, r {} (orbit a {}) -- SWEEPING the stray retro material ({} %)",
                                       fmt(norm3(r_), ".2f"), fmt(oa, ".2f"), fmt(100.0 * so, ".1f")));
                } else {
                    let why = format!("no grain-counter slot for F (bodies {}) -- no sweep", V::list(slots).repr());
                    self._scoop_drop(w, fd, &V::from(why));
                }
            } else if there && !w.g("refill_catch").truthy() && md_ok {
                fd.upd(&[("phase", V::s("break")), ("t1", V::F(t))]);
                let (r_, v_) = self.p07_rel(w, &fs);
                let mid = if rv {
                    let lz = cross3(r_, v_)[2];
                    let oa = self._orbit_a(w, &fs).at(0).f();
                    let dw = self._dual_word(w);
                    format!("{dw} (Lz {}, orbit a {}) -- ", fmt(lz, "+.3f"), fmt(oa, ".2f"))
                } else {
                    String::new()
                };
                p07_log(w, format!("{tag}: feed moon caught at r {} -- {mid}blasting it apart", fmt(norm3(r_), ".2f")));
            } else if !there && md_ok && t - fd.gk("t0").f() > 5.0 {
                done = Some("the lift missed -- no feed moon".to_string());
            }
        } else if (phase.str_eq("sweep") || phase.str_eq("drop")) && !there {
            done = Some(format!("the feed moon was lost in the {}", fd.gk("phase").pystr()));
        } else if phase.str_eq("sweep") {
            self._scoop_sweep(w, fd);
        } else if phase.str_eq("drop") {
            if !fd.g("xfer").truthy() && fd.g("t_round").is_none()
                && norm3(self._scoop_drop_need(w, fd).at(0).v3()) < DUAL_SCOOP_CIRC
            {
                fd.set("t_round", t);
            }
            let tr = fd.g("t_round");
            if !fd.g("xfer").truthy()
                && ((tr.is_some() && t - tr.f() > DUAL_SCOOP_SETTLE) || t - fd.get_or("t_arr", t).f() > DUAL_SCOOP_ROUND_T)
            {
                fd.upd(&[("phase", V::s("break")), ("t1", V::F(t))]);
                let (r_, v_) = self.p07_rel(w, &fs);
                let oa = self._orbit_a(w, &fs).at(0).f();
                let lz = cross3(r_, v_)[2];
                let sc = if fd.has("m_sw0") { (self.p07_m(w, &fs) - fd.gk("m_sw0").f()) * 1e4 } else { 0.0 };
                p07_log(w, format!("{tag}: feed moon on the retro ring lane at r {} (orbit a {}, Lz {}; scooped {}e-4) -- blasting it apart",
                                   fmt(norm3(r_), ".2f"), fmt(oa, ".2f"), fmt(lz, "+.3f"), fmt(sc, ".3f")));
            } else if fd.g("xfer").truthy() && {
                let tx = fd.gk("t_x").f();
                let p = self._scoop_period(w, &V::F(0.5 * (fd.gk("x_q").f() + fd.gk("lane").f()))).f();
                t - tx > DUAL_SCOOP_XFER_MAX * 0.5 * p
            } {
                self._scoop_drop(w, fd, &V::s("the drop is overdue"));
            }
        } else if !there {
            done = Some(format!("feed moon broken up after {} su -- its fragments go round the {}",
                                fmt(t - fd.gk("t1").f(), ".0f"), if rv { if w.g("mode").str_eq(MODE_POLAR) { "polar ring" } else { "retrograde ring backwards" } } else { "outer ring" }));
        }
        if done.is_none() && !fd.gk("phase").str_eq("sweep") {
            let t0 = fd.gk("t0");
            if t - fd.get_or("t_drop", t0).f() > FEED_DEMO_TIMEOUT {
                done = Some(format!("gives up after {} su{}", fmt(FEED_DEMO_TIMEOUT, ".0f"),
                                    if there { " (the feed moon stays where it is)" } else { "" }));
            }
        }
        if let Some(done) = done {
            p07_log(w, format!("{tag}: {done}"));
            w.set("feed", V::None);
            w.set("feed_cool", t + FEED_COOL);
            if rv {
                self._feed_retro_unset(w);
            }
        }
        V::None
    }

    /// max / min of FEED_PAIR by mass (first on ties, like Python)
    fn p07_pair_by_mass(&mut self, w: &V, want_max: bool) -> (V, V) {
        let mut best: Option<(&str, f64)> = None;
        for &n in FEED_PAIR {
            let m = self.p07_m(w, &V::s(n));
            match best {
                None => best = Some((n, m)),
                Some((_, b)) => if (want_max && m > b) || (!want_max && m < b) { best = Some((n, m)) },
            }
        }
        let imp = best.unwrap().0;
        let tgt = *FEED_PAIR.iter().find(|n| **n != imp).unwrap();
        (V::s(imp), V::s(tgt))
    }

    /// `def _feed_update(w):`  (reference line 5648)
    pub fn _feed_update(&mut self, w: &V) -> V {
        self.tr("_feed_update", w);
        let mut fd = w.g("feed");
        let fs = V::s(FEED_SLOT);
        if fd.is_none() {
            let rf_v = w.get_or("ring_frac", 1.0);
            let rf = rf_v.f();
            let t = self.sim_t(w);
            if w.get_or("farm_on", true).truthy() && w.get_or("mode", MODE_NORMAL).str_eq(MODE_NORMAL)
                && !w.g("refill_catch").truthy() && w.gk("team").g("target").is_none()
                && self.refill_slot(w).is_some() && t >= w.get_or("refill_next", -1.0).f()
            {
                w.set("refill_next", t + REFILL_COOL);
                let slot = self.refill_slot(w);
                p07_log(w, format!("AUTO REFILL: slot {} is empty and the team is free -- lifting a new {}", slot.pystr(), slot.pystr()));
                self._mode_set(w, &V::s(MODE_FARM), &slot);
                return V::None;
            }
            if !w.get_or("farm_on", true).truthy() || !w.get_or("mode", MODE_NORMAL).str_eq(MODE_NORMAL) || w.g("herd").truthy()
                || w.get_or("feed_cool", -1e9).f() > t
            {
                return V::None;
            }
            if FEED_STYLE == "demolish" {
                let tmf = w.gk("team");
                if rf >= self.RING_LOW || p07_in_ids(w, &fs) || w.g("refill_catch").truthy()
                    || (tmf.g("target").is_some() && !(tmf.g("cls").str_eq("trim") || tmf.g("cls").str_eq("shape")))
                {
                    return V::None;
                }
                if tmf.g("target").is_some() {
                    p07_log(w, format!("RING FEED interrupts the team's {} job on {}", tmf.g("cls").pystr(), tmf.g("target").pystr()));
                    tmf.upd(&[("target", V::None), ("mode", V::None), ("cls", V::None), ("dir", V::None), ("J", V::F(0.0)),
                              ("dm", V::F(0.0)), ("prevS", V::new_dict())]);
                }
                let lr = self._feed_lane(w);
                let (lane, why) = (lr.at(0), lr.at(1));
                w.set("feed", dict! {"phase" => "lift", "style" => "demolish", "t0" => t, "rf0" => rf_v.clone(), "lane" => lane.clone()});
                w.gk("home").set(FEED_SLOT, lane.clone());
                p07_log(w, format!("RING FEED: the ring is down to {} % -- lifting a feed moon to r {} to break it up there ({})",
                                   fmt(rf * 100.0, ".0f"), fmt(lane.f(), ".2f"), why.pystr()));
                self._mode_set(w, &V::s(MODE_FARM), &fs);
                return V::None;
            }
            if rf >= self.RING_LOW {
                if FEED_STYLE != "plunge" || rf >= self.FEED_OPP || w.g("refill_catch").truthy()
                    || !FEED_PAIR.iter().all(|n| p07_in_ids(w, &V::s(n))) || t < w.get_or("opp_next", -1.0).f()
                {
                    return V::None;
                }
                w.set("opp_next", t + FEED_OPP_EVERY);
                let (imp, tgt) = self.p07_pair_by_mass(w, true);
                for &n in FEED_PAIR {
                    if norm3(self.p07_rel(w, &V::s(n)).0) > R_EXIT {
                        return V::None;
                    }
                }
                let qs = V::list(PLUNGE_QS.iter().filter(|q| **q <= FEED_OPP_Q).map(|q| V::F(*q)).collect());
                let best = self._plunge_window(w, &imp, &tgt, &qs);
                if best.is_none() {
                    return V::None;
                }
                let r0 = self.p07_rel(w, &imp).0;
                let rn0 = norm3(r0);
                let mu0 = self.p07_mu(w);
                let (b0, b1, b2) = (best.at(0), best.at(1).f(), best.at(2));
                let nm = w.gk("n_merge");
                let nfd = dict! {"phase" => "flip", "sub" => "brake", "style" => "plunge", "imp" => imp.clone(), "tgt" => tgt.clone(),
                                 "t1" => t, "tw0" => t, "next_plan" => t, "merges0" => nm, "nuked" => V::list(vec![]),
                                 "q" => b0.clone(), "va" => b2.clone(), "h_t" => rn0 * b2.f(), "E_t" => -mu0 / (rn0 + b0.f()),
                                 "opp" => true};
                w.set("feed", nfd);
                p07_log(w, format!("RING FEED (opportunistic): ring at {} %, a good window -- braking {} to dive to {} into {} (predicted crossing {} deg)",
                                   fmt(rf * 100.0, ".0f"), imp.pystr(), fmt(b0.f(), ".2f"), tgt.pystr(), fmt(np::degrees(b1), "+.0f")));
                return imp;
            }
            fd = dict! {"phase" => "gather", "t0" => t};
            w.set("feed", fd.clone());
            p07_log(w, format!("RING FEED: the ring is down to {} % -- the team will crash two moons into it",
                               fmt(w.get_or("ring_frac", 1.0).f() * 100.0, ".0f")));
        }
        if !w.get_or("farm_on", true).truthy() {
            p07_log(w, "RING FEED stopped (RING FARM OFF)".to_string());
            w.set("feed", V::None);
            return V::None;
        }
        if fd.g("style").str_eq("demolish") {
            self._feed_demolish(w, &fd);
            return V::None;
        }
        let t = self.sim_t(w);
        if fd.gk("phase").str_eq("gather") {
            let missing: Vec<&str> = FEED_PAIR.iter().copied().filter(|n| !p07_in_ids(w, &V::s(n))).collect();
            if !w.get_or("mode", MODE_NORMAL).str_eq(MODE_NORMAL) || w.g("refill_catch").truthy() {
                return V::None;
            }
            if !missing.is_empty() {
                self._mode_set(w, &V::s(MODE_FARM), &V::s(missing[0]));
                p07_log(w, format!("RING FEED: lifting a new {} off the star first (auto refill)", missing[0]));
                return V::None;
            }
            if FEED_STYLE == "plunge" {
                let (imp, tgt) = self.p07_pair_by_mass(w, true);
                fd.upd(&[("phase", V::s("flip")), ("sub", V::s("window")), ("style", V::s("plunge")), ("imp", imp.clone()),
                         ("tgt", tgt.clone()), ("t1", V::F(t)), ("tw0", V::F(t)), ("next_plan", V::F(t)),
                         ("merges0", w.gk("n_merge")), ("nuked", V::list(vec![]))]);
                p07_log(w, format!("RING FEED: PLUNGE -- waiting for the window to drop {} past the star into {}", imp.pystr(), tgt.pystr()));
                return imp;
            }
            let (imp, tgt) = self.p07_pair_by_mass(w, false);
            fd.upd(&[("phase", V::s("flip")), ("sub", V::s("raise")), ("imp", imp.clone()), ("tgt", tgt.clone()), ("t1", V::F(t)),
                     ("merges0", w.gk("n_merge"))]);
            p07_log(w, format!("RING FEED: FAR TURN -- pushing {} out to {} where it is slow, turning it round there, then a STAR DIVE into {} on the way back in",
                               imp.pystr(), pyfmt::repr_f(FLIP_R_FAR), tgt.pystr()));
        }
        if !fd.gk("phase").str_eq("flip") {
            return V::None;
        }
        let (imp, tgt) = (fd.gk("imp"), fd.gk("tgt"));
        if !p07_in_ids(w, &imp) || !p07_in_ids(w, &tgt) {
            if w.gk("n_merge").f() > fd.get_or("merges0", 0i64).f() {
                let sub = fd.g("sub");
                let how = if sub.str_eq("guide") { "STAR-DIVE" }
                          else if ["raise", "out", "turn", "fall"].iter().any(|s| sub.str_eq(s)) { "MID-FLIP" } else { "HEAD-ON" };
                p07_log(w, format!("RING FEED: {how} CRASH after {} sim units -- the debris goes into the ring", fmt(t - fd.gk("t1").f(), ".1f")));
            } else {
                let gone = if !p07_in_ids(w, &imp) { imp.clone() } else { tgt.clone() };
                p07_log(w, format!("RING FEED: lost {} before the crash (star / tide) -- no debris this time", gone.pystr()));
            }
            w.set("feed", V::None);
            w.set("feed_cool", t + FEED_COOL);
            return V::None;
        }
        if t - fd.gk("t1").f() > FEED_TIMEOUT && !fd.g("sub").str_eq("window") {
            p07_log(w, format!("RING FEED gives up: no crash after {} sim units", fmt(FEED_TIMEOUT, ".0f")));
            w.set("feed", V::None);
            w.set("feed_cool", t + FEED_COOL);
            return V::None;
        }
        let sub = fd.gk("sub");
        let sub_s = sub.as_str().to_string();
        let (r, v) = self.p07_rel(w, &imp);
        let rn = norm3(r);
        if rn > R_EXIT || norm3(self.p07_rel(w, &tgt).0) > R_EXIT {
            let who = if rn > R_EXIT { imp.pystr() } else { tgt.pystr() };
            return self._feed_quit(w, &V::from(format!("{who} is out of reach (beyond {})", fmt(R_EXIT, ".1f"))));
        }
        if ["window", "brake", "plunge", "oberth"].contains(&sub_s.as_str()) {
            return self._plunge_update(w, &fd, &imp, &tgt, &V::from(r), &V::from(v), &V::F(rn));
        }
        if sub_s == "guide" && fd.g("style").str_eq("plunge") {
            if t > fd.gk("t_hit").f() + DIVE_LATE {
                return self._feed_quit(w, &V::from(format!("the side attack missed {}", tgt.pystr())));
            }
            return imp;
        }
        if sub_s == "guide" && self.peri(w, &imp).f() < ROCHE_R + 0.02 {
            fd.set("sub", "aim");
            let pq = self.peri(w, &imp).f();
            p07_log(w, format!("RING FEED: the dive went too deep ({}) -- pulling {} out, head-on instead", fmt(pq, ".2f"), imp.pystr()));
            return imp;
        }
        let mu_s = self.p07_mu(w);
        let lz = r[0] * v[1] - r[1] * v[0];
        if sub_s == "raise" {
            let el = self.kepler_elements(&V::from(r), &V::from(v), &V::F(mu_s));
            if el.is_none() || el.at(0).f() * (1.0 + el.at(1).f()) >= FLIP_R_FAR {
                fd.set("sub", "out");
                p07_log(w, format!("RING FEED: {} is on its way out to {} -- coasting up", imp.pystr(), pyfmt::repr_f(FLIP_R_FAR)));
            }
        } else if sub_s == "out" {
            if dot3(r, v) <= 0.0 {
                let th0 = div3([-r[1], r[0], 0.0], pymax(np::hypot2(r[0], r[1]), 1e-9));
                fd.upd(&[("sub", V::s("turn")), ("vt0", V::F(dot3(v, th0).abs())), ("sgn", V::F(if lz > 0.0 { 1.0 } else { -1.0 }))]);
                p07_log(w, format!("RING FEED: {} at the far point ({}, sideways speed {}) -- turning it round",
                                   imp.pystr(), fmt(rn, ".2f"), fmt(fd.gk("vt0").f(), ".2f")));
            }
        } else if sub_s == "turn" {
            if lz * fd.gk("sgn").f() < 0.0 && lz.abs() > 0.8 * fd.gk("vt0").f() * rn {
                fd.upd(&[("sub", V::s("fall")), ("t_fall", V::F(t)), ("next_plan", V::F(t))]);
                p07_log(w, format!("RING FEED: {} flies backwards -- falling in, the dive is calculated on the way", imp.pystr()));
            }
        } else if sub_s == "fall" {
            if t >= fd.gk("next_plan").f() {
                fd.set("next_plan", t + DIVE_PLAN_EVERY);
                let pl = self._dive_pick(w, &imp, &tgt);
                if pl.is_some() {
                    fd.upd(&[("sub", V::s("guide")), ("plan", pl.clone()), ("t_dive", V::F(t)), ("t_hit", V::F(t + pl.gk("tof").f())),
                             ("g_next", V::F(-1.0)), ("dv", V::zeros3())]);
                    p07_log(w, format!("RING FEED: STAR DIVE -- {} on a backwards intercept of {}: hit in {} sim units at {}, closest to the star {}, speed change {}",
                                       imp.pystr(), tgt.pystr(), fmt(pl.gk("tof").f(), ".1f"), fmt(pl.gk("vrel").f(), ".2f"),
                                       fmt(pl.gk("q").f(), ".2f"), fmt(pl.gk("dv").f(), ".2f")));
                } else if dot3(r, v) > 0.0 && t - fd.gk("t_fall").f() > 2.0 {
                    fd.upd(&[("sub", V::s("wait")), ("t_wait", V::F(t)), ("next_plan", V::F(t + 0.5))]);
                    p07_log(w, format!("RING FEED: no dive on the way in -- waiting {} outside {}'s lane", pyfmt::repr_f(DIVE_DR), tgt.pystr()));
                }
            }
        } else if sub_s == "wait" {
            if t - fd.gk("t_wait").f() > DIVE_WAIT_MAX {
                fd.set("sub", "aim");
                p07_log(w, "RING FEED: no dive window -- head-on instead".to_string());
            } else if t >= fd.gk("next_plan").f() {
                fd.set("next_plan", t + DIVE_PLAN_EVERY);
                let pl = self._dive_pick(w, &imp, &tgt);
                if pl.is_some() {
                    fd.upd(&[("sub", V::s("guide")), ("plan", pl.clone()), ("t_dive", V::F(t)), ("t_hit", V::F(t + pl.gk("tof").f())),
                             ("g_next", V::F(-1.0)), ("dv", V::zeros3())]);
                    p07_log(w, format!("RING FEED: STAR DIVE -- {} on a backwards intercept of {}: hit in {} sim units at {}, closest to the star {}, speed change {} (re-aimed every {} by the same math)",
                                       imp.pystr(), tgt.pystr(), fmt(pl.gk("tof").f(), ".1f"), fmt(pl.gk("vrel").f(), ".2f"),
                                       fmt(pl.gk("q").f(), ".2f"), fmt(pl.gk("dv").f(), ".2f"), pyfmt::repr_f(DIVE_GUIDE_EVERY)));
                }
            }
        } else if sub_s == "guide" {
            if t > fd.gk("t_hit").f() + DIVE_LATE {
                fd.set("sub", "aim");
                p07_log(w, format!("RING FEED: the dive missed {} -- head-on instead", tgt.pystr()));
            }
        }
        imp
    }

    /// `def _feed_quit(w, why):`  (reference line 5817)
    pub fn _feed_quit(&mut self, w: &V, why: &V) -> V {
        p07_log(w, format!("RING FEED gives up: {}", why.pystr()));
        w.set("feed", V::None);
        w.set("feed_cool", self.sim_t(w) + FEED_COOL);
        V::None
    }

    /// PLUNGE_NUKES nukes' total dv for a moon of mass m
    fn p07_nukes_dv(m0: f64) -> f64 {
        let mut m = m0;
        let mut dvn = 0.0;
        for _ in 0..PLUNGE_NUKES {
            let J = pymin(J_NUKE_MAX, 0.9 * m * V_EJ);
            m -= J / V_EJ;
            dvn += J / pymax(m, 1e-12);
        }
        dvn
    }

    /// `def _plunge_predict(w, imp, tgt, q, t_brake):`  (reference line 5824)
    pub fn _plunge_predict(&mut self, w: &V, imp: &V, tgt: &V, q: &V, t_brake: &V) -> V {
        let mu = self.p07_mu(w);
        let (ri, vi) = self.p07_rel(w, imp);
        let (rt, vt) = self.p07_rel(w, tgt);
        let q = q.f();
        let t_brake = t_brake.f();
        let (r0, v0) = self.p07_prop(&V::from(ri), &V::from(vi), 0.5 * t_brake, mu);
        let rn = norm3(r0);
        if q >= rn {
            return V::None;
        }
        let rh = div3(r0, rn);
        let hv = cross3(r0, v0);
        let hh = div3(hv, pymax(norm3(hv), 1e-12));
        let th = cross3(hh, rh);
        let a = 0.5 * (rn + q);
        let va = (mu * (2.0 / rn - 1.0 / a)).sqrt();
        let t_half = PI * (a.powf(3.0) / mu).sqrt();
        let vp = (mu * (2.0 / q - 1.0 / a)).sqrt();
        let m = self.p07_m(w, imp);
        let dvn = Self::p07_nukes_dv(m);
        let rp = V::from(scale3(neg3(rh), q));
        let vpv = V::from(scale3(neg3(th), vp + dvn));
        let R_t = norm3(rt);
        let (mut t_lo, mut t_hi): (f64, Option<f64>) = (0.0, None);
        for k in 1..81i64 {
            let (x, _) = self.p07_prop(&rp, &vpv, 0.05 * k as f64, mu);
            if norm3(x) >= R_t {
                t_lo = 0.05 * (k - 1) as f64;
                t_hi = Some(0.05 * k as f64);
                break;
            }
        }
        let Some(mut t_hi) = t_hi else { return V::None; };
        for _ in 0..18 {
            let tm_ = 0.5 * (t_lo + t_hi);
            let (x, _) = self.p07_prop(&rp, &vpv, tm_, mu);
            if norm3(x) < R_t { t_lo = tm_; } else { t_hi = tm_; }
        }
        let (xc, _) = self.p07_prop(&rp, &vpv, t_hi, mu);
        let (xt, _) = self.p07_prop(&V::from(rt), &V::from(vt), 0.5 * t_brake + t_half + t_hi, mu);
        let miss = np::pymod(xc[1].atan2(xc[0]) - xt[1].atan2(xt[0]) + PI, 2.0 * PI) - PI;
        tup![miss, va]
    }

    /// `def _plunge_aim(w, fd, imp, tgt, r, v, t_p):`  (reference line 5869)
    pub fn _plunge_aim(&mut self, w: &V, fd: &V, imp: &V, tgt: &V, r: &V, v: &V, t_p: &V) -> V {
        let mu = self.p07_mu(w);
        let tb = pymax(t_p.f() - PLUNGE_LEAD, 0.0) + 0.25;
        let (rb, vb) = self.p07_prop(r, v, tb, mu);
        let rbv = V::from(rb);
        let (rt, vt) = self.p07_rel(w, tgt);
        let (rtv, vtv) = (V::from(rt), V::from(vt));
        let m = self.p07_m(w, imp);
        let cap = Self::p07_nukes_dv(m);
        let mut best: Option<(f64, f64, V3, f64)> = None;
        for &tof in PLUNGE_TOF {
            let (rtf, vtf) = self.p07_prop(&rtv, &vtv, tb + tof, mu);
            let sol = self.kepler_lambert(&rbv, &V::from(rtf), &V::F(tof), &V::F(mu), &V::B(false));
            if sol.is_none() {
                continue;
            }
            let dvv = sub3(sol.at(0).v3(), vb);
            let dv = norm3(dvv);
            if dv > cap * 1.1 {
                continue;
            }
            let vrel = norm3(sub3(sol.at(1).v3(), vtf));
            if best.is_none() || vrel > best.unwrap().3 {
                best = Some((tof, dv, div3(dvv, pymax(dv, 1e-12)), vrel));
            }
        }
        match best {
            None => {
                fd.set("ob_dir", V::None);
                fd.set("ob_dv", cap);
            }
            Some((tof, dv, dir, vrel)) => {
                let t = self.sim_t(w);
                fd.upd(&[("ob_dir", V::from(dir)), ("ob_dv", V::F(dv)), ("ob_vrel", V::F(vrel)), ("t_hit", V::F(t + tb + tof))]);
            }
        }
        V::None
    }

    /// `def _plunge_window(w, imp, tgt, qs):`  (reference line 5900)
    pub fn _plunge_window(&mut self, w: &V, imp: &V, tgt: &V, qs: &V) -> V {
        let mu = self.p07_mu(w);
        let (r, v) = self.p07_rel(w, imp);
        let rn = norm3(r);
        let amax = 2.0 * F_LASER / self.p07_m(w, imp) * DIVE_EFF;
        for qv in qs.iter_vec() {
            let q = qv.f();
            let a = 0.5 * (rn + q);
            let dvb = (norm3(v) - (mu * (2.0 / rn - 1.0 / a)).sqrt()).abs();
            let pr = self._plunge_predict(w, imp, tgt, &qv, &V::F(dvb / amax));
            if pr.is_some() && pr.at(0).f().abs() < PLUNGE_WIN {
                return tup![qv, pr.at(0), pr.at(1)];
            }
        }
        V::None
    }

    /// `def _plunge_update(w, fd, imp, tgt, r, v, rn):`  (reference line 5915)
    pub fn _plunge_update(&mut self, w: &V, fd: &V, imp: &V, tgt: &V, r: &V, v: &V, rn: &V) -> V {
        self.tr("_plunge_update", w);
        let t = self.sim_t(w);
        let sub = fd.gk("sub");
        let mu = self.p07_mu(w);
        let rn_f = rn.f();
        let (r3, v3) = (r.v3(), v.v3());
        if sub.str_eq("window") {
            if t - fd.gk("tw0").f() > PLUNGE_WAIT_MAX {
                return self._feed_quit(w, &V::from(format!("no plunge window in {} sim units", fmt(PLUNGE_WAIT_MAX, ".0f"))));
            }
            if t >= fd.gk("next_plan").f() {
                fd.set("next_plan", t + DIVE_PLAN_EVERY);
                let qs = V::list(PLUNGE_QS.iter().map(|q| V::F(*q)).collect());
                let best = self._plunge_window(w, imp, tgt, &qs);
                if best.is_some() {
                    let (b0, b1, b2) = (best.at(0), best.at(1).f(), best.at(2));
                    fd.upd(&[("sub", V::s("brake")), ("q", b0.clone()), ("va", b2.clone()), ("t1", V::F(t)),
                             ("h_t", V::F(rn_f * b2.f())), ("E_t", V::F(-mu / (rn_f + b0.f())))]);
                    p07_log(w, format!("RING FEED: PLUNGE window -- braking {} to dive to {} from the star (predicted crossing {} deg from {})",
                                       imp.pystr(), fmt(b0.f(), ".2f"), fmt(np::degrees(b1), "+.0f"), tgt.pystr()));
                }
            }
        } else if sub.str_eq("brake") {
            let need = self._feed_need(w, imp).at(0).v3();
            if norm3(need) < 0.01 || self.kepler_periapsis(r, v, &V::F(mu)).f() <= fd.gk("q").f() + 0.01 {
                fd.set("sub", "plunge");
                let pq = self.kepler_periapsis(r, v, &V::F(mu)).f();
                p07_log(w, format!("RING FEED: brake done -- {} falls toward the star (periapsis {}), ships to its tail", imp.pystr(), fmt(pq, ".2f")));
            }
        } else if sub.str_eq("plunge") {
            let el = self.kepler_elements(r, v, &V::F(mu));
            if el.is_none() || dot3(r3, v3) > 0.0 {
                if fd.g("ob_dir").is_none() {
                    return self._feed_quit(w, &V::from(format!("{} passed the star before the nukes were aimed", imp.pystr())));
                }
                fd.set("sub", "oberth");
                fd.set("t_ob", t);
            } else {
                let (e, E, n) = (el.at(1).f(), el.at(2).f(), el.at(3).f());
                let t_p = (2.0 * PI - (E - e * E.sin())) / n;
                if t_p <= PLUNGE_PREP && t >= fd.get_or("aim_next", -1.0).f() {
                    fd.set("aim_next", t + DIVE_GUIDE_EVERY);
                    self._plunge_aim(w, fd, imp, tgt, r, v, &V::F(t_p));
                }
                if t_p <= PLUNGE_LEAD {
                    fd.set("sub", "oberth");
                    fd.set("t_ob", t);
                    if fd.g("ob_dir").is_none() {
                        p07_log(w, format!("RING FEED: OBERTH -- {} at {}: no aimed hit in reach, nukes straight ahead", imp.pystr(), fmt(rn_f, ".2f")));
                    } else {
                        p07_log(w, format!("RING FEED: OBERTH -- {} at {}, {} su before periapsis: nukes aimed for {} -> hit {} in {} su at {}",
                                           imp.pystr(), fmt(rn_f, ".2f"), fmt(t_p, ".2f"), fmt(fd.gk("ob_dv").f(), ".2f"), tgt.pystr(),
                                           fmt(fd.gk("t_hit").f() - t, ".2f"), fmt(fd.gk("ob_vrel").f(), ".2f")));
                    }
                }
            }
        } else if sub.str_eq("oberth") {
            if dot3(r3, v3) > 0.0
                && (fd.gk("nuked").len() as i64 >= PLUNGE_NUKES || t - fd.get_or("t_ob", t).f() > 1.0)
                && !w.gk("nukes").values().iter().any(|nk| nk.gk("target") == *imp)
            {
                let (ri, vi) = (r, v3);
                let (rt, vt) = self.p07_rel(w, tgt);
                let (rtv, vtv) = (V::from(rt), V::from(vt));
                let amax = 2.0 * F_LASER / self.p07_m(w, imp) * PLUNGE_EFF;
                let mut best: Option<(f64, f64, f64)> = None;
                for &tof in PLUNGE_TOF {
                    let (rtf, vtf) = self.p07_prop(&rtv, &vtv, tof, mu);
                    let sol = self.kepler_lambert(ri, &V::from(rtf), &V::F(tof), &V::F(mu), &V::B(false));
                    if sol.is_none() {
                        continue;
                    }
                    let (V1, V2) = (sol.at(0).v3(), sol.at(1).v3());
                    let dv = norm3(sub3(V1, vi));
                    if dv > amax * tof {
                        continue;
                    }
                    let vrel = norm3(sub3(V2, vtf));
                    if best.is_none() || vrel > best.unwrap().2 {
                        best = Some((tof, dv, vrel));
                    }
                }
                let Some((tof, dv, vrel)) = best else {
                    return self._feed_quit(w, &V::from(format!("no side-attack path from {} to {} after the Oberth burn", imp.pystr(), tgt.pystr())));
                };
                let plan = dict! {"tof" => tof, "dv" => dv, "vrel" => vrel};
                fd.upd(&[("sub", V::s("guide")), ("retro", V::B(false)), ("plan", plan), ("t_dive", V::F(t)), ("t_hit", V::F(t + tof)),
                         ("g_next", V::F(-1.0)), ("dv", V::zeros3())]);
                p07_log(w, format!("RING FEED: SIDE ATTACK -- {} at {} after the burn: hit {} in {} su at {}, speed change {}",
                                   imp.pystr(), fmt(norm3(v3), ".2f"), tgt.pystr(), fmt(tof, ".2f"), fmt(vrel, ".2f"), fmt(dv, ".2f")));
            }
        }
        imp.clone()
    }

    /// `def _feed_need(w, T):`  (reference line 5988)
    pub fn _feed_need(&mut self, w: &V, T: &V) -> V {
        let fd = { let f = w.g("feed"); if f.truthy() { f } else { V::new_dict() } };
        let sub = fd.get_or("sub", "tilt");
        let (r, v) = self.p07_rel(w, T);
        let rn = norm3(r);
        let rh = div3(r, pymax(rn, 1e-9));
        let mut th = cross3([0.0, 0.0, 1.0], rh);
        th = div3(th, pymax(norm3(th), 1e-9));
        let vh = div3(v, pymax(norm3(v), 1e-9));
        let now = V::s("now");
        if sub.str_eq("window") {
            return tup![V::zeros3(), neg3(vh), now];
        }
        if sub.str_eq("brake") {
            let hv = cross3(r, v);
            let th_ = cross3(div3(hv, pymax(norm3(hv), 1e-12)), rh);
            let mu = self.p07_mu(w);
            let vt_d = fd.gk("h_t").f() / rn;
            let vr_d = -pymax(2.0 * (fd.gk("E_t").f() + mu / rn) - vt_d * vt_d, 0.0).sqrt();
            let need = sub3(add3(scale3(th_, vt_d), scale3(rh, vr_d)), v);
            let nv = V::from(need);
            let d = if norm3(need) > 1e-9 { nv.clone() } else { V::from(neg3(vh)) };
            return tup![nv, d, now];
        }
        if sub.str_eq("plunge") {
            let d = fd.g("ob_dir");
            return tup![V::zeros3(), if d.is_none() { V::from(vh) } else { d }, now];
        }
        if sub.str_eq("oberth") {
            let d = fd.g("ob_dir");
            let d = if d.is_none() { V::from(vh) } else { d };
            let first = V::from(scale3(d.v3(), fd.get_or("ob_dv", 1.0).f()));
            return tup![first, d, now];
        }
        if (sub.str_eq("wait") || sub.str_eq("aim")) && p07_in_ids(w, &fd.g("tgt")) {
            let a_t = norm3(self.p07_rel(w, &fd.gk("tgt")).0) + if sub.str_eq("wait") { DIVE_DR } else { 0.0 };
            let m = self.p07_mu(w);
            let vw = scale3(neg3(th), (pymax(m, 1e-9) * pymax(2.0 / rn - 1.0 / a_t, 0.0)).sqrt());
            let need = V::from(sub3(vw, v));
            return tup![need.clone(), need, now];
        }
        if sub.str_eq("guide") && p07_in_ids(w, &fd.g("tgt")) {
            let t = self.sim_t(w);
            if t >= fd.get_or("g_next", -1.0).f() {
                fd.set("g_next", t + DIVE_GUIDE_EVERY);
                let retro = fd.get_or("retro", true);
                let dv = self._dive_guide(w, T, &fd.gk("tgt"), &fd.gk("t_hit"), &retro);
                fd.set("dv", dv);
            }
            let need = fd.gk("dv");
            let d = if norm3(need.v3()) > 1e-9 { need.clone() } else { V::from(vh) };
            return tup![need, d, now];
        }
        if sub.str_eq("raise") {
            let vv = V::from(vh);
            return tup![vv.clone(), vv, now];
        }
        if sub.str_eq("out") || sub.str_eq("fall") {
            return tup![V::zeros3(), vh, now];
        }
        if sub.str_eq("turn") {
            let th_ = scale3(div3([-r[1], r[0], 0.0], pymax(np::hypot2(r[0], r[1]), 1e-9)), fd.get_or("sgn", 1.0).f());
            let vt_now = sub3(v, scale3(rh, dot3(v, rh)));
            let need = sub3(scale3(th_, -fd.get_or("vt0", 0.0).f()), vt_now);
            let nv = V::from(need);
            let d = if norm3(need) > 1e-9 { nv.clone() } else { V::from(vh) };
            return tup![nv, d, now];
        }
        let m = self.p07_mu(w);
        let vc = (pymax(m, 1e-9) / rn).sqrt();
        let dv = sub3(scale3(th, -vc), v);
        let dn = norm3(dv);
        if dn < 0.005 {
            return tup![V::zeros3(), th, now];
        }
        let mut dperp = sub3(dv, scale3(vh, dot3(dv, vh)));
        if norm3(dperp) < 0.15 * dn {
            let hv = cross3(r, v);
            dperp = scale3(div3(hv, pymax(norm3(hv), 1e-12)), dn);
        }
        let d = sub3(add3(div3(dperp, pymax(norm3(dperp), 1e-12)), scale3(scale3(vh, vc - norm3(v)), 4.0)),
                     scale3(scale3(rh, dot3(v, rh)), 2.0));
        let d = V::from(div3(d, pymax(norm3(d), 1e-12)));
        tup![d.clone(), d, now]
    }

    /// `def _race_gate(w, k):`  (reference line 6054)
    pub fn _race_gate(&mut self, w: &V, k: &V) -> V {
        let st = self.part(w, 0).pt();
        let g = RACE_GATES[np::imod(k.i(), RACE_GATES.len() as i64) as usize];
        let (r, deg, z) = (g[0], g[1], g[2]);
        let a = np::radians(deg);
        V::from([st.x + r * a.cos(), st.y + r * a.sin(), st.z + z])
    }

    /// `def _race_grid(w, i):`  (reference line 6061)
    pub fn _race_grid(&mut self, w: &V, i: &V) -> V {
        let g = self._race_gate(w, &V::I(0)).v3();
        let st = self.part(w, 0).xyz();
        let rh = div3(sub3(g, st), pymax(norm3(sub3(g, st)), 1e-9));
        V::from(add3(g, scale3(rh, if *i == V::I(0) { 0.075 } else { -0.075 })))
    }

    /// `def _race_off(w, why):`  (reference line 6069)
    pub fn _race_off(&mut self, w: &V, why: &V) -> V {
        if w.g("race").truthy() {
            p07_log(w, format!("RACE called off: {}", why.pystr()));
        }
        w.set("race", V::None);
        V::None
    }

    /// `def _race_update(w):`  (reference line 6075)
    pub fn _race_update(&mut self, w: &V) -> V {
        self.tr("_race_update", w);
        let t = self.sim_t(w);
        let mut rc = w.g("race");
        if rc.is_none() {
            let ships = V::new_dict();
            let score = V::new_dict();
            for &sn in SHIPS {
                ships.set(sn, dict! {"gate" => 1i64, "lap" => 0i64, "t_lap" => 0.0});
            }
            for &sn in SHIPS {
                score.set(sn, 0i64);
            }
            rc = dict! {"phase" => "grid", "ships" => ships, "score" => score, "laps" => V::new_dict()};
            w.set("race", rc.clone());
            p07_log(w, "RACE: nothing to do -- the ships line up on the grid".to_string());
        }
        if rc.gk("phase").str_eq("grid") {
            let mut all = true;
            for (i, &sn) in SHIPS.iter().enumerate() {
                let x = self._pp(w, &V::s(sn)).xyz();
                let g = self._race_grid(w, &V::I(i as i64)).v3();
                if !(norm3(sub3(x, g)) < RACE_GRID_R) {
                    all = false;
                    break;
                }
            }
            if all {
                rc.set("phase", "go");
                for &sn in SHIPS {
                    rc.gk("ships").gk(sn).upd(&[("gate", V::I(1)), ("lap", V::I(0)), ("t_lap", V::F(t))]);
                }
                p07_log(w, "RACE: lights out!".to_string());
            }
            return V::None;
        }
        let n = RACE_GATES.len() as i64;
        for (i, &sn) in SHIPS.iter().enumerate() {
            let s = rc.gk("ships").gk(sn);
            let x = self._pp(w, &V::s(sn)).xyz();
            let gate = self._race_gate(w, &s.gk("gate")).v3();
            let dg = norm3(sub3(x, gate));
            let prev = s.get_or("dprev", 9.0).f();
            s.set("dprev", dg);
            if !(prev < RACE_GATE_R && dg > prev) {
                continue;
            }
            s.set("dprev", 9.0);
            if np::imod(s.gk("gate").i(), n) == 0 {
                let lap = s.gk("lap").i() + 1;
                s.set("lap", lap);
                let lt = (t - s.gk("t_lap").f()) / SIM_RATE;
                s.set("t_lap", t);
                let L = rc.gk("laps").setdefault(V::I(lap), V::new_dict());
                L.set(sn, lt);
                if L.len() == SHIPS.len() {
                    let win = p07_min_key(&L);
                    let sc = rc.gk("score");
                    sc.set(win.clone(), sc.gk(win.clone()).i() + 1);
                    let other = SHIPS.iter().find(|k| !win.str_eq(k)).unwrap();
                    let wi = SHIPS.iter().position(|k| win.str_eq(k)).expect("ValueError: not in tuple");
                    let lw = L.gk(win.clone()).f();
                    let lo = L.gk(*other).f();
                    p07_log(w, format!("RACE lap {}: {} ({}) {} s vs {} s -> wins by {} s | score ship0 {} - {} ship1",
                                       lap, win.pystr(), RACE_PILOTS().at(wi as i64).gk("name").pystr(), fmt(lw, ".1f"), fmt(lo, ".1f"),
                                       fmt(lo - lw, ".1f"), sc.gk("ship0").pystr(), sc.gk("ship1").pystr()));
                    rc.gk("laps").pop(V::I(lap));
                }
            }
            let g1 = s.gk("gate").i() + 1;
            s.set("gate", g1);
        }
        V::None
    }

    /// `def _race_accel(w, i, x, v):`  (reference line 6118)
    pub fn _race_accel(&mut self, w: &V, i: &V, x: &V, v: &V) -> V {
        let rc = w.gk("race");
        let vs = self.part(w, 0).vxyz();
        let (x3, v3) = (x.v3(), v.v3());
        if rc.gk("phase").str_eq("grid") {
            let gp = self._race_grid(w, i);
            let P = self._route(w, x, &gp).at(0).v3();
            let c = self._clip(&V::from(scale3(sub3(P, x3), K_POS)), &V::F(V_CLOSE)).v3();
            let gr = self.grav(w, x, &V::None).v3();
            let a = sub3(div3(sub3(add3(vs, c), v3), TAU_V), gr);
            return self._clip(&V::from(a), &V::F(A_SHIP));
        }
        let ii = i.i();
        let pl = RACE_PILOTS().at(ii);
        let s = rc.gk("ships").gk(SHIPS[ii as usize]);
        let gate = s.gk("gate").i();
        let g = self._race_gate(w, &V::I(gate)).v3();
        let gn = self._race_gate(w, &V::I(gate + 1)).v3();
        let aim = self._route(w, x, &V::from(g)).at(0).v3();
        let d = sub3(aim, x3);
        let dg = norm3(d);
        let mut dh = div3(d, pymax(dg, 1e-9));
        if dg < RACE_LEAD_D {
            let u = div3(sub3(gn, g), pymax(norm3(sub3(gn, g)), 1e-9));
            dh = add3(dh, scale3(scale3(u, pl.gk("lead").f()), 1.0 - dg / RACE_LEAD_D));
            dh = div3(dh, pymax(norm3(dh), 1e-9));
        }
        let vw = add3(vs, scale3(dh, pl.gk("v").f()));
        self._clip(&V::from(div3(sub3(vw, v3), RACE_TAU)), &V::F(A_SHIP))
    }
}
