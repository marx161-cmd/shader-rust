#![allow(unused_imports, unused_variables, unused_mut, unreachable_code)]
use crate::rb::{Api, Rb};
use crate::value::{V, V3};
use crate::consts::*;
use crate::np;
use crate::np::{add3, cross3, div3, dot3, norm3, scale3, sub3};
use crate::pyfmt;
use crate::{dict, list, tup};

// ------------------------------------------------------------------ private helpers (p08_ prefix)

/// kind(nm) on a &str (same rule as sim.py's kind)
fn p08_kind(nm: &str) -> &'static str {
    if nm == "star" { "star" } else if nm.starts_with("ship") { "ship" } else if nm.starts_with("nuke") { "nuke" } else { "moon" }
}
/// v is a str in opts
fn p08_in(v: &V, opts: &[&str]) -> bool {
    match v { V::S(s) => opts.iter().any(|o| **s == **o), _ => false }
}
/// w["log"].append(text)
fn p08_log(w: &V, s: String) { w.gk("log").push(V::from(s)); }
/// _clip(v, lim)
fn p08_clip(v: V3, lim: f64) -> V3 {
    let n = norm3(v);
    if n > lim { scale3(v, lim / n) } else { v }
}
/// (d or {}).get(k, dflt)
fn p08_og_or(d: &V, k: &str, dflt: V) -> V { if d.truthy() { d.get_or(k, dflt) } else { dflt } }
/// d[k] += x for a float book (int + float -> float like Python)
fn p08_addf(d: &V, k: &str, x: f64) {
    let cur = d.gk(k);
    d.set(k, V::F(cur.f() + x));
}
/// errs lookup
fn p08_err(errs: &[(V, f64, f64)], nm: &V) -> Option<(f64, f64)> {
    errs.iter().find(|e| &e.0 == nm).map(|e| (e.1, e.2))
}
fn p08_errk(errs: &[(V, f64, f64)], nm: &V) -> (f64, f64) {
    p08_err(errs, nm).unwrap_or_else(|| panic!("KeyError: {}", nm.repr()))
}
fn p08_dget(danger: &[(V, f64)], nm: &V) -> Option<f64> { danger.iter().find(|e| &e.0 == nm).map(|e| e.1) }
/// tm.update(target=T, mode=mode, [cls=cls,] dir=None, t0=t, J=0.0, dm=0.0, prevS={})
fn p08_job(tm: &V, target: &V, mode: &str, cls: Option<&str>, t: f64) {
    tm.set("target", target.clone());
    tm.set("mode", mode);
    if let Some(c) = cls { tm.set("cls", c); }
    tm.set("dir", V::None);
    tm.set("t0", t);
    tm.set("J", 0.0);
    tm.set("dm", 0.0);
    tm.set("prevS", V::new_dict());
}
/// w[k] += 1 keeping int / float
fn p08_inc(w: &V, k: &str, dflt: V) -> V {
    let cur = w.get_or(k, dflt);
    let n = match cur { V::I(i) => V::I(i + 1), V::B(b) => V::I(b as i64 + 1), o => V::F(o.f() + 1.0) };
    w.set(k, n.clone());
    n
}

impl Rb {
    /// the moon / star list of bodies(w) without allocating its arrays: (id, xyz, r, m) in sim order
    fn p08_bodies(&self, w: &V) -> Vec<(V, V3, f64, f64)> {
        let sim = w.gk("sim");
        let mut out = Vec::new();
        if sim.is_none() { return out; }
        let ids = w.gk("ids");
        let s = sim.sim_rc().borrow();
        for k in 0..s.n() {
            let nm = ids.at(k as i64);
            let kd = p08_kind(nm.as_str());
            if kd != "star" && kd != "moon" { continue; }
            let p = s.p(k);
            out.push((nm, p.xyz(), p.r, p.m));
        }
        out
    }
    /// _pp(w, nm) as a live particle view
    fn p08_pp(&self, w: &V, nm: &V) -> V { self.part(w, self.id_index(w, nm)) }

    /// `def ships_step(w, h, grabbed=()):`  (reference line 6141)
    /// The team, once per frame after the integrator: contacts, fuses, the job, flight, lasers, nukes.
    pub fn ships_step(&mut self, w: &V, h: &V, grabbed: &V) -> V {
        self.tr("ships_step", w);
        let simv = w.gk("sim");
        let hf = h.f();
        if simv.is_none() || hf <= 0.0 {
            return V::None;
        }
        let e0 = self.energy(w).f();
        let ids = w.gk("ids");
        let s_feed = V::s(FEED_SLOT);
        let s_c = V::s("C");
        let pair0 = V::s(PAIR[0]);
        let ship_v: [V; 2] = [V::s(SHIPS[0]), V::s(SHIPS[1])];
        let in_pair = |x: &V| p08_in(x, PAIR);
        // STELLAR WEATHER
        let f = w.g("flare");
        if f.is_some() && !f.g("applied").truthy() {
            let sx = self.part(w, 0).xyz();
            let fd = f.gk("dir").v3();
            let bl = self.p08_bodies(w);
            for (bn, c, r, _m) in bl.iter().skip(1) {
                let d = sub3(*c, sx);
                let dd = norm3(d);
                if dd <= 1e-9 {
                    continue;
                }
                let cang = dot3(div3(d, dd), fd);
                if cang >= FLARE_COS {
                    let J = FLARE_J * f.get_or("amp", 1.0).f() * (r / 0.085).powf(2.0);
                    self.light_push(w, bn, &V::from(scale3(fd, J)), &V::F(1.0), &V::F(1.0));
                    p08_log(w, format!("STAR FLARE: {} caught the CME (cos {}, J {})", bn.pystr(),
                                       pyfmt::fmt(cang, ".2f"), pyfmt::fmt(J, ".1e")));
                }
            }
            f.set("applied", true);
        }
        self._feed_retro_check(w);
        let rc = w.g("refill_catch");
        if rc.truthy() && !ids.contains(&rc) {
            w.set("refill_catch", V::None);
            p08_log(w, "REFILL: catch target gone".into());
        }
        // 1. contacts
        let contacts = w.gk("contacts");
        for (nm, oth) in contacts.items() {
            let other = oth.at(0);
            let pos = oth.at(1);
            if ids.contains(&nm) {
                if p08_kind(nm.as_str()) == "nuke" {
                    self.detonate(w, &nm, &pos, &V::from(format!("hit {}", other.pystr())));
                } else {
                    self.wreck(w, &nm, &other);
                }
            }
        }
        contacts.clear();
        // 2. nukes in flight: fuse
        let nukes = w.gk("nukes");
        for nm in nukes.keys() {
            let nk = nukes.gk(nm.clone());
            if !ids.contains(&nm) {
                nukes.pop(nm.clone());
                continue;
            }
            let x = self.p08_pp(w, &nm).xyz();
            let xv = V::from(x);
            let tg = nk.gk("target");
            if nk.g("deflect").truthy() {
                let go = nk.g("go");
                if go.is_some() && self.sim_t(w) > go.f() {
                    self.detonate(w, &nm, &xv, &V::s("DEFLECTOR, one frame after the shatter"));
                } else if go.is_none() && self.sim_t(w) - nk.gk("t0").f() > nk.gk("tmax").f() {
                    self.detonate(w, &nm, &xv, &V::s("timer: DEFLECTOR without a shatter"));
                }
                continue;
            }
            if ids.contains(&tg) {
                let pt = self.p08_pp(w, &tg).pt();
                let surf = norm3(sub3(x, pt.xyz())) - pt.r;
                if surf <= nk.get_or("fuse", FUSE).f() {
                    self.detonate(w, &nm, &xv, &V::from(format!("fuse at {} above {}", pyfmt::fmt(surf, ".3f"), tg.pystr())));
                    continue;
                }
                let prev = nk.gk("prev");
                if prev.is_some() && surf > prev.f() && prev.f() < nk.get_or("near", FUSE_NEAR).f() {
                    self.detonate(w, &nm, &xv, &V::from(format!("closest approach {} above {}",
                                                                pyfmt::fmt(prev.f(), ".3f"), tg.pystr())));
                    continue;
                }
                nk.set("prev", surf);
            }
            if self.sim_t(w) - nk.gk("t0").f() > NUKE_LIFE {
                self.detonate(w, &nm, &xv, &V::s("timer: MISS"));
            }
        }
        // 3. toy rule 2: replacements
        for (i, sn) in SHIPS.iter().enumerate() {
            let s = w.gk("ships").gk(*sn);
            if !ids.contains(&ship_v[i]) && s.gk("dead_until").is_some() && self.sim_t(w) >= s.gk("dead_until").f() {
                self._add_ship(&simv, &V::I(i as i64));
                ids.push(ship_v[i].clone());
                s.set("dead_until", V::None);
                p08_log(w, format!("NEW SHIP {sn} on the park orbit (toy rule 2)"));
            }
        }
        // 3a. STAR HERDING
        if self._herd_update(w).truthy() {
            if w.g("race").truthy() {
                self._race_off(w, &V::s("the star is drifting off"));
            }
            if w.g("mode").str_eq(MODE_ROSETTE) {
                self._rosette_step(w, h);
                for sv in ship_v.iter() {
                    self._herd_fire(w, sv, &V::F(2.0));
                }
            } else {
                self._herd_step(w, h);
            }
            let e = self.energy(w).f();
            p08_addf(w, "E_ext", e - e0);
            return V::None;
        }
        // 3a2. UPKEEP INSIDE MODES
        let upkeep = self._mode_upkeep(w).truthy();
        // 3b. MANUAL REFILL / ROSETTE
        {
            let m = w.g("mode");
            if (m.str_eq(MODE_FARM) || m.str_eq(MODE_ROSETTE) || p08_in(&m, TRACK_MODES)) && w.g("race").truthy() {
                self._race_off(w, &V::from(format!("mode {}", w.g("mode").pystr())));
            }
        }
        if w.g("mode").str_eq(MODE_FARM) {
            self._farm_step(w, h);
            let e = self.energy(w).f();
            p08_addf(w, "E_ext", e - e0);
            return V::None;
        }
        let rf_on = self._feed_retro_on(w).truthy() && !upkeep;
        let rf_c = rf_on && self._feed_retro_hold_c(w).truthy();
        if rf_on && !rf_c && w.g("farm").is_some() {
            self._farm_step(w, h);
            let e = self.energy(w).f();
            p08_addf(w, "E_ext", e - e0);
            return V::None;
        }
        let rf_team = rf_on && !rf_c && ids.contains(&s_feed);
        let refill_c = p08_in(&w.g("mode"), DUAL_KINDS) && w.g("star").og("phase").str_eq("refill");
        if refill_c && !upkeep && w.g("farm").og("slot").str_eq("C") {
            self._farm_step(w, h);
            let e = self.energy(w).f();
            p08_addf(w, "E_ext", e - e0);
            return V::None;
        }
        if w.g("mode").str_eq(MODE_ROSETTE) && !upkeep {
            self._rosette_step(w, h);
            let e = self.energy(w).f();
            p08_addf(w, "E_ext", e - e0);
            return V::None;
        }
        let mut ff_team = false;
        if w.g("mode").str_eq(MODE_FREE) && !upkeep && FREE_FEED {
            self._feed_free_update(w);
            let fdf = w.g("feed");
            if fdf.og("free").truthy() && w.g("farm").is_some() {
                self._farm_step(w, h);
                let e = self.energy(w).f();
                p08_addf(w, "E_ext", e - e0);
                return V::None;
            }
            ff_team = fdf.og("free").truthy() && ids.contains(&s_feed);
        }
        if p08_in(&w.g("mode"), TRACK_MODES) && !upkeep && !ff_team {
            self._form_step(w, h);
            let e = self.energy(w).f();
            p08_addf(w, "E_ext", e - e0);
            return V::None;
        }
        // 4. the job
        let tm = w.gk("team");
        let demo_open = self.sim_t(w) >= w.get_or("demo_ok_t", DEMO_COOL).f()
            && w.get_or("ring_frac", 1.0).f() < DEMO_ROOM;
        let imp = w.g("feed").og("imp");
        let xs0 = self.part(w, 0).xyz();
        // bodies(w) is pure and nothing moves between its three calls in sim.py: one scan serves all three
        let bl = self.p08_bodies(w);
        let far: Vec<bool> = bl.iter().map(|b| norm3(sub3(b.1, xs0)) > R_EXIT).collect();
        let mass0 = w.gk("mass0");
        let mut moons: Vec<V> = Vec::new();
        for (j, b) in bl.iter().enumerate().skip(1) {
            let nm = &b.0;
            let is_far = far[j];                         // `b[0] not in far` (the names in bodies are unique)
            if !grabbed.contains(nm) && !is_far && p08_kind(nm.as_str()) == "moon"
                && (b.3 >= MIN_MASS * mass0.get_or(nm.clone(), b.3).f() || !demo_open || *nm == imp
                    || (nm.str_eq(FEED_SLOT) && self._scoop_busy(w).truthy())) {
                moons.push(nm.clone());
            }
        }
        if ff_team {
            moons.retain(|nm| nm.str_eq(FEED_SLOT));
        }
        let mut errs: Vec<(V, f64, f64)> = Vec::with_capacity(moons.len());
        for nm in moons.iter() {
            let p = self.p08_pp(w, nm);
            let pt = p.pt();
            let xv = V::from(pt.xyz());
            let vv = V::from(pt.vxyz());
            let ta = self.target_a(w, nm);
            let oe = self.orbit_err(w, &xv, &vv, &V::F(pt.m), &ta).f();
            let se = self.size_err(w, nm).f();
            errs.push((nm.clone(), oe, se));
        }
        let mut small: Vec<V> = Vec::new();
        for b in bl.iter().skip(1) {
            let nm = &b.0;
            if grabbed.contains(nm) { continue; }
            let lim = if nm.str_eq("C") { self._c_min_mass(w).f() } else { MIN_MASS };
            if b.3 < lim * mass0.get_or(nm.clone(), b.3).f() && demo_open && *nm != imp
                && !(nm.str_eq(FEED_SLOT) && self._scoop_busy(w).truthy()) {
                small.push(nm.clone());
            }
        }
        let fdd = w.g("feed");
        if fdd.og("style").str_eq("demolish") && fdd.og("phase").str_eq("break") && ids.contains(&s_feed)
            && !grabbed.contains(&s_feed) && !small.contains(&s_feed) {
            small.insert(0, s_feed.clone());
        }
        // priorities: DANGER > orbit off
        let mut danger: Vec<(V, f64)> = Vec::new();
        let fdv = w.g("feed");
        for nm in moons.iter() {
            let q = self.peri(w, nm).f();
            if *nm == fdv.og("imp") && p08_in(&fdv.og("sub"), &["guide", "brake", "plunge", "oberth"])
                && q > ROCHE_R + 0.02 {
                continue;
            }
            if q < DANGER_Q {
                danger.push((nm.clone(), q));
            }
        }
        let has_danger = !danger.is_empty();
        let in_danger = |nm: &V| danger.iter().any(|e| &e.0 == nm);

        let ps = self.pair_state(w);
        let coast = w.get_or("coast", false).truthy();
        let lo = w.get_or("mode_c_lo", PAIR_C_LO).f();
        let hi = w.get_or("mode_c_hi", PAIR_C_HI).f();
        let (ps0, ps1) = if ps.is_some() { (ps.at(0).f(), ps.at(1).f()) } else { (0.0, 0.0) };
        let r60 = np::radians(60.0);
        let pair_off = ps.is_some() && !coast && ps1 > r60 && !(lo <= ps0 && ps0 <= hi)
            && self.pair_entry(w).is_none();
        let pair_far = ps.is_none() || ps1 > r60;
        let pair_off_start = pair_off && !(lo - PAIR_HYST <= ps0 && ps0 <= hi + PAIR_HYST);

        let needs_fix = |nm: &V, errs: &[(V, f64, f64)], danger: &[(V, f64)]| -> bool {
            let nd = danger.iter().any(|e| &e.0 == nm);
            if coast && p08_in(nm, PAIR) && !nd {
                return false;
            }
            let e = p08_errk(errs, nm);
            let size_bad = e.1 > 3.0 * SIZE_TOL && (!p08_in(nm, PAIR) || pair_far);
            nd || e.0 > 2.0 * D_SHAPE || size_bad || (pair_off_start && nm.str_eq(PAIR[0]))
        };

        let mut star_mode = p08_in(&w.g("mode"), STAR_KINDS) && !upkeep && !rf_team && !refill_c;
        if star_mode && p08_in(&w.g("mode"), DUAL_KINDS) && w.g("star").og("stage").str_eq("keep")
            && (pair_off_start || (tm.g("target") == pair0 && tm.g("mode").str_eq("fix") && pair_off)) {
            star_mode = false;
            if tm.g("mode").str_eq("star") {
                tm.upd(&[("target", V::None), ("mode", V::None), ("cls", V::None)]);
            }
        }
        if star_mode && self._danger_moons(w).truthy() {
            star_mode = false;
        }
        let star_phase = p08_og_or(&w.g("star"), "phase", V::s(""));
        if star_mode {
            let smn = p08_og_or(&w.g("star"), "moon", V::s("C"));
            let ph_ok = p08_in(&star_phase, &["brake", "boost", "catch", "hold", "circ", "coast"])
                || (star_phase.str_eq("plunge") && w.g("star").og("H").truthy());
            let want = if ph_ok && ids.contains(&smn) { smn } else { V::None };
            let wt = want.truthy();
            tm.set("target", want);
            tm.set("mode", if wt { V::s("star") } else { V::None });
        }
        if refill_c && w.g("refill_catch").str_eq("C") && !tm.g("target").str_eq("C") && !in_danger(&s_c)
            && !grabbed.contains(&s_c) {
            p08_job(&tm, &s_c, "fix", Some("shape"), self.sim_t(w));
        }
        if rf_team && w.g("refill_catch").str_eq(FEED_SLOT) && !tm.g("target").str_eq(FEED_SLOT) && !has_danger
            && !grabbed.contains(&s_feed) {
            p08_job(&tm, &s_feed, "fix", Some("shape"), self.sim_t(w));
        }
        if rf_team && w.g("feed").og("phase").str_eq("drop") && !tm.g("target").str_eq(FEED_SLOT) && !has_danger
            && !grabbed.contains(&s_feed) {
            p08_job(&tm, &s_feed, "fix", Some("shape"), self.sim_t(w));
        }
        // RING FEED
        let mut feeding = false;
        if !star_mode && w.get_or("mode", MODE_NORMAL).str_eq(MODE_NORMAL) {
            let fi = self._feed_update(w);
            if fi.is_some() && !has_danger && !grabbed.contains(&fi) {
                feeding = true;
                if tm.gk("target") != fi || !tm.g("mode").str_eq("feed") {
                    p08_job(&tm, &fi, "feed", Some("feed"), self.sim_t(w));
                }
            } else if tm.g("mode").str_eq("feed") {
                tm.upd(&[("target", V::None), ("mode", V::None)]);
            }
        }
        let mut T = tm.gk("target");
        let mut demo = tm.g("mode").str_eq("demolish");
        if coast && in_pair(&T) && !demo {
            p08_log(w, format!("MODE coast: team holds fire on {}", T.pystr()));
            T = V::None;
            tm.set("target", V::None);
            tm.set("mode", V::None);
        }
        let in_errs = |nm: &V, errs: &[(V, f64, f64)]| errs.iter().any(|e| &e.0 == nm);
        if T.is_some() && demo && !small.contains(&T) {
            if !ids.contains(&T) {
                p08_log(w, format!("TEAM: {} is gone -- its lane is free for a new moon", T.pystr()));
            } else {
                p08_log(w, format!("TEAM drops the demolition of {} ({})", T.pystr(),
                                   if grabbed.contains(&T) { "in your hand" } else { "no longer small" }));
            }
            T = V::None;
            tm.set("target", V::None);
            tm.set("mode", V::None);
        } else if T.is_some() && !demo && !in_errs(&T, &errs) {
            let why = if grabbed.contains(&T) { "in your hand".to_string() } else if !ids.contains(&T) { "gone".to_string() } else {
                format!("down to {} % of its mass: it will be demolished", pyfmt::fmt(MIN_MASS * 100.0, ".0f"))
            };
            p08_log(w, format!("TEAM drops {} ({})", T.pystr(), why));
            T = V::None;
            tm.set("target", V::None);
        }
        if T.is_some() && !demo && !star_mode {
            if in_danger(&T) {
                tm.set("cls", "danger");
            } else if tm.g("cls").str_eq("danger") {
                tm.set("cls", "shape");
            }
            if danger.iter().any(|e| e.0 != T) && !in_danger(&T) {
                let mut best: Option<(&V, f64)> = None;
                for (n, q) in danger.iter() {
                    if *n == T { continue; }
                    if best.map(|b| *q < b.1).unwrap_or(true) { best = Some((n, *q)); }
                }
                p08_log(w, format!("TEAM leaves {}: {} is heading for the star", T.pystr(), best.unwrap().0.pystr()));
                T = V::None;
                tm.set("target", V::None);
            }
        }
        if fdd.og("style").str_eq("demolish") && fdd.og("phase").str_eq("break") && ids.contains(&s_feed)
            && !grabbed.contains(&s_feed) && !has_danger && !star_mode
            && !(T.str_eq(FEED_SLOT) && tm.g("mode").str_eq("demolish")) {
            if T.is_some() {
                p08_log(w, format!("TEAM leaves {} for the feed moon", T.pystr()));
            }
            T = V::None;
        }
        if T.is_none() && !small.is_empty() && !star_mode {
            T = small[0].clone();
            p08_job(&tm, &T, "demolish", None, self.sim_t(w));
            if T.str_eq(FEED_SLOT) {
                p08_log(w, format!("TEAM: blasting the feed moon {} apart on the outer ring", T.pystr()));
            } else {
                let m = self.p08_pp(w, &T).pt().m;
                let m0 = mass0.get_or(T.clone(), 1.0).f();
                p08_log(w, format!("TEAM: {} is down to {} % -- blasting it apart for the ring (its lane then waits for a new moon)",
                                   T.pystr(), pyfmt::fmt(m / m0 * 100.0, ".0f")));
            }
        }
        demo = tm.g("mode").str_eq("demolish") && T.is_some();
        if T.is_some() && tm.g("mode").str_eq("trim") {
            let mt = self.mass_target(&T);
            let mtf = if mt.truthy() { mt.f() } else { 0.0 };
            if self.p08_pp(w, &T).pt().m <= self.TRIM_LO * mtf {
                let m = self.p08_pp(w, &T).pt().m;
                let mt2 = self.mass_target(&T).f();
                p08_log(w, format!("TEAM done: {} trimmed to {} % of its design mass after {} sim units", T.pystr(),
                                   pyfmt::fmt(m / mt2 * 100.0, ".0f"),
                                   pyfmt::fmt(self.sim_t(w) - tm.gk("t0").f(), ".1f")));
                T = V::None;
                tm.set("target", V::None);
            }
        }
        if T.is_some() && tm.g("mode").str_eq("trim") {
            let mT = self.p08_pp(w, &T).pt().m;
            let tb = tm.get_or("trim_best", tup![1e9, 0.0]);
            let key = tup![T.clone(), tm.gk("t0")];
            if mT < tb.at(0).f() * 0.98 || tm.g("trim_best_for") != key {
                tm.set("trim_best", tup![mT, self.sim_t(w)]);
                tm.set("trim_best_for", key);
            }
        }
        if T.is_some() && tm.g("mode").str_eq("trim") {
            let et = p08_err(&errs, &T);
            let orbit_bad = et.map(|e| e.0 > TRIM_ORBIT_MAX).unwrap_or(false);
            if self.sim_t(w) - tm.gk("trim_best").at(1).f() > TRIM_TIMEOUT
                || (orbit_bad && w.get_or("mode", MODE_NORMAL).str_eq(MODE_NORMAL)) {
                let why = if orbit_bad {
                    format!("its orbit is off by {} -- that comes first", pyfmt::fmt(et.unwrap().0, ".3f"))
                } else {
                    format!("no progress for {} sim units", pyfmt::fmt(TRIM_TIMEOUT, ".0f"))
                };
                p08_log(w, format!("TEAM drops the trim of {}: {}", T.pystr(), why));
                let tdt = w.setdefault("trim_drop_t", V::new_dict());
                tdt.set(T.clone(), self.sim_t(w));
                T = V::None;
                tm.set("target", V::None);
                tm.set("mode", V::None);
            }
        }
        if T.is_some() && !demo && !tm.g("mode").str_eq("trim") && !star_mode && !feeding && !in_danger(&T) {
            let e = p08_errk(&errs, &T);
            if e.0 < D_SHAPE && e.1 < SIZE_TOL && !(pair_off && T.str_eq(PAIR[0])) {
                let mm = self.p08_pp(w, &T).pt().m;
                let Jt = tm.gk("J").f();
                let dmt = tm.gk("dm").f();
                p08_log(w, format!("TEAM done: {}'s orbit is back after {} sim units (pushed {} of speed, {} lost {} % of its mass)",
                                   T.pystr(), pyfmt::fmt(self.sim_t(w) - tm.gk("t0").f(), ".1f"),
                                   pyfmt::fmt(Jt / mm, ".3f"), T.pystr(), pyfmt::fmt(dmt / (mm + dmt) * 100.0, ".1f")));
                if T == w.g("refill_catch") {
                    w.set("refill_catch", V::None);
                    p08_log(w, "REFILL: catch complete".into());
                }
                T = V::None;
                tm.set("target", V::None);
            }
        }
        // PAIR GATE
        let busy = self.pair_busy(w).truthy();
        if T.is_some() && in_pair(&T) && busy && p08_in(&tm.g("mode"), &["fix", "trim"]) && !tm.g("cls").str_eq("danger")
            && !star_mode && !self.pair_exempt(w, &T).truthy() {
            let th = self.pair_state(w).at(1).f();
            p08_log(w, format!("TEAM pauses the {} of {}: the pair is inside its swap window ({} deg apart)",
                               tm.gk("mode").pystr(), T.pystr(), pyfmt::fmt(np::degrees(th), ".0f")));
            T = V::None;
            tm.set("target", V::None);
            tm.set("mode", V::None);
        }
        // RL BRAIN
        let mut hold = false;
        let bj = w.g("brain_job");
        if bj.is_some() && !star_mode && !feeding && !has_danger && !demo
            && w.get_or("mode", MODE_NORMAL).str_eq(MODE_NORMAL) {
            let jk = bj.at(0);
            let jn = bj.at(1);
            if jk.str_eq("hold") {
                hold = true;
                if T.is_some() && p08_in(&tm.g("mode"), &["fix", "trim"]) {
                    T = V::None;
                    tm.set("target", V::None);
                    tm.set("mode", V::None);
                }
            } else if in_errs(&jn, &errs) && (T != jn || tm.g("mode") != jk) {
                let mtv = self.mass_target(&jn);
                let mt = if mtv.truthy() { mtv.f() } else { 0.0 };
                let useful = if jk.str_eq("fix") {
                    let e = p08_errk(&errs, &jn);
                    e.0 > D_SHAPE || e.1 > SIZE_TOL
                } else {
                    self.p08_pp(w, &jn).pt().m > self.TRIM_LO * mt
                };
                if useful && !(busy && in_pair(&jn)) {
                    T = jn.clone();
                    let jks = jk.st();
                    p08_job(&tm, &T, &*jks, Some(if jk.str_eq("fix") { "shape" } else { "trim" }), self.sim_t(w));
                }
            }
        }
        if T.is_none() && !errs.is_empty() && !star_mode && !feeding && !hold && !has_danger && !busy
            && w.get_or("mode", MODE_NORMAL).str_eq(MODE_NORMAL) && {
                let o = self.pair_over_budget(w);
                in_errs(&o, &errs)
            } && {
                let o = self.pair_over_budget(w);
                p08_errk(&errs, &o).0 <= TRIM_ORBIT_MAX
            } && {
                let o = self.pair_over_budget(w);
                let tdt = w.get_or("trim_drop_t", V::new_dict());
                self.sim_t(w) - tdt.get_or(o, -1e9).f() > TRIM_RETRY
            } {
            T = self.pair_over_budget(w);
            p08_job(&tm, &T, "trim", Some("trim"), self.sim_t(w));
            let ma = self.p08_pp(w, &pair0).pt().m;
            let mb = self.p08_pp(w, &V::s(PAIR[1])).pt().m;
            p08_log(w, format!("TEAM trims {} first: the pair weighs {}e-4 (budget {}e-4) -- down to {} % of its design",
                               T.pystr(), pyfmt::fmt((ma + mb) * 1e4, ".2f"), pyfmt::fmt(PAIR_BUDGET * 1e4, ".1f"),
                               pyfmt::fmt(self.TRIM_LO * 100.0, ".0f")));
        }
        if T.is_none() && !errs.is_empty() && !star_mode && !hold {
            let mut best: Option<V> = None;
            let mut cls = "";
            if has_danger {
                let mut b: Option<(&V, f64)> = None;
                for (n, q) in danger.iter() {
                    if b.map(|x| *q < x.1).unwrap_or(true) { b = Some((n, *q)); }
                }
                best = Some(b.unwrap().0.clone());
                cls = "danger";
            } else {
                let mut sh: Vec<V> = Vec::new();
                for e in errs.iter() {
                    let n = &e.0;
                    if needs_fix(n, &errs, &danger) && !(busy && in_pair(n) && !self.pair_exempt(w, n).truthy()) {
                        sh.push(n.clone());
                    }
                }
                if !sh.is_empty() {
                    let mut b: Option<(V, f64)> = None;
                    for n in sh.iter() {
                        let e = p08_errk(&errs, n);
                        let bonus = if in_pair(n) && self.pair_exempt(w, n).truthy() { 0.2 } else { 0.0 };
                        let k = e.0 + e.1 + bonus;
                        if b.as_ref().map(|x| k > x.1).unwrap_or(true) { b = Some((n.clone(), k)); }
                    }
                    best = Some(b.unwrap().0);
                    cls = "shape";
                }
            }
            if let Some(bn) = best {
                T = bn;
                p08_job(&tm, &T, "fix", Some(cls), self.sim_t(w));
                let e = p08_errk(&errs, &T);
                let dip = if cls == "danger" {
                    format!(": its orbit dips to {} from the star", pyfmt::fmt(p08_dget(&danger, &T).unwrap(), ".2f"))
                } else { String::new() };
                p08_log(w, format!("TEAM takes {} ({}{}): orbit off by {} (speed units), size {} % off its target",
                                   T.pystr(), cls, dip, pyfmt::fmt(e.0, ".3f"), pyfmt::fmt(e.1 * 100.0, ".2f")));
            }
        }
        // TRIM
        if T.is_none() && !errs.is_empty() && !star_mode && !feeding && !hold
            && w.get_or("mode", MODE_NORMAL).str_eq(MODE_NORMAL) {
            let mut fat: Vec<V> = Vec::new();
            for e in errs.iter() {
                let n = &e.0;
                let mt = self.mass_target(n);
                if mt.truthy() && self.p08_pp(w, n).pt().m > self.TRIM_HI * self.mass_target(n).f()
                    && !(busy && in_pair(n)) {
                    fat.push(n.clone());
                }
            }
            let over = if busy { V::None } else { self.pair_over_budget(w) };
            if over.is_some() && in_errs(&over, &errs) {
                fat = vec![over.clone()];
            }
            if !fat.is_empty() {
                let mut b: Option<(V, f64)> = None;
                for n in fat.iter() {
                    let k = self.p08_pp(w, n).pt().m / self.mass_target(n).f();
                    if b.as_ref().map(|x| k > x.1).unwrap_or(true) { b = Some((n.clone(), k)); }
                }
                T = b.unwrap().0;
                p08_job(&tm, &T, "trim", Some("trim"), self.sim_t(w));
                let m = self.p08_pp(w, &T).pt().m;
                let mt = self.mass_target(&T).f();
                p08_log(w, format!("TEAM trims {}: {} % of its design mass -- lasers from both sides down to {} %",
                                   T.pystr(), pyfmt::fmt(m / mt * 100.0, ".0f"), pyfmt::fmt(self.TRIM_LO * 100.0, ".0f")));
            }
        }
        let trim = tm.g("mode").str_eq("trim") && T.is_some();
        let burn_shr = if trim { self._burn_trim(w, &T) } else { V::None };
        // IDLE RACE
        let all_ships = |ids: &V| ship_v.iter().all(|s| ids.contains(s));
        if T.is_none() && !star_mode && !hold && w.get_or("mode", MODE_NORMAL).str_eq(MODE_NORMAL) && all_ships(&ids) {
            self._race_update(w);
        } else if w.g("race").truthy() {
            let why = if T.is_some() { format!("the team is needed for {}", T.pystr()) }
                      else if !all_ships(&ids) { "a ship is down".to_string() }
                      else { format!("mode {}", w.g("mode").pystr()) };
            self._race_off(w, &V::from(why));
        }
        // 5. what to push now, and the stations for it
        let mut stations: [Option<(V3, V3, V3)>; 2] = [None, None];
        let mut need: V3 = [0.0, 0.0, 0.0];
        let mut gate = V::s("now");
        let mut nxt: Option<V3> = None;
        if demo && T.str_eq(FEED_SLOT) && fdd.og("style").str_eq("demolish") && fdd.og("phase").str_eq("break") {
            nxt = Some(self._feed_blast_dir(w, &fdd, &T).v3());
        } else if demo {
            let vrel = self._rel(w, &T).at(1).v3();
            nxt = Some(div3(vrel, np::pymax(norm3(vrel), 1e-9)));
        } else if trim {
            nxt = Some(self._rel(w, &T).at(0).v3());
        } else if T.is_some() {
            let tn = self.team_need(w, &T);
            need = tn.at(0).v3();
            nxt = Some(tn.at(1).v3());
            gate = tn.at(2);
        }
        let gate_eff = gate.str_eq("eff");
        if T.is_some() {
            let nx = nxt.expect("nxt");
            let nn = norm3(nx);
            if nn > 1e-9 {
                let dh = div3(nx, nn);
                let al = 1.0 - (-hf / (if gate_eff { 0.3 } else { 0.05 })).exp();
                let cur = tm.gk("dir");
                let nd = if cur.is_none() { dh } else { add3(scale3(cur.v3(), 1.0 - al), scale3(dh, al)) };
                let nd = div3(nd, np::pymax(norm3(nd), 1e-12));
                tm.set("dir", V::from(nd));
            }
        }
        if T.is_some() && tm.gk("dir").is_some() {
            let d = tm.gk("dir").v3();
            let mut u = cross3(d, [0.0, 0.0, 1.0]);
            if norm3(u) < 0.2 {
                u = cross3(d, [1.0, 0.0, 0.0]);
            }
            u = div3(u, norm3(u));
            let up = cross3(u, d);
            let pT = self.p08_pp(w, &T).pt();
            let (xT, vT) = (pT.xyz(), pT.vxyz());
            let aT = self.grav(w, &V::from(xT), &T).v3();
            let prevS = tm.setdefault("prevS", V::new_dict());
            let (ca, sa) = (TEAM_ANG.cos(), TEAM_ANG.sin());
            for i in 0..SHIPS.len() {
                let sn = &ship_v[i];
                let di = add3(scale3(d, ca), scale3(scale3(up, sa), if i == 0 { 1.0 } else { -1.0 }));
                let rel = if trim {
                    let phis = if burn_shr.is_some() { self._c_trim_phis(w) } else { V::None };
                    self._trim_param(w, &T, &V::I(i as i64), &phis).at(0).v3()
                } else {
                    scale3(di, -D_STAND)
                };
                let vrel = if prevS.has(sn.clone()) && hf > 0.0 {
                    div3(sub3(rel, prevS.gk(sn.clone()).v3()), hf)
                } else { [0.0, 0.0, 0.0] };
                prevS.set(sn.clone(), V::from(rel));
                stations[i] = Some((add3(xT, rel), add3(vT, p08_clip(vrel, V_CLOSE)), aT));
            }
        }
        let mut needn = norm3(need);
        let dnow = div3(need, np::pymax(needn, 1e-12));
        let (mut effok, mut nukeok) = (true, true);
        if T.is_some() && gate_eff && needn > 0.0 && !tm.g("cls").str_eq("danger") {
            let pe = self.push_eff(w, &T);
            let (en, emx) = (pe.at(0).f(), pe.at(1).f());
            effok = en >= EFF_MIN * emx;
            nukeok = en >= EFF_NUKE * emx;
        }
        // 6. each ship: fly, fire
        let nukes = w.gk("nukes");
        let mut nuke_out = if T.is_some() { nukes.values().iter().any(|nk| nk.gk("target") == T) } else { true };
        let trim_fire = trim && (0..SHIPS.len()).all(|i| {
            ids.contains(&ship_v[i]) && {
                let st = stations[i].expect("KeyError: station").0;
                norm3(sub3(self.p08_pp(w, &ship_v[i]).xyz(), st)) < 2.0 * FIRE_TOL
            }
        });
        let need_v = V::from(need);
        let ships = w.gk("ships");
        for (si, snm) in SHIPS.iter().enumerate() {
            let sn = &ship_v[si];
            let s = ships.gk(sn.clone());
            if !ids.contains(sn) {
                continue;
            }
            let p = self.p08_pp(w, sn);
            let pp = p.pt();
            let (x, v) = (pp.xyz(), pp.vxyz());
            let (xv, vv) = (V::from(x), V::from(v));
            let mut pact = V::None;
            let mut pR = V::None;
            let mut a: V3;
            let mut a_v: Option<V> = None;
            if let Some((S, vS, aS)) = stations[si] {
                a = self._spring_accel(w, &xv, &vv, &V::from(S), &V::from(vS), &V::from(aS), &T).v3();
                if self._PILOT.is_some() {
                    let ob = self.pilot_obs(w, sn, &xv, &vv, &V::from(S), &V::from(vS), &V::from(aS), &T, &need_v,
                                            &gate, &V::from(a));
                    pR = ob.at(1);
                    pact = self.pilot_act(&ob.at(0));
                    a = p08_clip(add3(a, pact.gk("a").v3()), A_SHIP);
                }
                let ts = s.get_or("thrust_sum", 0.0).f();
                s.set("thrust_sum", ts + norm3(a) * hf);
            } else if w.g("race").truthy() {
                a = self._race_accel(w, &V::I(si as i64), &xv, &vv).v3();
            } else {
                let wv = self.wanted_vel(w, &xv, &V::F(R_PARK + R_PARK_STEP * si as f64), &V::F(pp.m)).v3();
                let dvp = sub3(wv, v);
                a = if norm3(dvp) > PARK_DEAD { p08_clip(div3(dvp, TAU_V), A_SHIP) } else { [0.0, 0.0, 0.0] };
            }
            let av = self._avoid(w, &xv, &vv).v3();
            a = p08_clip(add3(a, av), A_SHIP);
            let fg = self._fall_guard(w, &xv, &vv);
            if fg.is_some() {
                a = fg.v3();
                a_v = Some(fg);
            }
            p.pmut(|q| {
                q.vx += a[0] * hf;
                q.vy += a[1] * hf;
                q.vz += a[2] * hf;
            });
            s.set("a", a_v.unwrap_or_else(|| V::from(a)));
            // the laser
            let mut fire = false;
            if T.is_some() && stations[si].is_some() {
                let st0 = stations[si].unwrap().0;
                let pT = self.p08_pp(w, &T);
                let xT = pT.xyz();
                let off = norm3(sub3(x, st0));
                let ph = self._plume_hit(w, &T, &xv);
                let hitp_v = ph.at(0);
                let pn_ = ph.at(1);
                let mut hitp = hitp_v.v3();
                let fvec: V3;
                if trim && burn_shr.is_some() && w.g("star").og("stage").str_eq("keep") {
                    let mut rT = sub3(xT, self.part(w, 0).xyz());
                    let n_c = self._plane_n(w, &s_c);
                    if n_c.is_none() {
                        rT[2] = 0.0;
                    } else {
                        let nc = n_c.v3();
                        rT = sub3(rT, scale3(nc, dot3(rT, nc)));
                    }
                    hitp = sub3(xT, div3(scale3(rT, DUAL_KEEP_AIM * pT.pt().r), np::pymax(norm3(rT), 1e-9)));
                    fvec = sub3(hitp, x);
                } else if trim {
                    fvec = sub3(hitp, x);
                } else {
                    fvec = sub3(xT, x);
                }
                let fnn = norm3(fvec);
                let fh = div3(fvec, np::pymax(fnn, 1e-9));
                if trim {
                    if trim_fire {
                        let rr = pT.pt().r;
                        let oc = sub3(x, xT);
                        let bq = dot3(oc, fh);
                        let disc = bq * bq - dot3(oc, oc) + rr * rr;
                        let jet: V3;
                        if disc > 0.0 {
                            hitp = add3(x, scale3(fh, -bq - disc.sqrt()));
                            let hx = sub3(hitp, xT);
                            jet = div3(hx, np::pymax(norm3(hx), 1e-9));
                        } else {
                            jet = [-fh[0], -fh[1], -fh[2]];
                        }
                        let s0 = if burn_shr.is_none() { TRIM_P().gk("share").f() } else { burn_shr.f() };
                        let shr = if si == 0 { s0 } else { 1.0 - s0 };
                        let bp = if T.str_eq("C") && p08_in(&w.g("mode"), DUAL_KINDS)
                            && w.g("star").og("stage").str_eq("burn") { DUAL_BURN_POWER } else { 1.0 };
                        let lp = self.laser_push(w, &T, &V::from(scale3(fh, 2.0 * shr * F_LASER * hf * bp)), &V::F(1.0),
                                                 &V::F(TRIM_RECOIL), &V::F(-1.0), &V::from(jet), &V::F(TRIM_CONE));
                        let (Jm, dm) = (lp.at(0).f(), lp.at(1).f());
                        p08_addf(&tm, "J", Jm);
                        p08_addf(&tm, "dm", dm);
                        let beam = if disc > 0.0 { hitp } else { sub3(xT, scale3(fh, pT.pt().r)) };
                        s.set("laser", true);
                        s.set("beam", V::from(beam));
                        s.set("pw", 1.0);
                    } else {
                        s.set("laser", false);
                        s.set("beam", V::None);
                    }
                    continue;
                }
                if demo {
                    if !nuke_out && tm.get_or("reload", 0.0).f() <= self.sim_t(w) && off < 2.0 * FIRE_TOL
                        && !self._star_blocks(w, &xv, &V::from(xT)).truthy() {
                        let vT = pT.vxyz();
                        let tf = fnn / NUKE_V;
                        let mut aim = sub3(add3(xT, scale3(sub3(vT, v), tf)), x);
                        aim = div3(aim, np::pymax(norm3(aim), 1e-9));
                        let nn_ = p08_inc(w, "n_nuke", V::I(0));
                        let nm = format!("nuke{}", nn_.pystr());
                        let vn = add3(v, scale3(aim, NUKE_V));
                        let xn = add3(x, scale3(scale3(aim, 2.0), SHIP_R + NUKE_R));
                        self.sim_add(w, NUKE_M, NUKE_R, xn, vn);
                        ids.push(V::from(nm.as_str()));
                        let over = if T.str_eq(FEED_SLOT) { FEED_DEMO_OVER } else { DEMO_OVER };
                        let mT = pT.pt().m;
                        let jfull = over * Q_STAR * 2.0 * mT / (V_EJ * DEMO_FRAC);
                        let nkd = dict! {"target" => T.clone(), "Jfull" => jfull, "t0" => self.sim_t(w), "prev" => V::None,
                                         "fuse" => 0.0, "near" => 0.03};
                        nukes.set(nm.as_str(), nkd.clone());
                        if T.str_eq(FEED_SLOT) {
                            nkd.set("Jset", FEED_DEMO_E * Q_STAR * 2.0 * pT.pt().m / V_EJ);
                            let o2: Vec<&V> = ship_v.iter().filter(|o| *o != sn && ids.contains(o)).collect();
                            if DEFLECT && !o2.is_empty() {
                                let p2 = self.p08_pp(w, o2[0]).pt();
                                let (x2, v2) = (p2.xyz(), p2.vxyz());
                                let ahead = add3(add3(xT, scale3(vT, tf)),
                                                 scale3(aim, pT.pt().r * (1.0 + DEFLECT_AHEAD) + FUSE));
                                let vd = div3(sub3(ahead, x2), np::pymax(tf, 1e-3));
                                if norm3(sub3(vd, v2)) <= 2.0 * NUKE_V {
                                    let dn_ = p08_inc(w, "n_nuke", V::I(0));
                                    let dnm = format!("nuke{}", dn_.pystr());
                                    let dv2 = sub3(vd, v2);
                                    let ud = div3(dv2, np::pymax(norm3(dv2), 1e-9));
                                    let xd = add3(x2, scale3(scale3(ud, 2.0), SHIP_R + NUKE_R));
                                    self.sim_add(w, NUKE_M, NUKE_R, xd, vd);
                                    ids.push(V::from(dnm.as_str()));
                                    let jf = DEFLECT_J * nukes.gk(nm.as_str()).gk("Jfull").f();
                                    nukes.set(dnm.as_str(), dict! {"target" => T.clone(), "Jfull" => jf, "t0" => self.sim_t(w),
                                        "prev" => V::None, "deflect" => true, "go" => V::None, "tmax" => tf + 1.0});
                                    p08_log(w, format!("NUKE {} (DEFLECTOR) launched by {} at the point ahead of {} (arrives with {} in {} su)",
                                                       dnm, o2[0].pystr(), T.pystr(), nm, pyfmt::fmt(tf, ".2f")));
                                } else {
                                    p08_log(w, format!("DEFLECTOR skipped: {} cannot reach the point ahead of {} in time",
                                                       o2[0].pystr(), T.pystr()));
                                }
                            }
                        }
                        tm.set("reload", self.sim_t(w) + NUKE_RELOAD);
                        nuke_out = true;
                        p08_log(w, format!("NUKE {} (demolition, sized to just break it) launched by {} at {}", nm, snm, T.pystr()));
                    }
                    if s.gk("laser").truthy() {
                        p08_log(w, format!("LASER {snm} off"));
                    }
                    s.set("laser", false);
                    s.set("beam", V::None);
                    continue;
                }
                let fd_now = dot3(fh, dnow);
                let aim_ok = needn > 0.0 && fd_now > (if gate_eff { FIRE_COS } else { FIRE_COS_NOW })
                    && !self._star_blocks(w, &xv, &V::from(xT)).truthy();
                let fdn = w.g("feed");
                let ob = feeding && fdn.og("sub").str_eq("oberth") && T == fdn.og("imp");
                let mut nuke_due = needn > self.NUKE_DV && tm.get_or("reload", 0.0).f() <= self.sim_t(w) && !star_mode
                    && T != w.g("refill_catch") && !feeding
                    && !(T.str_eq(FEED_SLOT) && self._scoop_busy(w).truthy());
                if ob {
                    nuke_due = s.get_or("reload", 0.0).f() <= self.sim_t(w) && !fdn.gk("nuked").contains(sn);
                    nuke_out = false;
                }
                let hold_l = nuke_due && off < 2.0 * FIRE_TOL && aim_ok;
                let on_at = if gate_eff { COAST_DV } else { 0.25 * COAST_DV };
                let laser_on = s.gk("laser").truthy();
                let mut lit = needn > (if laser_on { 0.5 * on_at } else { on_at }) && (effok || laser_on);
                let mut nuke_ok_here = nukeok;
                if pact.is_some() {
                    lit = self._gate(&V::B(lit), &pact.gk("laser")).truthy() && needn > 0.0;
                    nuke_ok_here = self._gate(&V::B(nukeok), &pact.gk("nuke")).truthy();
                }
                let star_go = !star_mode || p08_og_or(&w.g("star"), "allow", V::B(false)).truthy();
                fire = aim_ok && lit && fnn < 1.6 * D_STAND && !nuke_out && !hold_l && star_go;
                if laser_on && !fire && aim_ok && !nuke_out && fnn < 1.6 * D_STAND && needn > 0.25 * COAST_DV && star_go {
                    fire = self.sim_t(w) - s.get_or("t_on", 0.0).f() < MIN_BURN;
                }
                if fire {
                    let mT = pT.pt().m;
                    let Jf = np::pymin(F_LASER * hf, 0.5 * mT * needn * np::pymax(fd_now, 0.0));
                    if Jf > 0.0 {
                        let lp = self.laser_push(w, &T, &V::from(scale3(fh, Jf)), &V::F(1.0), &V::F(1.0), &V::F(-1.0),
                                                 &pn_, &V::F(TRIM_CONE));
                        let (Jm, dm) = (lp.at(0).f(), lp.at(1).f());
                        p08_addf(&tm, "J", Jm);
                        p08_addf(&tm, "dm", dm);
                        needn = np::pymax(needn - Jm / pT.pt().m, 0.0);
                    }
                    s.set("beam", hitp_v.clone());
                    s.set("pw", Jf / (F_LASER * hf));
                }
                // a nuke
                if nuke_due && (nuke_ok_here || ob) && !nuke_out && off < (if ob { 4.0 } else { 2.0 }) * FIRE_TOL && aim_ok {
                    let pt_ = pT.pt();
                    let vT = pt_.vxyz();
                    let Pb = sub3(xT, scale3(dnow, pt_.r + FUSE));
                    let tf = norm3(sub3(Pb, x)) / NUKE_V;
                    let mut aim = sub3(add3(Pb, scale3(sub3(vT, v), tf)), x);
                    aim = div3(aim, np::pymax(norm3(aim), 1e-9));
                    if pact.is_some() {
                        let r = pR.arr_ref().data.clone();
                        let pa = pact.gk("aim").fvec();
                        let c = np::vec_mat(&pa, &r, 3);
                        aim = add3(aim, [c[0], c[1], c[2]]);
                        aim = div3(aim, np::pymax(norm3(aim), 1e-9));
                    }
                    let fp = self._sky_frac(&V::F(pt_.r), &V::F(pt_.r + FUSE)).f();
                    let mut dvw = needn * self.NUKE_SHARE;
                    if ob {
                        dvw = fdn.get_or("ob_dv", needn).f() / PLUNGE_NUKES as f64;
                    }
                    let mut Jw = np::pymin(pt_.m * dvw / (1.0 + dvw / V_EJ), J_NUKE_MAX);
                    if pact.is_some() {
                        Jw = np::pymin(Jw * pact.gk("yscale").f(), J_NUKE_MAX);
                    }
                    Jw = np::pymin(Jw, NUKE_SAFE * 2.0 * Q_STAR * pt_.m / V_EJ);
                    let nn_ = p08_inc(w, "n_nuke", V::I(0));
                    let nm = format!("nuke{}", nn_.pystr());
                    let vn = add3(v, scale3(aim, NUKE_V));
                    let xn = add3(x, scale3(scale3(aim, 2.0), SHIP_R + NUKE_R));
                    self.sim_add(w, NUKE_M, NUKE_R, xn, vn);
                    ids.push(V::from(nm.as_str()));
                    let nkd = dict! {"target" => T.clone(), "Jfull" => Jw / fp, "t0" => self.sim_t(w), "prev" => V::None};
                    nukes.set(nm.as_str(), nkd.clone());
                    if ob {
                        nkd.set("Jset", Jw);
                    }
                    s.set("reload", self.sim_t(w) + NUKE_RELOAD);
                    tm.set("reload", self.sim_t(w) + NUKE_RELOAD);
                    nuke_out = true;
                    if ob {
                        fdn.gk("nuked").push(sn.clone());
                    }
                    p08_log(w, format!("NUKE {} launched by {} at {} ({} away, yield for dv {})", nm, snm, T.pystr(),
                                       pyfmt::fmt(fnn, ".2f"), pyfmt::fmt(Jw / pT.pt().m, ".3f")));
                }
            }
            let laser_was = s.gk("laser");
            if fire && !laser_was.truthy() {
                s.set("t_on", self.sim_t(w));
            }
            if V::B(fire) != laser_was {
                let tail = if fire { format!(" -> {}", T.pystr()) } else { String::new() };
                p08_log(w, format!("LASER {} {}{}", snm, if fire { "on" } else { "off" }, tail));
            }
            s.set("laser", fire);
            if !fire {
                s.set("beam", V::None);
            }
        }
        let e = self.energy(w).f();
        p08_addf(w, "E_ext", e - e0);
        V::None
    }

    /// `def _start_flare(w, amp=None, direction=None, why="AUTO"):`  (reference line 6738)
    /// Ignite one flare/CME. `direction` is the outward world direction; None = automatic pseudo-random angle.
    pub fn _start_flare(&mut self, w: &V, amp: &V, direction: &V, why: &V) -> V {
        let sim = w.gk("sim");
        if sim.is_none() {
            return V::None;
        }
        let spot = w.get_or("star_spot", 0.0).f();
        let ampf = if amp.is_none() { 0.65 + 0.35 * spot } else { amp.f() };
        let mut d: V3 = if direction.is_none() {
            let a = np::pymod(self.sim_t(w) * 2.399 + 0.7, 2.0 * std::f64::consts::PI);
            [a.cos(), a.sin(), 0.12]
        } else {
            direction.v3()
        };
        d = div3(d, np::pymax(norm3(d), 1e-9));
        let fl = dict! {"t0" => self.sim_t(w), "dir" => V::from(d), "amp" => ampf, "applied" => false};
        w.set("flare", fl);
        w.set("flare_next", self.sim_t(w) + FLARE_GAP * (0.8 + 0.4 * (1.0 - spot)));
        let n = p08_inc(w, "n_flare", V::I(0));
        p08_log(w, format!("STAR FLARE #{} amp {} ({} CME cone)", n.pystr(), pyfmt::fmt(ampf, ".2f"), why.pystr()));
        w.gk("flare")
    }
}
