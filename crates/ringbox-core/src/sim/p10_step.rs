#![allow(unused_imports, unused_variables, unused_mut, unreachable_code)]
use crate::rb::{Api, Rb};
use crate::value::{Arr, V, V3};
use crate::consts::*;
use crate::np;
use crate::pyfmt;
use crate::{dict, list, tup};

/// tuple(x or ()) + (0.0,) * k, element i: the element when present, else the 0.0 padding
fn p10_pad(v: &V, i: usize) -> V {
    if v.truthy() && i < v.len() { v.at(i as i64) } else { V::F(0.0) }
}

/// dict(cams).get(key): the LAST pair with that label wins (dict construction)
fn p10_lookup(cams: &[V], key: &V) -> V {
    let mut out = V::None;
    for c in cams {
        if &c.at(0) == key { out = c.at(1); }
    }
    out
}

/// float32 rounding (np.zeros(.., dtype="f4") slots)
#[inline]
fn p10_f32(x: f64) -> f64 { (x as f32) as f64 }

/// tuple(map(float, x))
fn p10_tf(x: &V) -> V { V::tuple(x.fvec().into_iter().map(V::F).collect()) }

/// tuple of a 3-vector + a 4th float
fn p10_t4(a: V3, w: f64) -> V { tup![a[0], a[1], a[2], w] }

/// np.frombuffer(bytes, dtype=np.uint32) as floats
fn p10_u32s(b: &[u8]) -> Vec<f64> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect()
}

/// x += f for a stored number (int + float -> float, float + float)
fn p10_addf(v: &V, x: f64) -> V { V::F(v.f() + x) }

/// x + n for a stored number (int stays int)
fn p10_addi(v: &V, n: i64) -> V {
    match v { V::I(i) => V::I(i + n), V::B(b) => V::I(*b as i64 + n), _ => V::F(v.f() + n as f64) }
}


impl Rb {
    fn p10_star_mode_name(&self, k: i64) -> String {
        let n = self.STAR_MODES.len() as i64;
        let j = if k < 0 { k + n } else { k };
        assert!(j >= 0 && j < n, "IndexError: list index out of range");
        self.STAR_MODES[j as usize].clone()
    }

    fn p10_log(&self, w: &V, line: String) { w.gk("log").push(V::from(line)); }

    /// CAM_MODE from a ride target (+ the camera name for portrait)
    fn p10_cam_mode_for(t: &V, name: &V) -> String {
        if t.str_eq("cockpit") { "cockpit".into() } else if t.str_eq("pilot") { "pilot".into() } else if t.truthy() { "ride".into() } else if name.str_eq("portrait") { "portrait".into() } else { "normal".into() }
    }

    /// `def step(api, dt):`  (reference line 7124)
    pub fn step(&mut self, api: &mut dyn Api, dt: &V) -> V {
        // GC block: the freeze has no meaning in Rust; keep the bookkeeping, print nothing
        if self.s.get_or("itime", 0.0).f() >= self._GC_T.get_or("freeze_t", 0.0).f() {
            let ft = self.s.get_or("itime", 0.0).f() + GC_FREEZE_S;
            self._GC_T.set("freeze_t", ft);
        }
        let s = self.s.clone();
        let dt: f64 = np::pymin(np::pymax(dt.f(), 0.0), DT_MAX);
        s.set("itime", s.gk("itime").f() + dt);
        let mut w = s.gk("w");
        self.pilot_poll(&s.gk("itime"));
        let knob_train = std::env::var("RINGBOX_KNOB_TRAIN").map(|v| !v.is_empty()).unwrap_or(false);
        if !knob_train {
            self.knob_poll(&s.gk("itime"));
        }
        self.drop_removed_modes(&w);
        self.ringbrain_tick(&V::None, &w, &s.gk("itime"));
        if !self.ringbrain_active().truthy() {
            self.knob_apply(&w);
        }
        if w.gk("sim").is_some() {
            let tsim = self.sim_t(&w);
            let cyc = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * tsim / STAR_CYCLE).cos();
            let spot = np::pymax(0.0, cyc - 0.55) / 0.45;
            self.STAR_LUM = 1.0 - 0.12 * spot + 0.02 * (cyc - 0.5);
            w.set("star_lum", self.STAR_LUM);
            w.set("star_spot", spot);
            w.set("flare", V::None);
        }
        let inp = if self.inputs.truthy() { self.inputs.clone() } else { V::new_dict() };
        self._SAVE_HUD.set("text", inp.g("savestate_hud"));
        let pad_shocks = inp.g("pad_shocks");
        let shocks1 = p10_pad(&pad_shocks, 1);
        let sl = { let x = inp.g("pad_sliders"); if x.truthy() { x } else { V::new_dict() } };
        let cams: Vec<V> = self.cam_list(&w).iter_vec();
        let labels: Vec<V> = cams.iter().map(|c| c.at(0)).collect();
        let mut want: Option<V> = None;
        if sl.g("cam_mode").is_some() {
            let ck = 0i64.max((CAM_PRESETS.len() as i64 - 1).min(np::pyround(sl.gk("cam_mode").f())));
            if s.g("sl_cam").is_some() && V::I(ck) != s.gk("sl_cam") {
                let p = V::s(CAM_PRESETS[ck as usize]);
                want = Some(if labels.contains(&p) { p } else { V::s("normal") });
            }
            s.set("sl_cam", ck);
        } else if !s.has("sl_cam") {
            want = Some(V::s(if shocks1.f() > 0.5 { "portrait" } else { "normal" }));
            s.set("sl_cam", V::None);
        }
        let dp = { let x = inp.g("pad_dpad"); if x.truthy() { x } else { V::new_dict() } };
        let turn = dp.get_or("RIGHT", 0).i() - dp.get_or("LEFT", 0).i();
        let cur = s.get_or("cam_name", "normal");
        let mut src: String = if turn != 0 { "dpad".into() } else { "slider".into() };
        if turn != 0 {
            let k = if labels.contains(&cur) { labels.iter().position(|l| *l == cur).unwrap() as i64 } else { 0 };
            want = Some(labels[np::imod(k + turn, labels.len() as i64) as usize].clone());
        }
        let pr = { let x = inp.g("pad_press"); if x.truthy() { x } else { V::new_dict() } };
        if pr.g("cam_view").truthy() {
            let cyc: Vec<V> = ["portrait", "normal", "COCKPIT"].iter().map(|c| V::s(c)).filter(|c| labels.contains(c)).collect();
            let wv = if cyc.contains(&cur) {
                let i = cyc.iter().position(|c| *c == cur).unwrap();
                cyc[(i + 1) % cyc.len()].clone()
            } else { cyc[0].clone() };
            want = Some(wv);
            src = "VIEW button".into();
        }
        if pr.g("cam_ride").truthy() {
            let cyc: Vec<V> = cams.iter().filter(|c| { let t = c.at(1); t.truthy() && !t.str_eq("cockpit") }).map(|c| c.at(0)).collect();
            if !cyc.is_empty() {
                let wv = if cyc.contains(&cur) {
                    let i = cyc.iter().position(|c| *c == cur).unwrap();
                    cyc[(i + 1) % cyc.len()].clone()
                } else { cyc[0].clone() };
                want = Some(wv);
                src = "RIDE button".into();
            }
        }
        let mc = self._HUD.g("cam");                           // 2026-11-21 MAP MENU: a CAMERA row (a cam_list label)
        if mc.is_some() {
            if labels.contains(&mc) {
                want = Some(mc);
                src = "map menu".into();
            }
            self._HUD.set("cam", V::None);
        }
        if let Some(wv) = want.clone() {
            let old_t = p10_lookup(&cams, &cur);
            let new_t = p10_lookup(&cams, &wv);
            s.set("cam_name", wv.clone());
            let both = self._is_moon(&w, &old_t).truthy() && self._is_moon(&w, &new_t).truthy();
            if !both {
                self._RIDE.upd(&[("ro", V::None), ("at", V::None), ("dir", V::None)]);
            }
            self.CAM_MODE = Self::p10_cam_mode_for(&new_t, &wv);
            self.p10_log(&w, format!("CAM {} ({})", wv.pystr(), src));
        }
        // XBOX: MENU toggles the cockpit
        let xb = { let x = inp.g("xb"); if x.truthy() { x } else { V::new_dict() } };
        let prs = { let x = xb.g("press"); if x.truthy() { x } else { V::new_dict() } };
        if s.g("xb_menu").is_some() && V::I(prs.get_or("menu", 0).i()) != s.gk("xb_menu") {
            let back = s.g("cam_name").str_eq("COCKPIT");
            let nm = if back { s.get_or("cam_before_cockpit", "normal") } else { V::s("COCKPIT") };
            s.set("cam_name", nm);
            if !back {
                s.set("cam_before_cockpit", s.get_or("cam_name_prev", "normal"));
            }
            self._RIDE.upd(&[("ro", V::None), ("at", V::None), ("dir", V::None)]);
            let tgt = p10_lookup(&cams, &s.gk("cam_name"));
            self.CAM_MODE = Self::p10_cam_mode_for(&tgt, &s.gk("cam_name"));
            self.p10_log(&w, format!("CAM {} (xbox menu)", s.gk("cam_name").pystr()));
        }
        s.set("xb_menu", prs.get_or("menu", 0).i());
        if !s.g("cam_name").str_eq("COCKPIT") {
            s.set("cam_name_prev", s.get_or("cam_name", "normal"));
        }
        if self.HUD_MENU_CAMS.is_none() {                      // 2026-11-21 MAP MENU: the CAMERA page marks the current one
            self._HUD.set("cam_cur", s.get_or("cam_name", "normal"));
        }
        if self.CAM_MODE == "ride" {
            let t = p10_lookup(&cams, &s.g("cam_name"));
            if !self.ride_update(&w, &t, &V::F(dt)).truthy() {
                self.CAM_MODE = "normal".into();
                s.set("cam_name", "normal");
            }
        }
        let joy = { let x = inp.g("pad_joy"); if x.truthy() { x } else { V::new_dict() } };
        let stick = |j: &V, k: &str| -> (V, V) {
            let v = j.g(k);
            let v = if v.truthy() { v } else { tup![0.0, 0.0] };
            assert!(v.len() == 2, "ValueError: expected 2 stick values");
            (v.at(0), v.at(1))
        };
        let (mv0, mv1) = stick(&joy, STICK_MOVE);
        let mx = self._dz(&mv0);
        let my = self._dz(&mv1);
        let (lk0, lk1) = stick(&joy, STICK_LOOK);
        let lx = self._dz(&lk0);
        let ly = self._dz(&lk1);
        let climb = dp.get_or("UP", 0).i() - dp.get_or("DOWN", 0).i();
        if (mx.truthy() || my.truthy() || lx.truthy() || ly.truthy() || climb != 0)
            && !(self.CAM_MODE == "free" || self.CAM_MODE == "cockpit" || self.CAM_MODE == "pilot")
        {
            let c = self.camera();
            let (ro0, fw0) = (c.at(0), c.at(1));
            self.free_engage(&ro0, &fw0);
            self.CAM_MODE = "free".into();
            self.p10_log(&w, "CAM FREE (stick) from the current view".into());
        }
        if self.CAM_MODE == "free" {
            self.free_update(&mx, &my, &lx, &ly, &V::I(climb), &V::F(dt));
        }
        let ff = { let x = inp.get_or("pad_farm_off", 0.0); if x.truthy() { x } else { V::F(0.0) } };
        let farm_on = !(ff.f() > 0.5);
        if V::B(farm_on) != s.gk("w").get_or("farm_on", true) {
            self.eprint(format!("ringbox: RING FARMING {} (pad switch)", if farm_on { "ON" } else { "OFF" }));
        }
        s.gk("w").set("farm_on", farm_on);
        let evs = self.hand_events(api, &s, &V::s("_hand_seen")).iter_vec();
        for ev in evs {
            let kind = ev.at(0);
            let xy = ev.at(1);
            if kind.str_eq("reset") {
                self._reset(api, &s, &V::s("YOUR HAND: reset"));
                w = s.gk("w");
            } else if kind.str_eq("boop") && w.gk("sim").is_some() {
                let c = self.camera();
                let (ro, fw, rt, up) = (c.at(0), c.at(1), c.at(2), c.at(3));
                let cv = self.hand_canvas(api);
                let fov = self.cam_fov();
                let r = self.hand_ray(&xy.at(0), &xy.at(1), &cv, &ro, &fw, &rt, &up, &fov);
                let (ro, rd) = (r.at(0), r.at(1));
                let k = self._pick(&w, &ro, &rd);
                if self.CAM_MODE == "cockpit" && inp.g("fly").is_some() {
                    self.fly_tap(&w, &ro, &rd);
                } else if k.is_some() {
                    self.hand_kick(&w, &k, &V::from(np::scale3(rd.v3(), BOOP_DV)));
                } else if self.STAR_TAP_COLOUR && self._ray_hits_star(&w, &ro, &rd).truthy() {
                    let m = np::imod(w.get_or("star_mode", 0).i() + 1, self.STAR_MODES.len() as i64);
                    w.set("star_mode", m);
                    self._save_skin(&V::I(m));
                    let nm = self.p10_star_mode_name(m);
                    self.p10_log(&w, format!("STAR COLOUR {} (tap on the star)", nm));
                } else {
                    let P = self._ring_point(&w, &ro, &rd);
                    if P.is_some() {
                        s.set("splash", tup![P.clone(), self.sim_t(&w) + SPLASH_T]);
                        let p0 = self.part(&w, 0).xyz();
                        let rr = np::norm3(np::sub3(P.v3(), p0));
                        self.p10_log(&w, format!("HAND splash in the ring at r {}", pyfmt::fmt(rr, ".2f")));
                    }
                }
            }
        }
        // MOUSE: HUD drag, else the grab / plow
        let inp2 = if self.inputs.truthy() { self.inputs.clone() } else { V::new_dict() };
        let mouse = inp2.get_or("mouse", V::tuple(vec![V::F(0.0); 7]));
        let minp: Vec<V> = (0..4).map(|i| p10_pad(&mouse, i)).collect();
        let mmode = minp[0].i();
        let hud_held = if mmode == 2 {
            let cv = self.hand_canvas(api);
            self.hud_drag(&w, &tup![minp[1].clone(), minp[2].clone()], &V::B(minp[3].f() > 0.5), &cv)
        } else {
            self._HUD.set("drag", V::None);
            V::None
        };
        if w.gk("sim").is_some() && (mmode == 2 || s.gk("grab").gk("on").truthy()) && !hud_held.truthy() {
            self._grab(api, &s, &tup![minp[1].clone(), minp[2].clone()], &V::B(mmode == 2 && minp[3].f() > 0.5), &V::F(dt));
        }
        // ---- REMOTE MODES
        let pad_fire = inp.g("pad_fire");
        let pad_mode = inp.g("pad_mode");
        let (fire0, fire2) = (p10_pad(&pad_fire, 0), p10_pad(&pad_fire, 2));
        let mode_fire1 = p10_pad(&pad_mode, 1);
        if fire0.f() > 0.5 {
            self.mode_press(&w, &V::s(MODE_STAR));
        }
        if fire2.f() > 0.5 && w.get_or("mode", MODE_NORMAL) != V::s(MODE_NORMAL) {
            self._mode_set(&w, &V::s(MODE_NORMAL), &V::None);
        }
        if mode_fire1.f() > 0.5 {
            if w.get_or("mode", MODE_NORMAL) != V::s(MODE_NORMAL) {
                self.p10_log(&w, "ROSETTE: button ignored -- press NORMAL first".into());
            } else {
                self._mode_set(&w, &V::s(MODE_ROSETTE), &V::None);
            }
        }
        // STEP SLIDERS
        let scol = sl.g("star_colour");
        if scol.is_some() {
            let k = 0i64.max((self.STAR_MODES.len() as i64 - 1).min(np::pyround(scol.f())));
            if s.g("sl_col").is_some() && V::I(k) != s.gk("sl_col") {
                w.set("star_mode", k);
                self._save_skin(&V::I(k));
                let nm = self.p10_star_mode_name(k);
                self.p10_log(&w, format!("STAR COLOUR {} (slider)", nm));
            }
            s.set("sl_col", k);
        }
        let smode = sl.g("sys_mode");
        if smode.is_some() {
            let k = 0i64.max(2i64.min(np::pyround(smode.f())));
            if s.g("sl_sys").is_some() && V::I(k) != s.gk("sl_sys") {
                if k == 1 {
                    self.p10_log(&w, "MODE slider: SLINGSHOT was removed (2026-11-05) -- ignored".into());
                } else {
                    let wantm = [V::s(MODE_NORMAL), V::None, V::s(MODE_ROSETTE)][k as usize].clone();
                    w.set("sys_req", dict! {"want" => wantm, "left" => false});
                    let t = w.gk("sys_req").gk("want").pystr();
                    self.p10_log(&w, format!("MODE slider -> {}", t));
                }
            }
            s.set("sl_sys", k);
        }
        let mut rq = w.g("sys_req");
        if rq.is_some() {
            let rw = rq.g("want");
            if let V::S(x) = &rw {
                if REMOVED_MODES.contains(&&**x) {
                    self.p10_log(&w, format!("MODE request {}: removed (2026-11-05) -- ignored", rq.gk("want").pystr()));
                    w.set("sys_req", V::None);
                    rq = V::None;
                }
            }
        }
        if rq.is_some() {
            let m = w.get_or("mode", MODE_NORMAL);
            if m == rq.gk("want") {
                w.set("sys_req", V::None);
            } else if m.str_eq(MODE_FARM) || m.str_eq(MODE_RETURN) {
                // a refill / a formation's RETURN home is running: wait
            } else if !m.str_eq(MODE_NORMAL) {
                if !rq.gk("left").truthy() {
                    self._mode_set(&w, &V::s(MODE_NORMAL), &V::None);
                    rq.set("left", true);
                }
            } else if rq.gk("want").str_eq(MODE_NORMAL) {
                w.set("sys_req", V::None);
            } else if w.gk("team").gk("target").is_none() && !w.g("herd").truthy() && !w.g("feed").truthy() {
                self._mode_set(&w, &rq.gk("want"), &V::None);
                w.set("sys_req", V::None);
            }
        }
        let tint = { let x = inp.get_or("pad_star_tint", 0.0); if x.truthy() { x } else { V::F(0.0) } };
        if tint.f() > 0.5 {
            let m = np::imod(w.get_or("star_mode", 0).i() + 1, self.STAR_MODES.len() as i64);
            w.set("star_mode", m);
            self._save_skin(&V::I(m));
            let nm = self.p10_star_mode_name(m);
            self.p10_log(&w, format!("STAR COLOUR {}", nm));
        }
        if pr.g("HUD").truthy() {
            self.hud_button(&w);                                  // 2026-11-22: FREE's big map open -> the small map first
        }
        // FREE MODE
        let xbe = self._xb_edges(&s, &xb);
        if self.CAM_MODE != "cockpit" && w.gk("sim").is_some() {
            let btn = { let x = xb.g("btn"); if x.truthy() { x } else { V::new_dict() } };
            let vdown = btn.get_or("view", 0).i() != 0;
            let vh = s.setdefault("xb_view_hold", dict! {"t" => 0.0, "fired" => false, "was" => false});
            if vdown {
                let t = if vh.gk("was").truthy() { p10_addf(&vh.gk("t"), dt) } else { V::F(0.0) };
                vh.set("t", t);
                if vh.gk("t").f() >= FREE_EXIT_HOLD && !vh.gk("fired").truthy() && w.g("mode").str_eq(MODE_FREE) {
                    vh.set("fired", true);
                    self.p10_log(&w, "FREE: VIEW held -- leaving, the moons fly home".into());
                    self.mode_press(&w, &V::s(MODE_NORMAL));
                }
            } else if vh.gk("was").truthy() && !vh.gk("fired").truthy() {
                if w.g("mode").str_eq(MODE_FREE) {
                    let fm = !w.get_or("free_map", true).truthy();
                    w.set("free_map", fm);
                    let txt = if w.gk("free_map").truthy() { "open (editing)" } else { "closed (goals still held)" };
                    self.p10_log(&w, format!("FREE: map {}", txt));
                } else {
                    w.set("free_map", true);
                    self.mode_press(&w, &V::s(MODE_FREE));
                }
            }
            if !vdown {
                vh.set("fired", false);
            }
            vh.set("was", vdown);
            if pr.g("FREE").truthy() {
                let m = if w.g("mode").str_eq(MODE_FREE) { MODE_NORMAL } else { MODE_FREE };
                self.mode_press(&w, &V::s(m));
            }
            if w.g("mode").str_eq(MODE_FREE) && w.get_or("free_map", true).truthy() {
                self.free_input(&w, &xb, &xbe, &V::F(dt));
            }
        }
        for (bid, md_) in [("WEAVE", MODE_WEAVE), ("DUAL RING", MODE_DUAL), ("POLAR RING", MODE_POLAR)] {
            if pr.g(bid).truthy() {
                self.mode_press(&w, &V::s(md_));
            }
        }
        for (k, bid) in ["star_white", "star_orange", "star_red", "SKIN PHONE", "SKIN LASER", "SKIN RADAR"].iter().enumerate() {
            let k = k as i64;
            if pr.g(*bid).truthy() && w.get_or("star_mode", 0).i() != k {
                w.set("star_mode", k);
                self._save_skin(&V::I(k));
                let nm = self.p10_star_mode_name(k);
                self.p10_log(&w, format!("STAR COLOUR {} (button)", nm));
            }
        }
        // 2026-11-21 LOUD (sim.py): its own button (raw id) -> the "loud" skin's index
        if pr.g("SKIN LOUD").truthy() {
            if let Some(j) = self.STAR_MODES.iter().position(|m| m == "loud") {
                let k = j as i64;
                if w.get_or("star_mode", 0).i() != k {
                    w.set("star_mode", k);
                    self._save_skin(&V::I(k));
                    let nm = self.p10_star_mode_name(k);
                    self.p10_log(&w, format!("STAR COLOUR {} (button)", nm));
                }
            }
        }
        self.drop_moonlets(&w);
        self.speed_input(&w, &pr);
        let nsub: i64 = 1i64.max((self.SIM_SPEED - 1e-9).ceil() as i64);
        let dts = dt / nsub as f64;
        let h = dt * SIM_RATE * self.SIM_SPEED / nsub as f64;
        let mut start: Vec<(V, V3)> = if w.gk("sim").is_some() {
            self.bodies(&w).iter_vec().iter().map(|b| (b.at(0), b.at(1).v3())).collect()
        } else { Vec::new() };
        for _sub in 0..nsub {
            if self.CAM_MODE == "cockpit" && w.gk("sim").is_some() {
                if inp.g("fly").is_some() {
                    self.player_fly_step(&w, &inp.gk("fly"), &V::F(dts), &V::F(h), &s.gk("itime"));
                } else {
                    self.player_step(&w, &xb, &V::F(dts), &V::F(h), &s.gk("itime"));
                }
            } else {
                if self._FLY.gk("on").truthy() {
                    self._PLAYER.set("beam", V::None);
                    if w.gk("ships").has(PLAYER) {
                        w.gk("ships").gk(PLAYER).set("laser", false);
                    }
                }
                self._FLY.set("on", false);
                if inp.g("xb_auto").is_some() && w.gk("sim").is_some() {   // 2026-11-21 AUTOPILOT: the host's virtual pad
                    self.autopilot_step(&w, &inp.gk("xb_auto"), &V::F(dts), &V::F(h), &s.gk("itime"));
                }
            }
            self.phys_step(&w, &V::F(h));
            if w.gk("ids").contains_str(PLAYER) {
                let x = self._pp(&w, &V::s(PLAYER)).xyz();
                self._PLAYER.set("ro", V::from(x));
            }
            let grab = s.gk("grab");
            let grabbed = if grab.gk("on").truthy() {
                V::list(grab.gk("held").iter_vec().iter().map(|e| e.at(0)).collect())
            } else { V::tuple(vec![]) };
            self.ships_step(&w, &V::F(h), &grabbed);
            self.losslog_tick(&V::None, &w, &s);
            self._mode_update(&w);
            self.cool(&w, &V::F(dts * self.SIM_SPEED));
            if w.gk("sim").is_some() && self.sim_t(&w) - s.get_or("recenter_t", -1e9).f() >= RECENTER_EVERY {
                s.set("recenter_t", self.sim_t(&w));
                let dsh = self.recenter(api, &w);
                if dsh.is_some() {
                    let d = dsh.v3();
                    start = start.into_iter().map(|(k, v)| (k, np::sub3(v, d))).collect();
                }
            }
        }
        if self.CAM_MODE == "pilot" && !self._PLAYER.gk("ro").is_none() {   // 2026-11-21 RIDE: the smoothed view
            self.ridep_update(&V::F(dt));
        } else {
            self._RIDEP.set("fw", V::None);
        }
        for line in w.gk("log").iter_vec() {
            self.eprint(format!("ringbox: {}", line.pystr()));
        }
        w.gk("log").clear();

        // ---- the grains (GPU)
        let Bv = self.bodies(&w);
        let B: Vec<V> = Bv.iter_vec();
        let st: V3 = if !B.is_empty() { B[0].at(1).v3() } else { [0.0; 3] };
        let mut mo = [[0.0f64; 4]; 4];
        let mut mr = [0.0f64; 4];
        let mut mh = [0.0f64; 4];
        for (j, b) in B.iter().skip(1).take(4).enumerate() {
            let x = b.at(1).v3();
            mo[j][0] = p10_f32(x[0]);
            mo[j][1] = p10_f32(x[1]);
            mo[j][2] = p10_f32(x[2]);
            mo[j][3] = p10_f32(b.at(3).f());
            mr[j] = p10_f32(b.at(2).f());
            mh[j] = p10_f32(b.at(4).f());
        }
        let star_m: f64 = if !B.is_empty() { B[0].at(3).f() } else { 1.0 };
        let star_r: f64 = if !B.is_empty() { B[0].at(2).f() } else { STAR_R };
        // RING PULLS BACK: the density grid
        let mut grid_now: i64 = 0;
        if s.gk("grid_pending").truthy() {
            let bytes = api.tex_read(&s.gk("grid"));
            let cnts = p10_u32s(&bytes);
            let n = RING_GRID_N as usize;
            assert!(cnts.len() == n * n, "cannot reshape array of size {} into shape ({n},{n})", cnts.len());
            let counts = V::arr(Arr { dtype: "u4", shape: vec![n, n], data: cnts.clone() });
            let rc = self.ring_cells_from_counts(&counts);
            w.set("ring_cells", rc);
            let cell = 2.0 * RING_GRID_HALF / RING_GRID_N as f64;
            let full = self.N_RING0 as f64 / RING_GRID_SAMPLE as f64 * cell * cell
                / (std::f64::consts::PI * (R_OUT.powf(2.0) - R_IN.powf(2.0)));
            if s.g("catd").is_some() {
                let f = full as f32;
                let mut out = Vec::with_capacity(cnts.len() * 4);
                for c in &cnts {
                    out.extend_from_slice(&((*c as f32) / f).to_le_bytes());
                }
                api.tex_write(&s.gk("catd"), &out, None);
            }
            api.tex_write(&s.gk("grid"), &vec![0u8; n * n * 4], None);
            s.set("grid_pending", false);
        } else {
            s.set("grid_t", p10_addf(&s.gk("grid_t"), dt));
            if s.gk("grid_t").f() >= RING_GRID_EVERY {
                s.set("grid_t", 0.0);
                grid_now = 1;
                s.set("grid_pending", true);
            }
        }
        // RING GAUGE
        let mut count_now: i64 = 0;
        if s.gk("cnt_pending").truthy() && w.gk("sim").is_some() {
            let raw = p10_u32s(&api.tex_read(&s.gk("cnt")));
            api.tex_write(&s.gk("cnt"), &vec![0u8; 16 * 4], None);
            s.set("cnt_pending", false);
            let cs = CNT_SAMPLE as f64;
            let n0 = self.N_RING0 as f64;
            w.set("ring_alive", raw[0] * cs);
            w.set("ring_live", raw[6] * cs);
            w.set("ring_frac", w.gk("ring_live").f() / n0);
            w.set("ring_stir", raw[8] / np::pymax(raw[6], 1.0));
            w.set("ring_retro", raw[9] * cs / n0);
            let r15 = if raw.len() > 15 { raw[15] } else { 0.0 };
            w.set("ring_polar", r15 * cs / n0);
            if w.g("mode").str_eq(MODE_POLAR) {              // 2026-11-21 POLAR SENSE: both senses, the dominant one
                self._polar_sense_update(&w);
            }
            let ro: Vec<f64> = (0..4).map(|k| raw[10 + k] * cs / n0).collect();
            let po = w.g("ring_retro_out");
            let newro: Vec<V> = if !po.truthy() {
                ro.iter().map(|x| V::F(*x)).collect()
            } else {
                po.iter_vec().iter().zip(ro.iter()).map(|(a, b)| V::F((1.0 - DUAL_SCOOP_EMA) * a.f() + DUAL_SCOOP_EMA * b)).collect()
            };
            w.set("ring_retro_out", V::list(newro));
            let e0 = self.energy(&w).f();
            let dm_star = raw[1] * cs * self.RING_GRAIN_M;
            if dm_star > 0.0 {
                self.part(&w, 0).pmut(|q| q.m += dm_star);
                w.set("ring_in_star", p10_addf(&w.gk("ring_in_star"), dm_star));
            }
            let mut dm_all = dm_star;
            let names = s.gk("cnt_names").slice(None, Some(4)).iter_vec();
            for (j, nm) in names.iter().enumerate() {
                let dmj = raw[2 + j] * cs * self.RING_GRAIN_M;
                if dmj > 0.0 && w.gk("ids").contains(nm) {
                    let pj = self._pp(&w, nm);
                    let m0j = pj.pt().m;
                    pj.pmut(|q| q.m += dmj);
                    let nms = nm.as_str();
                    if nms != "star" && !(nms.starts_with("ship") || nms.starts_with("nuke")) {
                        let p = pj.pt();
                        let heat = w.gk("heat");
                        let hv = heat.get_or(nm.clone(), 0.0).f() + dmj * (m0j / p.r) / (HEAT_C * p.m);
                        heat.set(nm.clone(), hv);
                        let p = pj.pt();
                        let nr = p.r * (p.m / m0j).powf(1.0 / 3.0);
                        pj.pmut(|q| q.r = nr);
                    }
                    dm_all += dmj;
                }
            }
            w.set("ring_in", p10_addf(&w.gk("ring_in"), dm_all));
            w.set("ring_out", w.get_or("ring_out", 0.0).f() + raw[7] * cs * self.RING_GRAIN_M);
            let e1 = self.energy(&w).f();
            w.set("E_ext", p10_addf(&w.gk("E_ext"), e1 - e0));
        } else {
            s.set("cnt_t", p10_addf(&s.gk("cnt_t"), dt));
            if s.gk("cnt_t").f() >= CNT_EVERY {
                s.set("cnt_t", 0.0);
                count_now = 1;
                s.set("cnt_pending", true);
                s.set("cnt_names", V::list(B.iter().skip(1).take(4).map(|b| b.at(0)).collect()));
            }
        }
        // THE HAND ON THE RING
        let mut hand_u = tup![0.0, 0.0, 0.0, 0.0];
        let mut hand_r = SPLASH_R;
        let spl = s.g("splash");
        if spl.is_some() && w.gk("sim").is_some() && self.sim_t(&w) < spl.at(1).f() {
            let P = spl.at(0);
            hand_u = tup![P.at(0).f(), P.at(1).f(), P.at(2).f(), SPLASH_DV / SPLASH_T];
        } else if s.gk("grab").g("plow").is_some() {
            let P = s.gk("grab").gk("plow");
            hand_u = tup![P.at(0).f(), P.at(1).f(), P.at(2).f(), PLOW_A];
            hand_r = PLOW_R;
        } else if w.gk("sim").is_some() && w.gk("ids").contains_str(PLAYER) {
            let P = self._pp(&w, &V::s(PLAYER)).xyz();
            hand_u = tup![P[0], P[1], P[2], WAKE_A];
            hand_r = WAKE_R;
        }
        let cam = self.camera();
        let (ro, fw, rt, up) = (cam.at(0), cam.at(1), cam.at(2), cam.at(3));
        let canvas = s.gk("canvas");
        let (cw, ch) = (canvas.at(0), canvas.at(1));
        let u_canvas = tup![cw.clone(), ch.clone()];
        if !self.HEADLESS {
            let groups = (np::idiv(cw.i() + 15, 16), np::idiv(ch.i() + 15, 16), 1);
            for key in ["acc", "acc_hot", "acc_tag"] {
                let u = dict! {"u_canvas" => u_canvas.clone()};
                api.run(&s.gk("k_clear"), groups, &[(0, s.gk(key))], &[], &u);
            }
        }
        // DEBRIS -> RING
        let NG = self.GW * self.GH;
        for e in w.gk("emit").iter_vec() {
            assert!(e.len() >= 7, "ValueError: not enough values to unpack");
            let (ex, ev, ed, eR, en, ecos, escale) = (e.at(0), e.at(1), e.at(2), e.at(3), e.at(4), e.at(5), e.at(6));
            let n = (en.f() * GRAIN_MASS / self.RING_GRAIN_M).trunc() as i64;
            if n <= 0 {
                continue;
            }
            let dead = np::pymax(1.0 - w.get_or("ring_alive", NG).f() / NG as f64, 0.01);
            let scan = ((n as f64 / dead * 1.3).trunc() as i64 + 4096).min(NG);
            let u = V::new_dict();
            u.set("u_ec", p10_tf(&ex));
            u.set("u_ev", p10_tf(&ev));
            u.set("u_ed", p10_tf(&ed));
            u.set("u_eR", eR.f());
            u.set("u_es", escale.f());
            u.set("u_ecos", ecos.f());
            u.set("u_en", n);
            if self.ORIGIN_TAGS {
                u.set("u_etag", if e.len() > 7 { e.at(7).i() } else { 0 });
            }
            u.set("u_escan", scan);
            u.set("u_eoff", s.gk("g_off").i());
            u.set("u_epw", self.GW);
            u.set("u_eseed", s.gk("e_seed").i());
            api.run(&s.gk("k_spawnr"), (np::idiv(scan + 255, 256), 1, 1),
                    &[(0, s.gk("gpos")), (1, s.gk("gvel")), (3, s.gk("cnt"))], &[], &u);
            let got = p10_u32s(&api.tex_read(&s.gk("cnt")))[14] as i64;
            api.tex_write(&s.gk("cnt"), &[0u8; 4], Some((14, 0, 1, 1)));
            let placed = got.min(n);
            s.set("e_seed", p10_addi(&s.gk("e_seed"), 1));
            s.set("g_off", np::imod(s.gk("g_off").i() + scan, NG));
            w.set("ring_placed", p10_addi(&w.get_or("ring_placed", 0), placed));
            if placed < n {
                w.set("dust", w.get_or("dust", 0.0).f() + (n - placed) as f64 * self.RING_GRAIN_M);
                self.eprint(format!("ringbox: RING FEED: {} of {} debris grains found no free ring slot (booked as dust)", n - placed, n));
            }
        }
        w.gk("emit").clear();
        let flare = w.g("flare");
        let mut rad_now: i64 = 0;
        if self.PACK_C > 0.0 && s.g("rad").is_some() {
            if s.gk("rad_pending").truthy() {
                self.p01_pack_update(api, &s, &w);   // (the stub has no api; p01 holds the real port)
                s.set("rad_pending", false);
            } else {
                rad_now = 1;
                s.set("rad_pending", true);
            }
        }
        let (flare_age, flare_amp, flare_dir): (f64, f64, V) = if flare.is_some() && w.gk("sim").is_some() {
            let age = np::pymax(0.0, np::pymin(1.0, (self.sim_t(&w) - flare.gk("t0").f()) / FLARE_SIM));
            let amp = flare.gk("amp").f() * np::pymax(0.0, 1.0 - age).powf(0.7);
            (age, amp, p10_tf(&flare.gk("dir")))
        } else {
            (0.0, 0.0, tup![0.0, 0.0, 1.0])
        };
        let h_frame = h * nsub as f64;
        let start_get = |start: &Vec<(V, V3)>, k: &V, d: V3| -> V3 {
            start.iter().find(|(n, _)| n == k).map(|(_, v)| *v).unwrap_or(d)
        };
        let st0: V3 = if !B.is_empty() { start_get(&start, &B[0].at(0), st) } else { st };
        let mut m0s = [[0.0f64; 3]; 4];
        for (j, b) in B.iter().skip(1).take(4).enumerate() {
            let v = start_get(&start, &b.at(0), b.at(1).v3());
            m0s[j] = [p10_f32(v[0]), p10_f32(v[1]), p10_f32(v[2])];
        }
        let szs = if std::path::Path::new(&SIZES_OFF_FILE()).exists() {
            tup![1.0, 0.0, 1.0, 2i64]
        } else {
            self.size_params()
        };
        let gu = V::new_dict();
        gu.set("u_h", h_frame);
        gu.set("u_frameSub", nsub);
        gu.set("u_sizeMax", szs.at(0).f());
        gu.set("u_sizeBig", szs.at(1).f());
        gu.set("u_sizeNorm", szs.at(2).f());
        gu.set("u_sizeDot", szs.at(3).i());
        gu.set("u_star0", p10_t4(st0, 0.0));
        for j in 0..4 {
            gu.set(format!("u_m{j}0"), p10_t4(m0s[j], 0.0));
        }
        gu.set("u_star", p10_t4(st, star_m));
        gu.set("u_starR", star_r);
        for j in 0..4 {
            gu.set(format!("u_m{j}"), tup![mo[j][0], mo[j][1], mo[j][2], mo[j][3]]);
        }
        gu.set("u_mr", tup![mr[0], mr[1], mr[2], mr[3]]);
        gu.set("u_boxW", BOX_W);
        gu.set("u_wallE", WALL_E);
        gu.set("u_ro", p10_tf(&ro));
        gu.set("u_fw", p10_tf(&fw));
        gu.set("u_rt", p10_tf(&rt));
        gu.set("u_up", p10_tf(&up));
        let fov = self.cam_fov().f();
        gu.set("u_fov", fov);
        gu.set("u_canvas", u_canvas.clone());
        gu.set("u_gw", self.GW);
        gu.set("u_splatK", self.SPLAT_K_RING);
        gu.set("u_starLum", self.STAR_LUM);
        gu.set("u_flare", flare_amp);
        gu.set("u_flareDir", flare_dir.clone());
        gu.set("u_flareAge", flare_age);
        gu.set("u_prK", PR_K);
        gu.set("u_countLive", count_now);
        gu.set("u_cbase", 0i64);
        gu.set("u_gridOn", grid_now);
        gu.set("u_noDraw", self.HEADLESS as i64);
        gu.set("u_rSub", R_SUB0 * np::pymax(self.STAR_LUM, 0.0).sqrt());
        gu.set("u_rGlow", R_GLOW_K * R_SUB0 * np::pymax(self.STAR_LUM, 0.0).sqrt());
        gu.set("u_band", V::tuple(RING_BAND.iter().map(|x| V::F(*x)).collect()));
        gu.set("u_hand", hand_u.clone());
        gu.set("u_handR", hand_r);
        gu.set("u_visc", if RING_VISC_TAU > 0.0 { 1.0 / RING_VISC_TAU } else { 0.0 });
        let starv = if w.gk("sim").is_some() { let v = self.part(&w, 0).vxyz(); tup![v[0], v[1], v[2]] } else { tup![0.0, 0.0, 0.0] };
        gu.set("u_starV", starv);
        let cs = np::imod(s.get_or("cat_seed", 0).i() + 7, 1000003);
        s.set("cat_seed", cs);
        gu.set("u_catP", CATCH_P);
        gu.set("u_catVz", CATCH_VZ);
        gu.set("u_catSeed", s.gk("cat_seed").i());
        gu.set("u_starMode", w.get_or("star_mode", 0).i());
        let gb = w.pop("grain_blast");
        if gb.truthy() {
            let g0 = gb.at(0);
            gu.set("u_blast", tup![g0.at(0).f(), g0.at(1).f(), g0.at(2).f(), gb.at(1).f() / np::pymax(h_frame, 1e-6)]);
            gu.set("u_blastR", gb.at(2).f());
        } else {
            gu.set("u_blast", tup![0.0, 0.0, 0.0, 0.0]);
            gu.set("u_blastR", 0.1);
        }
        let mut g_imgs: Vec<(i64, V)> = vec![
            (0, s.gk("gpos")), (1, s.gk("gvel")), (2, s.gk("acc")), (3, s.gk("cnt")),
            (4, s.gk("grid")), (5, s.gk("acc_hot")), (6, s.gk("catd")), (7, s.gk("acc_tag")),
        ];
        gu.set("u_radOn", rad_now);
        gu.set("u_packOn", (self.PACK_C > 0.0 && s.g("rad_d").is_some()) as i64);
        if s.g("rad").is_some() {
            g_imgs.push((8, s.gk("rad")));
            g_imgs.push((9, s.gk("pack")));
        }
        api.run(&s.gk("k_grain"), (np::idiv(self.GW, 16), np::idiv(self.GH, 16), 1), &g_imgs, &[], &gu);
        // ---- the image pass
        api.render_uniform("u_ro", &p10_tf(&ro));
        api.render_uniform("u_fw", &p10_tf(&fw));
        api.render_uniform("u_rt", &p10_tf(&rt));
        api.render_uniform("u_up", &p10_tf(&up));
        let fov = self.cam_fov().f();
        api.render_uniform("u_fov", &V::F(fov));
        api.render_uniform("u_star", &p10_t4(st, star_r));
        for j in 0..4 {
            api.render_uniform(&format!("u_m{j}"), &tup![mo[j][0], mo[j][1], mo[j][2], mr[j]]);
        }
        api.render_uniform("u_mh", &tup![mh[0], mh[1], mh[2], mh[3]]);
        api.render_uniform("u_splatK", &V::F(SPLAT_K));
        api.render_uniform("u_starLum", &V::F(self.STAR_LUM));
        api.render_uniform("u_starMode", &V::I(w.get_or("star_mode", 0).i()));
        self.gravskin_render_uniforms(api, &Bv);
        api.render_uniform("u_flare", &V::F(flare_amp));
        api.render_uniform("u_flareDir", &flare_dir);
        api.render_uniform("u_flareAge", &V::F(flare_age));
        // ---- ships, beams, nukes, flashes
        let mut snames: Vec<&str> = SHIPS.to_vec();
        snames.push(PLAYER);
        for (i, sn) in snames.iter().enumerate() {
            let snv = V::s(sn);
            let sh0 = w.gk("ships").g(*sn);
            let sh = if sh0.truthy() { sh0 } else { dict! {"a" => V::zeros3(), "beam" => V::None} };
            let alive = w.gk("sim").is_some() && w.gk("ids").contains(&snv) && !(*sn == PLAYER && (self.CAM_MODE == "cockpit" || self.CAM_MODE == "pilot"));
            let sp: V3 = if alive { self._pp(&w, &snv).xyz() } else { [0.0; 3] };
            api.render_uniform(&format!("u_sp{i}"), &p10_t4(sp, if alive { 1.0 } else { 0.0 }));
            let fa: V3 = if alive { np::div3(sh.gk("a").v3(), A_SHIP) } else { [0.0; 3] };
            api.render_uniform(&format!("u_sa{i}"), &p10_t4(fa, 0.0));
            let sv: V3 = if alive {
                let a = self._pp(&w, &snv).vxyz();
                let b = self.part(&w, 0).vxyz();
                np::sub3(a, b)
            } else { [0.0; 3] };
            let thr = np::norm3(fa);
            let wnt: V3 = if thr > 0.08 { np::div3(fa, thr) } else { np::div3(sv, np::pymax(np::norm3(sv), 1e-9)) };
            let hd0 = sh.g("hd");
            let mut hd: V3 = if hd0.is_none() || !alive {
                wnt
            } else {
                let k = 1.0 - (-dt / 0.12).exp();
                let o = hd0.v3();
                let x = [o[0] * (1.0 - k) + wnt[0] * k, o[1] * (1.0 - k) + wnt[1] * k, o[2] * (1.0 - k) + wnt[2] * k];
                np::div3(x, np::pymax(np::norm3(x), 1e-9))
            };
            sh.set("hd", V::from(hd));
            api.render_uniform(&format!("u_shv{i}"), &p10_t4(hd, 0.0));
            if *sn == PLAYER {
                if alive { hd = self._PLAYER.gk("fw").v3(); }
                api.render_uniform(&format!("u_shv{i}"), &p10_t4(hd, 0.0));
            }
            let bm = if alive && sh.gk("beam").is_some() { sh.gk("beam") } else { V::None };
            let u = if bm.is_none() { tup![0.0, 0.0, 0.0, 0.0] } else { tup![bm.at(0).f(), bm.at(1).f(), bm.at(2).f(), 1.0] };
            api.render_uniform(&format!("u_bm{i}"), &u);
        }
        let pb = if w.gk("sim").is_some() && w.gk("ids").contains_str(PLAYER) && w.gk("ships").g(PLAYER).og("laser").truthy() {
            self._PLAYER.gk("beam")
        } else { V::None };
        api.render_uniform("u_cockpit", &V::F(if self.CAM_MODE == "cockpit" || self.CAM_MODE == "pilot" { 1.0 } else { 0.0 }));
        if w.gk("sim").is_some() && w.gk("ids").contains_str(PLAYER) {
            let a = self._pp(&w, &V::s(PLAYER)).vxyz();
            let b = self.part(&w, 0).vxyz();
            let pv = np::sub3(a, b);
            api.render_uniform("u_pvel", &p10_t4(pv, np::norm3(pv) * HUD_KMS));
        }
        let pm = self._PLAYER.gk("mode");
        let pmi = PLAYER_MODES.iter().position(|m| pm.str_eq(m)).unwrap_or_else(|| panic!("ValueError: {} is not in list", pm.repr()));
        api.render_uniform("u_pmode", &tup![pmi as f64, if self._PLAYER.gk("cant_hold").truthy() { 1.0 } else { 0.0 },
                                            if self._PLAYER.gk("burning").truthy() { 1.0 } else { 0.0 }, 0.0]);
        let lk = if self.CAM_MODE == "cockpit" && self._FLY.gk("on").truthy() { self._FLY.gk("lock") } else { V::None };
        if lk.is_some() && w.gk("sim").is_some() && w.gk("ids").contains(&lk) {
            let q = self._pp(&w, &lk).pt();
            api.render_uniform("u_plock", &tup![q.x, q.y, q.z, if self._FLY.gk("form").truthy() { 2.0 } else { 1.0 }]);
            api.render_uniform("u_plockR", &V::F(q.r));
        } else {
            api.render_uniform("u_plock", &tup![0.0, 0.0, 0.0, 0.0]);
            api.render_uniform("u_plockR", &V::F(0.0));
        }
        let u = if pb.is_none() { tup![0.0, 0.0, 0.0, 0.0] } else { tup![pb.at(0).f(), pb.at(1).f(), pb.at(2).f(), 1.0] };
        api.render_uniform("u_pb", &u);
        let hn = V::list(B.iter().skip(1).take(4).map(|b| b.at(0)).collect());
        self.hud_uniforms(api, &w, &hn, &u_canvas);
        if pb.is_some() {
            let xp = self._pp(&w, &V::s(PLAYER)).xyz();
            for (nmw, side) in [("u_pwL", -1.0f64), ("u_pwR", 1.0f64)] {
                let prt = self._PLAYER.gk("rt").v3();
                let pup = self._PLAYER.gk("up").v3();
                let pfw = self._PLAYER.gk("fw").v3();
                let wg = np::add3(np::sub3(np::add3(xp, np::scale3(prt, side * PLAYER_WING[0])), np::scale3(pup, PLAYER_WING[1])),
                                  np::scale3(pfw, PLAYER_WING[2]));
                api.render_uniform(nmw, &p10_t4(wg, 1.0));
            }
        }
        let ids = w.gk("ids");
        let nk: Vec<V> = w.gk("nukes").iter_vec().into_iter().filter(|nm| ids.contains(nm)).take(4).collect();
        for j in 0..4 {
            if j < nk.len() {
                let q = self._pp(&w, &nk[j]).xyz();
                api.render_uniform(&format!("u_nk{j}"), &p10_t4(q, 1.0));
            } else {
                api.render_uniform(&format!("u_nk{j}"), &tup![0.0, 0.0, 0.0, 0.0]);
            }
        }
        let tnow = if w.gk("sim").is_some() { self.sim_t(&w) } else { 0.0 };
        let fl = w.gk("flash");
        let mut fs = [0.0f64; 4];
        for j in 0..4 {
            if j < fl.len() && tnow - fl.at(j as i64).at(1).f() < FLASH_SIM {
                let e = fl.at(j as i64);
                let q = e.at(0);
                api.render_uniform(&format!("u_fx{j}"), &tup![q.at(0).f(), q.at(1).f(), q.at(2).f(), (tnow - e.at(1).f()) / FLASH_SIM]);
                fs[j] = np::pymin(1.0, (e.at(2).f() / J_NUKE_MAX * 0.3).sqrt() + 0.3);
            } else {
                api.render_uniform(&format!("u_fx{j}"), &tup![0.0, 0.0, 0.0, -1.0]);
            }
        }
        api.render_uniform("u_fxs", &tup![fs[0], fs[1], fs[2], fs[3]]);

        // ---- periodic log
        if s.gk("itime").f() >= s.gk("t_log").f() {
            s.set("t_log", s.gk("itime").f() + LOG_S);
            if w.gk("sim").is_some() {
                self.p10_log_block(&w, &B, st);
            }
        }
        V::None
    }

    /// the LOG_S status lines of step() (only with a live sim)
    fn p10_log_block(&mut self, w: &V, B: &[V], st: V3) {
        let E = self.energy(w).f();
        let L = self.ang_mom(w).v3();
        let e0 = w.gk("E0").f();
        let dE = (E + w.gk("E_heat").f() - w.gk("E_self").f() - w.gk("E_ext").f() + w.gk("E_grain").f() - e0) / e0.abs();
        let bm: Vec<f64> = B.iter().skip(1).map(|b| b.at(3).f()).collect();
        let mass_now = B[0].at(3).f() + np::py_sum(&bm) + w.gk("ring_mass").f() - w.get_or("ring_in", 0.0).f()
            + w.get_or("mass_out", 0.0).f();
        let mt0 = w.gk("mass_total0").f();
        let dM = (mass_now - mt0) / mt0;
        let sq = |x: V3| -> f64 { let d = np::sub3(x, st); np::np_sum(&[d[0].powf(2.0), d[1].powf(2.0), d[2].powf(2.0)]) };
        let alive: Vec<String> = B.iter().skip(1).map(|b| {
            format!("{} r {} T {}", b.at(0).pystr(), pyfmt::fmt(sq(b.at(1).v3()).sqrt(), ".2f"), pyfmt::fmt(b.at(4).f(), ".2f"))
        }).collect();
        if w.g("ring_cells").is_some() {
            let mut rp: Vec<String> = Vec::new();
            for b in B.iter().skip(1) {
                let d2 = sq(b.at(1).v3());
                let ra = np::norm3(self.ring_acc(w, &b.at(1)).v3());
                rp.push(format!("{} {} %", b.at(0).pystr(), pyfmt::fmt(100.0 * ra / (B[0].at(3).f() / np::pymax(d2, 1e-9)), ".2f")));
            }
            let rc1 = w.gk("ring_cells").at(1);
            let ncell = rc1.len();
            let msum = np::np_sum(&rc1.fvec());
            self.eprint(format!("ringbox: ring pull vs the star's pull: {} | grid cells {} mass {}", rp.join(", "), ncell, pyfmt::fmt(msum, ".2e")));
        }
        let star_mode_nm = self.p10_star_mode_name(w.get_or("star_mode", 0).i());
        self.eprint(format!(
            "ringbox: t {} | energy error (hand/walls/heat booked) {} | |L| {} (start {}, lift input {}) | mass error {} | star at ({}, {}, {}) lum {} spot {} mode {} | walls {} merges {} | {}",
            pyfmt::fmt(self.sim_t(w), ".1f"), pyfmt::fmt(dE, "+.1e"), pyfmt::fmt(np::norm3(L), ".5f"),
            pyfmt::fmt(np::norm3(w.gk("L0").v3()), ".5f"), pyfmt::fmt(np::norm3(w.gk("L_ext").v3()), ".5f"),
            pyfmt::fmt(dM, "+.1e"), pyfmt::fmt(st[0], "+.5f"), pyfmt::fmt(st[1], "+.5f"), pyfmt::fmt(st[2], "+.5f"),
            pyfmt::fmt(w.get_or("star_lum", 1.0).f(), ".3f"), pyfmt::fmt(w.get_or("star_spot", 0.0).f(), ".2f"),
            star_mode_nm, w.gk("n_wall").pystr(), w.gk("n_merge").pystr(), alive.join("; ")));
        let tm = w.gk("team");
        let fdl = w.g("feed");
        let job: String = if w.g("herd").truthy() {
            format!("herding the star ({} charges)", w.gk("herd").gk("shots").pystr())
        } else if fdl.truthy() {
            let mut j = format!("RING FEED{} {}", if fdl.g("retro").truthy() { " (retro)" } else { "" }, fdl.gk("phase").pystr());
            if fdl.g("imp").truthy() {
                j += &format!(" ({} -> {})", fdl.gk("imp").pystr(), fdl.gk("tgt").pystr());
            }
            j
        } else if w.gk("ids").contains(&tm.gk("target")) {
            let se = self.size_err(w, &tm.gk("target")).f();
            format!("on {} (size {} % off)", tm.gk("target").pystr(), pyfmt::fmt(se * 100.0, ".2f"))
        } else if w.g("race").truthy() && w.gk("race").gk("phase").str_eq("go") {
            let race = w.gk("race");
            let mut best: Option<V> = None;
            for r in race.gk("ships").values() {
                let l = r.gk("lap");
                best = Some(match best {
                    None => l,
                    Some(b) => if crate::value::py_cmp(&l, &b) == std::cmp::Ordering::Greater { l } else { b },
                });
            }
            let best = best.expect("ValueError: max() arg is an empty sequence");
            let lap = p10_addi(&best, 1);
            let sc = race.gk("score");
            format!("racing lap {} (score {}-{})", lap.pystr(), sc.gk("ship0").pystr(), sc.gk("ship1").pystr())
        } else if w.g("race").truthy() {
            "lining up for a race".into()
        } else {
            "idle".into()
        };
        let mass0 = w.gk("mass0");
        let masses: Vec<String> = B.iter().skip(1).map(|b| {
            let m = b.at(3).f();
            let m0 = mass0.get_or(b.at(0), b.at(3)).f();
            format!("{} {}%", b.at(0).pystr(), pyfmt::fmt(m / m0 * 100.0, ".0f"))
        }).collect();
        let ships = w.gk("ships");
        let mut lasers: i64 = 0;
        for n in SHIPS {
            lasers += ships.gk(*n).gk("laser").i();
        }
        let ring_mass = w.gk("ring_mass").f();
        let rf = w.get_or("ring_frac", 1.0).f();
        self.eprint(format!(
            "ringbox: ships {} | lasers {} | nukes {} ({} missed) | wrecks {} | moon mass {} | ring mass {} ({} grains) | refills {} | flares {} | RING {} % (retro {} %) stir {} % (PR drag; {} fell into the star; debris placed {}, dust {}, out past the walls {}; farming {})",
            job, lasers, w.gk("n_nuke").pystr(), w.gk("n_miss").pystr(), w.gk("n_wreck").pystr(), masses.join(", "),
            pyfmt::fmt(ring_mass, ".2e"), (ring_mass / GRAIN_MASS).trunc() as i64, w.gk("n_refill").pystr(),
            w.get_or("n_flare", 0).pystr(), pyfmt::fmt(rf * 100.0, ".1f"),
            pyfmt::fmt(100.0 * w.get_or("ring_retro", 0.0).f() / np::pymax(rf, 1e-6), ".0f"),
            pyfmt::fmt(w.get_or("ring_stir", 0.0).f() * 100.0, ".1f"), pyfmt::fmt(w.get_or("ring_in_star", 0.0).f(), ".2e"),
            w.get_or("ring_placed", 0).pystr(), pyfmt::fmt(w.get_or("dust", 0.0).f(), ".1e"),
            pyfmt::fmt(w.get_or("ring_out", 0.0).f(), ".1e"), if w.get_or("farm_on", true).truthy() { "on" } else { "OFF" }));
        let md = w.g("mode");
        let in_dual = matches!(&md, V::S(x) if DUAL_KINDS.contains(&&**x));
        if in_dual && w.g("rad_prof").is_some() {
            let rp = w.gk("rad_prof");
            let (rc_, dd_, ff_) = (rp.at(0).fvec(), rp.at(1).fvec(), rp.at(2).fvec());
            let mut cells: Vec<String> = Vec::new();
            // np.arange(1.0, 3.21, 0.1): start + i * ((start + step) - start)
            let (a0, stop, stp) = (1.0f64, 3.21f64, 0.1f64);
            let n = ((stop - a0) / stp).ceil() as usize;
            let delta = (a0 + stp) - a0;
            for i in 0..n {
                let r0_ = if i == 0 { a0 } else if i == 1 { a0 + stp } else { a0 + i as f64 * delta };
                let hi = r0_ + 0.1;
                let mut prod_r = Vec::new();
                let mut prod_p = Vec::new();
                for k in 0..rc_.len() {
                    if rc_[k] >= r0_ && rc_[k] < hi {
                        prod_r.push(dd_[k] * ff_[k]);
                        prod_p.push(dd_[k] * (1.0 - ff_[k]));
                    }
                }
                if !prod_r.is_empty() {
                    let dr_ = np::np_mean(&prod_r);
                    let dp_ = np::np_mean(&prod_p);
                    cells.push(format!("{}:{}/{}", pyfmt::fmt(r0_, ".1f"), pyfmt::fmt(dr_, ".2f"), pyfmt::fmt(dp_, ".2f")));
                }
            }
            self.eprint(format!("ringbox: PROFILE retro/pro {}", cells.join(" ")));
        }
        let ps = self.pair_state(w);
        if ps.is_some() {
            self.eprint(format!(
                "ringbox: horseshoe {}+{}: C {} (mode {}, target {}-{}), {} deg apart, da {}, mean distance {}",
                PAIR[0], PAIR[1], pyfmt::fmt(ps.at(0).f(), ".3f"), w.get_or("mode", MODE_NORMAL).pystr(),
                pyfmt::fmt(w.get_or("mode_c_lo", PAIR_C_LO).f(), ".2f"), pyfmt::fmt(w.get_or("mode_c_hi", PAIR_C_HI).f(), ".2f"),
                pyfmt::fmt(np::degrees(ps.at(1).f()), ".0f"), pyfmt::fmt(ps.at(2).f(), "+.4f"), pyfmt::fmt(ps.at(3).f(), ".4f")));
        }
    }
}
