#![allow(unused_imports, unused_variables, unused_mut, unreachable_code)]
use crate::rb::{Api, Rb};
use crate::value::{Arr, V, V3};
use crate::consts::*;
use crate::np;
use crate::pyfmt;
use crate::{dict, list, tup};

// ---------------------------------------------------------------- private helpers (p01_)
/// `x in ("a", "b", ...)` for a V against string constants
fn p01_in(x: &V, xs: &[&str]) -> bool { xs.iter().any(|s| x.str_eq(s)) }
/// w["log"].append(msg)
fn p01_log(w: &V, msg: String) { w.gk("log").push(V::from(msg)); }
/// np.array(x, dtype=float): a NEW float64 array with x's shape
fn p01_farray(x: &V) -> V {
    match x {
        V::A(a) => { let a = a.borrow(); V::arr(Arr { dtype: "f8", shape: a.shape.clone(), data: a.data.clone() }) }
        _ => V::arr1(x.fvec()),
    }
}
/// np.asarray(x, dtype=float): the same object when it already is a float64 array
fn p01_asarray(x: &V) -> V {
    if let V::A(a) = x { if a.borrow().dtype == "f8" { return x.clone(); } }
    p01_farray(x)
}
/// 2026-11-21 POLAR SENSE: w.get("polar_sense") == -1
fn p01_sense_neg(w: &V) -> bool { let s = w.g("polar_sense"); s.is_some() && s.f() == -1.0 }
/// np.maximum / np.minimum of two floats (NaN propagates)
fn p01_npmax(a: f64, b: f64) -> f64 { if a.is_nan() || b.is_nan() { f64::NAN } else if a >= b { a } else { b } }
fn p01_npmin(a: f64, b: f64) -> f64 { if a.is_nan() || b.is_nan() { f64::NAN } else if a <= b { a } else { b } }
/// np.clip(x, lo, hi) = minimum(maximum(x, lo), hi)
fn p01_npclip(x: f64, lo: f64, hi: f64) -> f64 { p01_npmin(p01_npmax(x, lo), hi) }
/// ndarray.max() (NaN propagates)
fn p01_npmaxall(a: &[f64]) -> f64 {
    let mut m = a[0];
    for x in &a[1..] { if m.is_nan() { break; } if x.is_nan() || *x > m { m = *x; } }
    m
}
/// _rot(v, axis, ang) on typed vectors
fn p01_rot(v: V3, axis: V3, ang: f64) -> V3 {
    let (c, sn) = (ang.cos(), ang.sin());
    np::add3(np::add3(np::scale3(v, c), np::scale3(np::cross3(axis, v), sn)),
             np::scale3(np::scale3(axis, np::dot3(axis, v)), 1.0 - c))
}
/// _ease on typed vectors (prev None -> a copy of want)
fn p01_ease(prev: Option<V3>, want: V3, dt: f64, tau: f64) -> V3 {
    match prev {
        None => want,
        Some(p) => { let k = 1.0 - (-dt / tau).exp(); np::add3(p, np::scale3(np::sub3(want, p), k)) }
    }
}
fn p01_opt3(v: &V) -> Option<V3> { if v.is_none() { None } else { Some(v.v3()) } }
/// Python float(str) for an already stripped text (underscores between digits allowed, like CPython)
fn p01_pyfloat(t: &str) -> Option<f64> {
    if t.contains('_') {
        let b: Vec<char> = t.chars().collect();
        for (i, c) in b.iter().enumerate() {
            if *c == '_' && !(i > 0 && i + 1 < b.len() && b[i - 1].is_ascii_digit() && b[i + 1].is_ascii_digit()) { return None; }
        }
        return t.replace('_', "").parse::<f64>().ok();
    }
    t.parse::<f64>().ok()
}

impl Rb {
    /// `def _cross(a, b):`  (reference line 62)
    /// 3-vector cross product without numpy's generic overhead (np.cross was 60 % of a ship job's CPU, 2026-10-23).
    pub fn _cross(&mut self, a: &V, b: &V) -> V {
        V::from(np::cross3(a.v3(), b.v3()))
    }

    /// `def _load_skin():`  (reference line 108)
    pub fn _load_skin(&mut self) -> V {
        let n = self.STAR_MODES.len() as i64;
        match std::fs::read_to_string(SKIN_FILE()) {
            Ok(t) => match t.trim().parse::<i64>() {
                Ok(k) => V::I(0.max((n - 1).min(k))),
                Err(_) => V::I(0),
            },
            Err(_) => V::I(0),
        }
    }

    /// `def _save_skin(k):`  (reference line 115)
    pub fn _save_skin(&mut self, k: &V) -> V {
        let f = SKIN_FILE();
        let p = std::path::Path::new(&f);
        if let Some(d) = p.parent() { if std::fs::create_dir_all(d).is_err() { return V::None; } }
        let tmp = format!("{f}.tmp");
        if std::fs::write(&tmp, k.i().to_string()).is_err() { return V::None; }
        let _ = std::fs::rename(&tmp, &f);
        V::None
    }

    /// `def _tag(nm):`  (reference line 132)
    /// 1..3 = moons A B C, 4 = the feed moon (or any other moon), 5 = the star's own plasma.
    pub fn _tag(&mut self, nm: &V) -> V {
        if nm.str_eq("star") {
            return V::I(5);
        }
        TAG_OF().get_or(nm.clone(), V::I(4))
    }

    /// `def _is_moon(w, nm):`  (reference line 185)
    pub fn _is_moon(&mut self, w: &V, nm: &V) -> V {
        V::B(nm.is_some() && w.gk("ids").contains(nm) && self.kind(nm).str_eq("moon"))
    }

    /// `def mass_target(nm):`  (reference line 189)
    /// 2026-10-24: a slot's DESIGN mass (MOONS); a refilled / swollen moon is trimmed back to it.
    pub fn mass_target(&mut self, nm: &V) -> V {
        for m in MOONS {
            if nm.str_eq(m.0) { return V::F(m.2); }
        }
        V::None
    }

    /// `def cam_list(w):`  (reference line 194)
    /// 2026-10-24: the dpad's camera cycle -> [(label, ride target or None)]: normal, portrait, ship A, ship B, every
    /// live moon, the sun cam. A ride target is a body name, or "sun" for the sun cam.
    pub fn cam_list(&mut self, w: &V) -> V {
        let out = list![tup!["normal", V::None], tup!["portrait", V::None], tup!["RIDE ship A", "ship0"],
                        tup!["RIDE ship B", "ship1"]];
        let ids = if w.g("sim").is_some() { w.gk("ids").iter_vec() } else { vec![] };
        for nm in ids {
            if self.kind(&nm).str_eq("moon") {
                out.push(tup![format!("SIT on {}", nm.pystr()), nm.clone()]);
            }
        }
        out.push(tup!["SUN through ship B", "sun"]);
        out.push(tup!["COCKPIT", "cockpit"]);
        out.push(tup!["RIDE", "pilot"]);                     // 2026-11-21 AUTOPILOT: first person while the pilot flies
        out
    }

    /// `def _dz(v):`  (reference line 206)
    pub fn _dz(&mut self, v: &V) -> V {
        if v.f().abs() < FREE_DEAD { V::F(0.0) } else { V::F(v.f()) }
    }

    /// `def free_engage(ro, fw):`  (reference line 210)
    /// Start the free camera from the pose the screen shows right now.
    pub fn free_engage(&mut self, ro: &V, fw: &V) -> V {
        self._FREE.set("ro", p01_farray(ro));
        self._FREE.set("yaw", V::F(fw.at(1).f().atan2(fw.at(0).f())));
        self._FREE.set("pitch", V::F(np::pymax(-1.0, np::pymin(1.0, fw.at(2).f())).asin()));
        V::None
    }

    /// `def free_update(mx, my, lx, ly, climb, dt):`  (reference line 217)
    pub fn free_update(&mut self, mx: &V, my: &V, lx: &V, ly: &V, climb: &V, dt: &V) -> V {
        let dt = dt.f();
        let yaw = self._FREE.gk("yaw").f() - lx.f() * FREE_LOOK * dt;
        self._FREE.set("yaw", V::F(yaw));
        let pitch = np::pymax(-1.5, np::pymin(1.5, self._FREE.gk("pitch").f() + ly.f() * FREE_LOOK * dt));
        self._FREE.set("pitch", V::F(pitch));
        let (fw, rt, _) = self.p01_free_basis();
        let ro0 = self._FREE.gk("ro").v3();
        let mv = np::scale3(np::scale3(np::add3(np::scale3(fw, my.f()), np::scale3(rt, mx.f())), FREE_MOVE), dt);
        let ro = np::add3(np::add3(ro0, mv), [0.0, 0.0, climb.f() * FREE_STEP]);
        let lim = CAM_D * 1.5;
        let ro = [p01_npclip(ro[0], -lim, lim), p01_npclip(ro[1], -lim, lim), p01_npclip(ro[2], -lim, lim)];
        self._FREE.set("ro", V::from(ro));
        V::None
    }

    fn p01_free_basis(&mut self) -> (V3, V3, V3) {
        let (y, p) = (self._FREE.gk("yaw").f(), self._FREE.gk("pitch").f());
        let fw = [p.cos() * y.cos(), p.cos() * y.sin(), p.sin()];
        let rt = np::cross3(fw, [0.0, 0.0, 1.0]);
        let rt = np::div3(rt, np::pymax(np::norm3(rt), 1e-9));
        (fw, rt, np::cross3(rt, fw))
    }

    /// `def free_basis():`  (reference line 225)
    pub fn free_basis(&mut self) -> V {
        let (fw, rt, up) = self.p01_free_basis();
        tup![fw, rt, up]
    }

    /// `def cam_fov():`  (reference line 233)
    /// (the phone brain wraps it: Rb::fov_hook returns Some(fov) while its gyro cam is on, None = this desktop rule)
    pub fn cam_fov(&mut self) -> V {
        if let Some(h) = self.fov_hook.take() {
            let r = h(self);
            self.fov_hook = Some(h);
            if let Some(f) = r { return V::F(f); }
        }
        self.cam_fov_desktop()
    }

    /// the original sim.py cam_fov body (the phone brain's wrapper falls back to it)
    pub fn cam_fov_desktop(&mut self) -> V {
        V::F(if self.CAM_MODE == "cockpit" || self.CAM_MODE == "pilot" { COCKPIT_FOV }
             else if self.CAM_MODE == "ride" || self.CAM_MODE == "free" { RIDE_FOV } else { CAM_FOV })
    }

    /// `def hud_on():`  (reference line 268)
    pub fn hud_on(&mut self) -> V {
        if self._HUD.gk("on").is_none() {
            match std::fs::read_to_string(HUD_FILE()) {
                Ok(t) => {
                    let f: Vec<&str> = t.split_whitespace().collect();
                    self._HUD.set("on", V::B(!f.is_empty() && f[0] == "1"));
                    if f.len() >= 3 {
                        match (p01_pyfloat(f[1]), p01_pyfloat(f[2])) {
                            (Some(a), Some(b)) => self._HUD.set("pos", tup![a, b]),
                            _ => self._HUD.set("on", V::B(false)),   // ValueError
                        }
                    }
                }
                Err(_) => self._HUD.set("on", V::B(false)),
            }
        }
        self._HUD.gk("on")
    }

    /// `def _hud_write():`  (reference line 280)
    pub fn _hud_write(&mut self) -> V {
        let f = HUD_FILE();
        if let Some(d) = std::path::Path::new(&f).parent() { if std::fs::create_dir_all(d).is_err() { return V::None; } }
        let pos = self._HUD.gk("pos");
        let txt = format!("{}{}\n", if self._HUD.gk("on").truthy() { "1" } else { "0" },
                          if pos.is_none() { String::new() } else {
                              format!(" {} {}", pyfmt::fmt(pos.at(0).f(), ".0f"), pyfmt::fmt(pos.at(1).f(), ".0f"))
                          });
        let _ = std::fs::write(&f, txt);
        V::None
    }

    /// `def _hud_rect(canvas, big=False):`  (reference line 293)
    /// (x0, y0, W, H) of the HUD block in canvas px -- the same layout maths as minimap_hud.glsl.
    pub fn _hud_rect(&mut self, canvas: &V, big: &V) -> V {
        let (cw, ch) = (canvas.at(0).f(), canvas.at(1).f());
        let big = big.truthy();
        let S = (if big { self.HUD_SIZE_FREE } else { self.HUD_SIZE }) * np::pymin(cw, ch);
        let W = 2.0 * S + 0.04 * S;
        let H = S + 0.04 * S + 28.0 * W / 120.0;
        if big {
            if self._HUD.g("menu").is_some() {               // 2026-11-21 MAP MENU: the block at the top, the list below it
                let top = match self.HUD_MENU_TOP { Some(t) => t, None => 0.5 * (ch - 0.5625 * ch) + 20.0 };
                return tup![0.5 * (cw - W), ch - top - (FREE_CHIP_H + 1.0) * W / 120.0 - H, W, H];
            }
            return tup![0.5 * (cw - W), 0.5 * (ch - H), W, H];
        }
        let pos = self._HUD.gk("pos");
        if pos.is_some() {
            return tup![pos.at(0), pos.at(1), W, H];
        }
        let pp = self._hud_pad(canvas);
        let (px, py) = (pp.at(0).f(), pp.at(1).f());
        let x0 = if self.HUD_CORNER.0 > 0.5 { cw - px - W } else { px };
        let y0 = if self.HUD_CORNER.1 > 0.5 { ch - py - H } else { py };
        tup![x0, y0, W, H]
    }

    /// `def hud_drag(w, xy, held, canvas):`  (reference line 309)
    /// MOUSE GRAB on the HUD (2026-10-26, user): a press inside the block picks it up, it follows the cursor, release =
    /// saved. True while the HUD has the mouse (the grab of moons / the ring plow then stays out of it).
    pub fn hud_drag(&mut self, w: &V, xy: &V, held: &V, canvas: &V) -> V {
        let d = self._HUD.gk("drag");
        if !self.hud_on().truthy() {
            self._HUD.set("drag", V::None);
            return V::B(false);
        }
        let r = self._hud_rect(canvas, &V::B(false));
        let (x0, y0, W, H) = (r.at(0).f(), r.at(1).f(), r.at(2).f(), r.at(3).f());
        let held = held.truthy();
        let (x, y) = (xy.at(0).f(), xy.at(1).f());
        if held && d.is_none() {
            if x0 <= x && x <= x0 + W && y0 <= y && y <= y0 + H {
                self._HUD.set("drag", tup![x - x0, y - y0]);
                return V::B(true);
            }
            self._HUD.set("drag", V::B(false));                 // the press began elsewhere: not ours until released
            return V::B(false);
        }
        if held && d.truthy() {
            let (cw, ch) = (canvas.at(0).f(), canvas.at(1).f());
            self._HUD.set("pos", tup![np::pymin(np::pymax(x - d.at(0).f(), 0.0), cw - W),
                                      np::pymin(np::pymax(y - d.at(1).f(), 0.0), ch - H)]);
            return V::B(true);
        }
        if !held && d.is_some() {
            self._HUD.set("drag", V::None);
            if d.truthy() {
                self._hud_write();
                let pos = self._HUD.gk("pos");
                p01_log(w, format!("HUD moved to ({}, {}) px", pyfmt::fmt(pos.at(0).f(), ".0f"),
                                   pyfmt::fmt(pos.at(1).f(), ".0f")));
                return V::B(true);
            }
        }
        V::B(false)
    }

    /// `def hud_toggle(w):`  (reference line 336)
    pub fn hud_toggle(&mut self, w: &V) -> V {
        let on = !self.hud_on().truthy();
        self._HUD.set("on", V::B(on));
        self._HUD.set("t", V::F(-1e9));
        self._HUD.set("menu", V::None);                       // 2026-11-21 MAP MENU: the HUD button closes it too
        self._hud_write();
        p01_log(w, format!("HUD {}", if on { "on" } else { "off" }));
        V::None
    }

    /// `def free_map_small(w, why):` 2026-11-22 FREE MAP BACK: FREE's big map -> the small one, the goals stay held
    /// (free_map off, the menu closed, the HUD on: the small map IS the HUD)
    pub fn free_map_small(&mut self, w: &V, why: &str) {
        w.set("free_map", false);
        self._HUD.set("menu", V::None);
        if !self.hud_on().truthy() {
            self._HUD.set("on", V::B(true));
            self._hud_write();
        }
        self._HUD.set("t", V::F(-1e9));
        p01_log(w, format!("FREE: map small ({why}) -- goals still held"));
    }

    /// `def hud_button(w):` the HUD button (phone notification, desktop remote / pad "HUD"): FREE with its big map open
    /// -> the small map; otherwise the HUD on / off. true = shrunk.
    pub fn hud_button(&mut self, w: &V) -> bool {
        if w.g("sim").is_some() && w.g("mode").str_eq(MODE_FREE) && w.get_or("free_map", true).truthy() {
            self.free_map_small(w, "HUD button");
            return true;
        }
        self.hud_toggle(w);
        false
    }

    /// `def _hud_text(w):`  (reference line 343)
    /// Three 20-char lines: mode + lock / phase; ring + the brain's job (or the phone's pending pick); moon masses.
    pub fn _hud_text(&mut self, w: &V) -> V {
        let md = w.get_or("mode", MODE_NORMAL);
        if md.str_eq(MODE_FREE) {                                // 2026-11-08 FREE MODE: the editor's own three lines
            return self._free_hud_text(w);
        }
        let names = HUD_NAMES();
        let mut l1: String = names.get_or(md.clone(), V::from(md.pystr().to_uppercase())).pystr();
        let f = { let f = w.g("form"); if f.truthy() { f } else { V::new_dict() } };
        if p01_in(&md, TRACK_MODES) && f.g("lock").truthy() {
            l1 += " LOCK";
        } else if p01_in(&md, STAR_KINDS) {
            let st0 = { let s = w.g("star"); if s.truthy() { s } else { V::new_dict() } };
            let v = if p01_in(&md, DUAL_KINDS) && st0.g("phase").str_eq("hold") && st0.g("stage").truthy() {
                st0.g("stage")
            } else {
                st0.get_or("phase", "")
            };
            l1 += " ";
            l1 += &v.pystr().to_uppercase();
        } else if md.str_eq(MODE_ROSETTE) && w.g("rosette").og("phase").str_eq("lock") {
            l1 += " LOCK";
        }
        if w.g("mode_trim").truthy() {
            l1 += " TRIM";
        }
        if self.SIM_SPEED != 1.0 {                                // SIM SPEED (2026-11-05)
            let head: String = l1.chars().take(14).collect();
            l1 = head + &format!(" {}X", pyfmt::fmt(self.SIM_SPEED, "g")).replace("0.", ".");
        }
        let bj = w.g("brain_job");
        let tm = w.gk("team");
        let job: String;
        let hp = w.g("hud_pick");
        if hp.truthy() {
            job = format!("PICK {}", names.get_or(hp.clone(), V::from(hp.pystr().to_uppercase())).pystr());
        } else if self.ringbrain_active().truthy() {
            job = format!("AI {}", if bj.is_none() { "RULES".to_string() } else {
                let b1 = bj.at(1);
                (bj.at(0).pystr() + &(if b1.truthy() { format!(" {}", b1.pystr()) } else { String::new() })).to_uppercase()
            });
        } else {
            job = if tm.g("target").truthy() {
                let m = tm.g("mode");
                let m = if m.truthy() { m } else { V::s("") };
                format!("TEAM {} {}", m.pystr().to_uppercase(), tm.gk("target").pystr())
            } else { "TEAM IDLE".to_string() };
        }
        let l2: String;
        let sv = self._SAVE_HUD.g("text");
        if sv.truthy() {                                         // SAVE STATES (2026-11-04): the remote's pick / last save
            l2 = sv.pystr().chars().take(20).collect();
        } else if p01_in(&md, DUAL_KINDS) && !w.g("hud_pick").truthy() {
            let rf = w.get_or("ring_frac", 1.0).f();
            l2 = format!("RING {}% ", pyfmt::fmt(100.0 * rf, ".0f")) + &(if md.str_eq(MODE_POLAR) {
                format!("POLAR{} {}%", if p01_sense_neg(w) { "-" } else { "+" },   // 2026-11-21 POLAR SENSE
                        pyfmt::fmt(100.0 * w.get_or("ring_polar_dom", 0.0).f() / np::pymax(rf, 1e-6), ".0f"))
            } else {
                format!("RETRO {}%", pyfmt::fmt(100.0 * w.get_or("ring_retro", 0.0).f() / np::pymax(rf, 1e-6), ".0f"))
            });
        } else {
            l2 = format!("RING {}% {}", pyfmt::fmt(100.0 * w.get_or("ring_frac", 1.0).f(), ".0f"), job);
        }
        let mut ms: Vec<String> = vec![];
        let ids = w.gk("ids");
        for m in MOONS {
            let nm = m.0;
            if ids.contains_str(nm) && m.2 != 0.0 {
                let pm = self._pp(w, &V::s(nm)).pt().m;
                ms.push(format!("{nm}{}", pyfmt::fmt(pm / m.2 * 100.0, "4.0f")));
            } else {
                ms.push(format!("{nm}   -"));
            }
        }
        list![l1, l2, ms.join(" ")]
    }

    /// `def _hud_goals(w):`  (reference line 389)
    /// Goal orbit per slot A/B/C as (a P, e), (b Q, on): the formation's conic, else the slot's target circle.
    /// NOTE: Python wraps goal_sheet in `except Exception: sheet = {}`; here a failure of goal_sheet is a panic.
    pub fn _hud_goals(&mut self, w: &V) -> V {
        let out = V::list(vec![]);
        let md = w.get_or("mode", MODE_NORMAL);
        let sheet = if w.gk("sim").is_some() { self.ringbrain_goal_sheet(&V::None, w).gk("slots") } else { V::new_dict() };
        for nm in ["A", "B", "C"] {
            let mut g = V::None;
            if w.gk("ids").contains_str(nm) {
                if p01_in(&md, TRACK_MODES) {
                    g = self._form_goal(w, &V::s(nm), &V::None).at(0);
                }
                if g.is_none() && sheet.get_or(nm, V::new_dict()).g("a").truthy() && !(p01_in(&md, STAR_KINDS) && nm == "C") {
                    g = tup![sheet.gk(nm).gk("a").f(), 0.0, 0.0, 0.0, 0.0];
                }
                if g.is_none() && p01_in(&md, STAR_KINDS) && nm == "C" {   // 2026-11-21: C's star-hold orbit (in its plane)
                    let sg = self._hud_star_goal(w);
                    if sg.is_some() {
                        let a = sg.atf(0);
                        let npl = sg.at(1);
                        let (p, q) = if npl.is_some() {
                            let b = self._plane_basis(&npl);
                            (b.at(0).v3(), b.at(1).v3())
                        } else { ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]) };
                        out.push(tup![tup![p[0] * a, p[1] * a, p[2] * a, 0.0], tup![q[0] * a, q[1] * a, q[2] * a, 1.0]]);
                        continue;
                    }
                }
            }
            if g.is_none() {
                out.push(tup![tup![0.0, 0.0, 0.0, 0.0], tup![0.0, 0.0, 0.0, 0.0]]);
                continue;
            }
            let fr = self._form_frame(&g);
            let (p, q) = (fr.at(0).v3(), fr.at(1).v3());
            let (a, e) = (g.at(0).f(), g.at(1).f());
            let aP = np::scale3(p, a);
            let bQ = np::scale3(q, a * np::pymax(1.0 - e * e, 0.0).sqrt());
            out.push(tup![tup![aP[0], aP[1], aP[2], e], tup![bQ[0], bQ[1], bQ[2], 1.0]]);
        }
        out
    }

    /// `def _hud_star_goal(w):` (2026-11-21) C's goal conic in STAR_KINDS: (a, plane normal or None) while caught / held,
    /// else None (brake / plunge / refill: no goal conic).
    pub fn _hud_star_goal(&mut self, w: &V) -> V {
        let st = { let s = w.g("star"); if s.truthy() { s } else { V::new_dict() } };
        if !p01_in(&st.g("phase"), &["catch", "hold"]) {
            return V::None;
        }
        let sense = st.get_or("sense", -1.0).f();
        let xf = if st.g("dual").truthy() { st.g("xfer") } else { V::None };
        let a = if xf.is_some() {
            xf.f()
        } else if sense < 0.0 {
            let ah = st.g("a_hold");
            if ah.truthy() { ah.f() } else { STAR_HOLD_A }
        } else {
            w.gk("home").get_or("C", 2.55).f()
        };
        let moon = st.get_or("moon", "C");
        tup![a, self._plane_n(w, &moon)]
    }

    /// `def hud_ring_src(rc, d, n):` (2026-11-21 REAL RING) the ring's binned profile for the map.
    pub fn hud_ring_src(&mut self, rc: &[f64], d: &[f64], n: [&[f64]; 3]) {
        self.hud_ring_src = Some((rc.to_vec(), d.to_vec(), [n[0].to_vec(), n[1].to_vec(), n[2].to_vec()]));
    }

    /// `def _hud_ring(w):` (2026-11-21 REAL RING) [(n_x, n_y, n_z, on), densities] for ring 0 (equatorial), 1 (polar).
    pub fn _hud_ring(&mut self, w: &V) -> Vec<([f64; 4], Vec<f64>)> {
        let nb = HUD_RING_NB;
        let (b0, b1) = (RING_BAND[0], RING_BAND[1]);
        let Some((rc, d, n)) = self.hud_ring_src.clone() else {
            let rf = w.get_or("ring_frac", 1.0).f();
            let mut dd = vec![];
            for k in 0..nb {
                let r = b0 + (k as f64 + 0.5) * (b1 - b0) / nb as f64;
                dd.push(if R_IN <= r && r <= R_OUT { rf } else { 0.0 });
            }
            return vec![([0.0, 0.0, 1.0, 1.0], dd), ([0.0, 0.0, 1.0, 0.0], vec![0.0; nb])];
        };
        let m = rc.len();
        let (mut ex, mut ey, mut ez) = (0.0f64, 0.0f64, 0.0f64);
        for flat in [HUD_RING_FLAT, HUD_RING_POLAR] {        // the clearly flat bins; none -> every flat-ish one
            for i in 0..m {
                if d[i] > 0.0 && n[2][i].abs() >= flat {
                    let s = if n[2][i] >= 0.0 { d[i] * rc[i] } else { -d[i] * rc[i] };
                    ex += s * n[0][i];
                    ey += s * n[1][i];
                    ez += s * n[2][i];
                }
            }
            if ex * ex + ey * ey + ez * ez > 0.0 {
                break;
            }
        }
        let mut L = (ex * ex + ey * ey + ez * ez).sqrt();
        if L <= 0.0 {
            ex = 0.0; ey = 0.0; ez = 1.0; L = 1.0;
        }
        let (ex, ey, ez) = (ex / L, ey / L, ez / L);
        let (mut de, mut dp, mut cnt) = (vec![0.0; nb], vec![0.0; nb], vec![0usize; nb]);
        let mut qs: Vec<(f64, f64, f64, f64)> = vec![];
        let hp = 0.5 * std::f64::consts::PI;
        for i in 0..m {
            let c = (n[0][i] * ex + n[1][i] * ey + n[2][i] * ez).abs();
            let sg = if n[0][i] * ex + n[1][i] * ey + n[2][i] * ez >= 0.0 { 1.0 } else { -1.0 };
            let (qx, qy, qz) = (n[0][i] - sg * c * ex, n[1][i] - sg * c * ey, n[2][i] - sg * c * ez);
            let sq = (qx * qx + qy * qy + qz * qz).sqrt();
            let th = np::pymax(0.0, sq.atan2(c) - HUD_RING_DEAD) * hp / (hp - HUD_RING_DEAD);
            let f = th.sin() / (th.sin() + th.cos());
            let j = i * nb / m;
            cnt[j] += 1;
            de[j] += d[i] * (1.0 - f);
            dp[j] += d[i] * f;
            if d[i] > 0.0 && f > 0.0 && sq > 1e-9 {
                qs.push((d[i] * rc[i] * f, qx / sq, qy / sq, qz / sq));
            }
        }
        let de: Vec<f64> = (0..nb).map(|j| de[j] / cnt[j].max(1) as f64).collect();
        let dp: Vec<f64> = (0..nb).map(|j| dp[j] / cnt[j].max(1) as f64).collect();
        let mut out = vec![([ex, ey, ez, 1.0], de)];
        let (mut px, mut py, mut pz) = (0.0f64, 0.0f64, 0.0f64);
        if !qs.is_empty() {
            let mut rf = qs[0];
            for q in &qs {                                   // the heaviest bin's q sets the sign (q is an axis)
                if q.0 > rf.0 { rf = *q; }
            }
            for q in &qs {
                let s = if q.1 * rf.1 + q.2 * rf.2 + q.3 * rf.3 >= 0.0 { q.0 } else { -q.0 };
                px += s * q.1;
                py += s * q.2;
                pz += s * q.3;
            }
        }
        let L = (px * px + py * py + pz * pz).sqrt();
        if L <= 0.0 {
            out.push(([0.0, 0.0, 1.0, 0.0], dp));
        } else {
            let mx = dp.iter().cloned().fold(f64::NEG_INFINITY, |a, b| if b > a { b } else { a });
            out.push(([px / L, py / L, pz / L, if mx > HUD_RING_ON { 1.0 } else { 0.0 }], dp));
        }
        out
    }

    // ---- MAP MENU model (2026-11-21, sim.py): rows, layout, taps
    /// `def hud_menu_lists(slots=None):` the host's save slots (newest first)
    pub fn hud_menu_lists(&mut self, slots: &[String]) {
        self._HUD.set("slots", V::list(slots.iter().map(|s| V::from(s.as_str())).collect()));
        self._HUD.set("t", V::F(-1e9));
    }

    fn _hud_menu_set(&mut self, menu: V) {
        self._HUD.set("menu", menu);
        self._HUD.set("t", V::F(-1e9));
    }

    fn _hud_menu_row_text(label: &str, sub: bool) -> String {
        if sub {
            let l: String = label.chars().take(HUD_MENU_COLS - 2).collect();
            format!("{:<w$}>", l, w = HUD_MENU_COLS - 1)
        } else {
            label.chars().take(HUD_MENU_COLS).collect()
        }
    }

    /// `def _hud_menu_rows(w):` the open page's rows (text, action (kind, arg) or None)
    pub fn _hud_menu_rows(&mut self, w: &V) -> Vec<(String, Option<(String, String)>)> {
        let m = { let x = self._HUD.g("menu"); if x.truthy() { x } else { V::new_dict() } };
        let pg = m.get_or("page", "root").pystr();
        let act = |k: &str, a: &str| Some((k.to_string(), a.to_string()));
        if pg == "root" {
            return vec![(Self::_hud_menu_row_text("MODE", true), act("page", "mode")),
                        (Self::_hud_menu_row_text("CAMERA", true), act("page", "cam")),
                        (Self::_hud_menu_row_text("SAVE", true), act("page", "save")),
                        (Self::_hud_menu_row_text("LOAD", true), act("page", "load")),
                        ("HUD OFF".to_string(), act("hud_off", ""))];
        }
        let head = match pg.as_str() { "mode" => "MODE", "cam" => "CAMERA", "save" => "SAVE", "load" => "LOAD", _ => "" };
        let mut rows: Vec<(String, Option<(String, String)>)> = vec![(format!("< {head}"), act("back", ""))];
        if pg == "mode" {
            let cur = w.get_or("mode", MODE_NORMAL);
            let names = HUD_NAMES();
            for md in HUD_MENU_MODES {
                let nm = names.get_or(*md, V::from(md.to_uppercase())).pystr();
                rows.push((format!("{}{}", if cur.str_eq(md) { "> " } else { "  " }, nm), act("mode", md)));
            }
        } else if pg == "cam" {
            let labs: Vec<String> = match &self.HUD_MENU_CAMS {
                Some(c) => c.clone(),
                None => if w.g("sim").is_some() { self.cam_list(w).iter_vec().iter().map(|c| c.at(0).pystr()).collect() } else { vec![] },
            };
            let cur = self._HUD.g("cam_cur");
            for lb in labs {
                let mark = if cur.str_eq(&lb) { "> " } else { "  " };
                rows.push((format!("{mark}{}", lb.to_uppercase().replace("THROUGH", "VIA")), act("cam", &lb)));
            }
        } else if pg == "save" {
            rows.push(("+ NEW SLOT".to_string(), act("save", "")));
            for s in self._HUD.gk("slots").iter_vec() {
                let s = s.pystr();
                rows.push((format!("  {s}"), act("save", &s)));
            }
        } else if pg == "load" {
            for s in self._HUD.gk("slots").iter_vec() {
                let s = s.pystr();
                rows.push((format!("  {s}"), act("load", &s)));
            }
            if rows.len() == 1 {
                rows.push(("  (NO SLOTS)".to_string(), None));
            }
        }
        rows.truncate(HUD_MENU_ROWS);
        let mut rows: Vec<(String, Option<(String, String)>)> =
            rows.into_iter().map(|(t, a)| (t.to_uppercase().chars().take(HUD_MENU_COLS).collect(), a)).collect();
        let k = m.g("sure");
        if k.is_some() {
            let k = k.i() as usize;
            if k < rows.len() {
                if let Some(a) = rows[k].1.clone() {
                    rows[k].0 = format!("SURE {}", a.1).chars().take(HUD_MENU_COLS).collect::<String>().to_uppercase();
                }
            }
        }
        rows
    }

    /// `def _hud_menu_list(canvas, n):` (x0, top, row height, W) of the list below the big block
    pub fn _hud_menu_list(&mut self, canvas: &V) -> (f64, f64, f64, f64) {
        let r = self._hud_rect(canvas, &V::B(true));
        let (x0, y0, W) = (r.atf(0), r.atf(1), r.atf(2));
        let rh = np::pymin(self.HUD_MENU_ROW * np::pymin(canvas.atf(0), canvas.atf(1)),
                           9.0 * W / (6.0 * HUD_MENU_COLS as f64 + 2.0));
        (x0, y0 - 0.5 * W / 120.0, rh, W)
    }

    /// `def hud_menu_toggle(w):`
    pub fn hud_menu_toggle(&mut self, w: &V) {
        if self._HUD.g("menu").is_none() {
            self._hud_menu_set(dict! {"page" => "root", "sure" => V::None});
            p01_log(w, "MAP MENU open".to_string());
        } else {
            self._hud_menu_set(V::None);
            p01_log(w, "MAP MENU closed".to_string());
        }
    }

    /// `def hud_menu_tap(w, canvas, xy, dry=False):` -> (taken, (kind, arg) or None)
    pub fn hud_menu_tap(&mut self, w: &V, canvas: &V, xy: (f64, f64), dry: bool) -> (bool, Option<(String, String)>) {
        let free_big = w.g("mode").str_eq(MODE_FREE) && w.get_or("free_map", true).truthy();
        if w.g("sim").is_none() || !(self.hud_on().truthy() || free_big) {
            if self._HUD.g("menu").is_some() && !dry {
                self._hud_menu_set(V::None);
            }
            return (false, None);
        }
        let (x, y) = xy;
        let ok = |k: &str, a: &str| Some((k.to_string(), a.to_string()));
        if self._HUD.g("menu").is_none() {
            if free_big {
                // 2026-11-22 FREE MAP BACK: the map + chip row are the editor's, a tap elsewhere shrinks the map
                let r = self._hud_rect(canvas, &V::B(true));
                let (x0, y0, W, H) = (r.atf(0), r.atf(1), r.atf(2), r.atf(3));
                if x0 <= x && x <= x0 + W && y0 <= y && y <= y0 + H + (FREE_CHIP_H + 1.0) * W / 120.0 {
                    return (false, None);
                }
                if !dry {
                    self.free_map_small(w, "tap outside");
                }
                return (true, ok("shrink", ""));
            }
            let r = self._hud_rect(canvas, &V::B(false));
            let (x0, y0, W, H) = (r.atf(0), r.atf(1), r.atf(2), r.atf(3));
            if x0 <= x && x <= x0 + W && y0 <= y && y <= y0 + H {
                if !dry {
                    if w.g("mode").str_eq(MODE_FREE) {          // FREE with its map small: the editor's big map back too
                        w.set("free_map", true);
                    }
                    self.hud_menu_toggle(w);
                }
                return (true, ok("open", ""));
            }
            return (false, None);
        }
        let rows = self._hud_menu_rows(w);
        let (lx, top, rh, W) = self._hud_menu_list(canvas);
        let n = rows.len() as f64;
        if lx <= x && x <= lx + W && top - n * rh <= y && y <= top {
            let i = ((rows.len() - 1) as i64).min(((top - y) / rh) as i64) as usize;
            if dry {
                return (true, ok("row", &i.to_string()));
            }
            let a = rows[i].1.clone();
            return (true, Some(self._hud_menu_do(w, i, a)));
        }
        if free_big {
            let r = self._hud_rect(canvas, &V::B(true));
            let (x0, y0, W, H) = (r.atf(0), r.atf(1), r.atf(2), r.atf(3));
            if x0 <= x && x <= x0 + W && y0 <= y && y <= y0 + H + (FREE_CHIP_H + 1.0) * W / 120.0 {
                return (false, None);
            }
            if !dry {
                self.hud_menu_toggle(w);
                self.free_map_small(w, "tap outside");
            }
            return (true, ok("shrink", ""));
        }
        if !dry {
            self.hud_menu_toggle(w);
        }
        (true, ok("close", ""))
    }

    fn _hud_menu_do(&mut self, w: &V, i: usize, act: Option<(String, String)>) -> (String, String) {
        let m = self._HUD.g("menu");
        let Some((k, arg)) = act else { return ("none".to_string(), String::new()) };
        if k == "page" {
            self._hud_menu_set(dict! {"page" => arg.as_str(), "sure" => V::None});
            return (k, arg);
        }
        if k == "back" {
            self._hud_menu_set(dict! {"page" => "root", "sure" => V::None});
            return (k, arg);
        }
        if (k == "save" || k == "load") && !arg.is_empty() && m.g("sure") != V::I(i as i64) {
            self._hud_menu_set(dict! {"page" => m.g("page"), "sure" => V::I(i as i64)});
            return ("sure".to_string(), arg);
        }
        self._hud_menu_set(V::None);
        let names = HUD_NAMES();
        if k == "mode" {
            let nm = names.get_or(arg.as_str(), arg.as_str()).pystr();
            if w.get_or("mode", MODE_NORMAL).str_eq(&arg) {
                p01_log(w, format!("MAP MENU: {nm} is on already"));
            } else {
                p01_log(w, format!("MAP MENU: MODE {nm}"));
                if arg == MODE_FREE {
                    w.set("free_map", true);
                }
                self.mode_press(w, &V::from(arg.as_str()));
            }
        } else if k == "cam" {
            p01_log(w, format!("MAP MENU: CAMERA {arg}"));
            if self.HUD_MENU_CAMS.is_none() {
                self._HUD.set("cam", arg.as_str());
            }
        } else if k == "hud_off" {
            p01_log(w, "MAP MENU: HUD OFF".to_string());
            if self.hud_on().truthy() {
                self.hud_toggle(w);
            }
            if w.g("mode").str_eq(MODE_FREE) {
                w.set("free_map", false);
            }
        } else {
            p01_log(w, format!("MAP MENU: {} {}", k.to_uppercase(), if arg.is_empty() { "NEW SLOT" } else { arg.as_str() }));
        }
        (k, arg)
    }

    /// `def _hud_pack_row(text):` one menu row -> 4 floats of 4 chars (6 bits each = code - 32)
    pub fn _hud_pack_row(text: &str) -> [f64; 4] {
        let mut t: Vec<char> = text.to_uppercase().chars().take(HUD_MENU_COLS).collect();
        while t.len() < HUD_MENU_COLS { t.push(' '); }
        let mut out = [0.0; 4];
        for f in 0..HUD_MENU_COLS / 4 {
            let mut v: i64 = 0;
            for c in 0..4 {
                let o = t[4 * f + c] as i64;
                v += (if (32..=95).contains(&o) { o - 32 } else { 0 }) << (6 * c);
            }
            out[f] = v as f64;
        }
        out
    }

    /// `def _hud_pad(canvas):`  (reference line 414)
    pub fn _hud_pad(&mut self, canvas: &V) -> V {
        if let Some((a, b)) = self.HUD_PAD {
            return tup![a, b];
        }
        let (cw, ch) = (canvas.at(0).f(), canvas.at(1).f());
        tup![np::pymax(0.0, 0.5 * (cw - ch * 0.4482)) + 20.0, 40.0]
    }

    /// `def hud_uniforms(api, w, names, canvas=(2410, 2410)):`  (reference line 423)
    /// Every frame: the HUD switch + geometry (cheap); text + goal orbits every HUD_EVERY s (cached).
    pub fn hud_uniforms(&mut self, api: &mut dyn Api, w: &V, names: &V, canvas: &V) -> V {
        let free_big = w.g("mode").str_eq(MODE_FREE) && w.get_or("free_map", true).truthy();
        if w.gk("sim").is_none() || !(self.hud_on().truthy() || free_big) {
            self._HUD.set("menu", V::None);                    // 2026-11-21 MAP MENU: nothing to tap any more = closed
        }
        let menu_open = self._HUD.g("menu").is_some();
        let big = free_big || menu_open;
        let on = (self.hud_on().truthy() || big) && w.gk("sim").is_some() && !self.HEADLESS;
        let r = self._hud_rect(canvas, &V::B(big));
        let (x0, y0) = (r.at(0).f(), r.at(1).f());
        api.render_uniform("u_hud", &tup![if on { 1.0 } else { 0.0 }, 0.0, 0.0,
                                          if big { self.HUD_SIZE_FREE } else { self.HUD_SIZE }]);
        api.render_uniform("u_hpad", &tup![x0, y0, 0.0, 0.0]);
        let sel = w.get_or("free_sel", "AB");                   // 2026-11-12 FREE touch v2: the chip row over the big map
        let selk = if sel.str_eq("A") { 0.0 } else if sel.str_eq("B") { 1.0 } else if sel.str_eq("C") { 2.0 } else { 3.0 };
        let paired = self._free_paired(w).truthy();
        api.render_uniform("u_hchip", &tup![if on && free_big { 1.0 } else { 0.0 }, selk, if paired { 1.0 } else { 0.0 },
                                            if menu_open { 1.0 } else { 0.0 }]);
        if !on {
            return V::None;
        }
        let now = self.clock.monotonic();
        if now - self._HUD.gk("t").f() >= HUD_EVERY || !self._HUD.gk("u").truthy() {
            self._HUD.set("t", V::F(now));
            let u = V::new_dict();
            u.set("u_hring", tup![RING_BAND[0], RING_BAND[1], w.get_or("ring_frac", 1.0).f(), HUD_EXTENT]);
            for (k, (nv, dd)) in self._hud_ring(w).into_iter().enumerate() {   // 2026-11-21 REAL RING
                u.set(format!("u_hrn{k}"), tup![nv[0], nv[1], nv[2], nv[3]]);
                u.set(format!("u_hrd{k}a"), tup![dd[0], dd[1], dd[2], dd[3]]);
                u.set(format!("u_hrd{k}b"), tup![dd[4], dd[5], dd[6], dd[7]]);
            }
            let rows = if self._HUD.g("menu").is_some() { self._hud_menu_rows(w) } else { vec![] };   // 2026-11-21 MAP MENU
            if !rows.is_empty() {
                let (lx, top, rh, _) = self._hud_menu_list(canvas);
                u.set("u_hmenu", tup![lx, top, rh, rows.len() as f64]);
            } else {
                u.set("u_hmenu", tup![0.0, 0.0, 0.0, 0.0]);
            }
            for k in 0..HUD_MENU_ROWS {
                let r = if k < rows.len() { Self::_hud_pack_row(&rows[k].0) } else { [0.0; 4] };
                u.set(format!("u_ht{}", 15 + k), tup![r[0], r[1], r[2], r[3]]);
            }
            let mut nl = names.iter_vec();
            for _ in 0..4 { nl.push(V::None); }
            let ids: Vec<V> = nl[..4].iter().map(|n| {
                if n.truthy() { V::F("ABCDEF".find(n.as_str()).map(|i| i as f64).unwrap_or(-1.0)) } else { V::F(-1.0) }
            }).collect();
            u.set("u_hmid", V::tuple(ids));
            for (k, gg) in self._hud_goals(w).iter_vec().into_iter().enumerate() {
                u.set(format!("u_hgp{k}"), gg.at(0));
                u.set(format!("u_hgq{k}"), gg.at(1));
            }
            let mut chars: Vec<char> = vec![];
            for line in self._hud_text(w).iter_vec() {
                let up: Vec<char> = line.pystr().to_uppercase().chars().take(20).collect();
                let n = up.len();
                chars.extend(up);
                for _ in n..20 { chars.push(' '); }
            }
            let codes: Vec<f64> = chars.iter().map(|c| { let o = *c as u32; if (32..=95).contains(&o) { o as f64 } else { 32.0 } }).collect();
            for k in 0..15 {
                let lo = (4 * k).min(codes.len());
                let hi = (4 * k + 4).min(codes.len());
                u.set(format!("u_ht{k}"), V::tuple(codes[lo..hi].iter().map(|x| V::F(*x)).collect()));
            }
            self._HUD.set("u", u);
        }
        for (nm, val) in self._HUD.gk("u").items() {
            api.render_uniform(nm.as_str(), &val);
        }
        V::None
    }

    /// `def _rot(v, axis, ang):`  (reference line 470)
    pub fn _rot(&mut self, v: &V, axis: &V, ang: &V) -> V {
        V::from(p01_rot(v.v3(), axis.v3(), ang.f()))
    }

    /// `def _plane_n(w, nm):`  (reference line 476)
    /// The unit normal of the plane moon nm is flown in, or None (the ring plane, old maths).
    pub fn _plane_n(&mut self, w: &V, nm: &V) -> V {
        let pl = w.g("plane");
        if !pl.truthy() { V::None } else { pl.g(nm.clone()) }
    }

    /// `def _plane_set(w, nm, n):`  (reference line 482)
    /// Fly nm in the plane with normal n (None = back to the equator paths).
    pub fn _plane_set(&mut self, w: &V, nm: &V, n: &V) -> V {
        let pl = w.setdefault("plane", V::new_dict());
        if n.is_none() {
            pl.pop(nm.clone());
        } else {
            pl.set(nm.clone(), p01_asarray(n));
        }
        V::None
    }

    /// `def _plane_n_mass(w, m_self):`  (reference line 491)
    /// _plane_n by the moon's current mass (orbit_err gets a mass, not a name -- the _is_retro identity trick).
    pub fn _plane_n_mass(&mut self, w: &V, m_self: &V) -> V {
        let pl = w.g("plane");
        if !pl.truthy() {
            return V::None;
        }
        let ms = m_self.f();
        for (nm, n) in pl.items() {
            if w.gk("ids").contains(&nm) && (self._pp(w, &nm).pt().m - ms).abs() < 1e-12 {
                return n;
            }
        }
        V::None
    }

    /// `def _polar_n(w):` (2026-11-21 POLAR SENSE) the polar plane's normal in the mode's sense (POLAR_N while none is set).
    pub fn _polar_n(&mut self, w: &V) -> V {
        let k = if p01_sense_neg(w) { -1.0 } else { 1.0 };
        V::arr1(POLAR_N.iter().map(|x| x * k).collect())
    }

    /// `def _polar_word(w):` (2026-11-21 POLAR SENSE) the log word for the polar ring's sense.
    pub fn _polar_word(&mut self, w: &V) -> String {
        (if p01_sense_neg(w) { "RETROGRADE (polar)" } else { "PROGRADE (polar)" }).to_string()
    }

    /// `def _dual_word(w):` (2026-11-21 POLAR SENSE) how the DUAL-kind feed / refill moons fly, for the log.
    pub fn _dual_word(&mut self, w: &V) -> String {
        if w.g("mode").str_eq(MODE_POLAR) { self._polar_word(w) } else { "RETROGRADE".to_string() }
    }

    /// `def _feed_tag(w):` (2026-11-21 POLAR SENSE) the log tag of the DUAL-kind feed.
    pub fn _feed_tag(&mut self, w: &V) -> String {
        if w.g("mode").str_eq(MODE_POLAR) {
            format!("RING FEED (polar{})", if p01_sense_neg(w) { "-" } else { "+" })
        } else { "RING FEED (retro)".to_string() }
    }

    /// `def _polar_src(w, rc, d, nx, ny, nz, sn):` (2026-11-21 POLAR SENSE) both senses of the polar ring per bin.
    pub fn _polar_src(&mut self, w: &V, rc: &[f64], d: &[f64], nx: &[f64], ny: &[f64], nz: &[f64], sn: &[f64]) {
        let m = rc.len();
        let mut dp = vec![0.0; m];
        let mut dq = vec![0.0; m];
        let (mut tot, mut pro, mut ret) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..m {
            let a = sn[i] * nz[i];
            let b = sn[i] * ((nx[i] * POLAR_N[0] + ny[i] * POLAR_N[1]) + nz[i] * POLAR_N[2]);
            let den = a.abs() + b.abs();
            let f = if den > 1e-9 { b.abs() / den } else { 0.0 };
            let dpos = if 0.0 > d[i] { 0.0 } else { d[i] };    // Python max(d, 0.0)
            let wt = dpos * rc[i];
            tot += wt;
            if b > 0.0 {
                dp[i] = dpos * f;
                pro += wt * f;
            } else if b < 0.0 {
                dq[i] = dpos * f;
                ret += wt * f;
            }
        }
        let lst = |x: &[f64]| V::list(x.iter().map(|v| V::F(*v)).collect());
        w.set("polar_prof", tup![lst(rc), lst(&dp), lst(&dq)]);
        w.set("polar_split", if tot > 0.0 { tup![pro / tot, ret / tot] } else { tup![0.0, 0.0] });
    }

    /// `def _polar_sense_update(w):` (2026-11-21 POLAR SENSE) per-sense shares, the mode's sense (hysteresis), the
    /// dominant share ring_polar_dom (the HUD's POLAR %). POLAR RING only.
    pub fn _polar_sense_update(&mut self, w: &V) {
        let rf = w.get_or("ring_frac", 1.0).f();
        let sp = w.g("polar_split");
        let (s0, s1) = if sp.truthy() { (sp.at(0).f(), sp.at(1).f()) } else { (0.0, 0.0) };
        let (pro, ret) = (rf * s0, rf * s1);
        w.set("ring_polar_pro", V::F(pro));
        w.set("ring_polar_ret", V::F(ret));
        let cur = w.g("polar_sense");
        if pro + ret >= POLAR_SENSE_MIN {
            if cur.is_none() {
                w.set("polar_sense", V::I(if pro >= ret { 1 } else { -1 }));
                let wd = self._polar_word(w);
                p01_log(w, format!("POLAR RING: the polar ring is {} (prograde {} %, retrograde {} %)", wd,
                                   pyfmt::fmt(100.0 * pro, ".0f"), pyfmt::fmt(100.0 * ret, ".0f")));
            } else {
                let c = cur.f();
                let other = if c == 1.0 { ret } else { pro };
                if other >= POLAR_SENSE_SWITCH * (pro + ret) {
                    w.set("polar_sense", V::I(-(c as i64)));
                    let wd = self._polar_word(w);
                    p01_log(w, format!("POLAR RING: the other sense dominates now -- the polar ring is {} (prograde {} %, \
                                        retrograde {} %); feeds follow it", wd,
                                       pyfmt::fmt(100.0 * pro, ".0f"), pyfmt::fmt(100.0 * ret, ".0f")));
                }
            }
        }
        let sg = w.g("polar_sense");
        let dom = if sg.is_some() { if sg.f() == -1.0 { ret } else { pro } } else { if pro >= ret { pro } else { ret } };
        w.set("ring_polar_dom", V::F(dom));
    }

    /// `def _plane_basis(n):`  (reference line 502)
    /// (e1, e2) spanning the plane with normal n: e1 = the node axis (x, or the equator's x projected), e2 = n x e1,
    /// so a position cos(phi) e1 + sin(phi) e2 with velocity -sin(phi) e1 + cos(phi) e2 circles in the sense of n.
    pub fn _plane_basis(&mut self, n: &V) -> V {
        let n = n.v3();
        let e1 = [1.0, 0.0, 0.0];
        let mut e1 = np::sub3(e1, np::scale3(n, np::dot3(n, e1)));
        if np::norm3(e1) < 1e-6 {
            e1 = np::sub3([0.0, 1.0, 0.0], np::scale3(n, np::dot3(n, [0.0, 1.0, 0.0])));
        }
        let e1 = np::div3(e1, np::norm3(e1));
        tup![e1, np::cross3(n, e1)]
    }

    /// `def _plane_tangent(n, r):`  (reference line 513)
    /// The circular direction at r in the plane with normal n (n x r-hat; for n = +z the old (-y, x, 0) tangent).
    pub fn _plane_tangent(&mut self, n: &V, r: &V) -> V {
        let th = np::cross3(n.v3(), r.v3());
        V::from(np::div3(th, np::pymax(np::norm3(th), 1e-9)))
    }

    /// `def _plane_align(n, r, v):`  (reference line 519)
    /// cos of the angle between the orbit normal of (r, v) and n: 1 = in the plane, in its sense.
    pub fn _plane_align(&mut self, n: &V, r: &V, v: &V) -> V {
        let hv = np::cross3(r.v3(), v.v3());
        V::F(np::dot3(hv, n.v3()) / np::pymax(np::norm3(hv), 1e-12))
    }

    /// `def player_spawn(w):`  (reference line 525)
    /// Park orbit just outside the AI's, facing along the orbit, ring normal up.
    pub fn player_spawn(&mut self, w: &V) -> V {
        if w.gk("sim").is_none() || w.gk("ids").contains_str(PLAYER) {
            return V::None;
        }
        let st = self.part(w, 0).pt();
        let rp = R_PARK + 2.0 * R_PARK_STEP;
        let vc = (st.m / rp).sqrt();
        self.sim_add(w, SHIP_M, SHIP_R, [st.x + rp, st.y, st.z], [st.vx, st.vy + vc, st.vz]);
        w.gk("ids").push(PLAYER);
        w.gk("ships").set(PLAYER, dict! {"reload" => 0.0, "laser" => false, "a" => V::zeros3(), "beam" => V::None,
                                          "dead_until" => V::None});
        let P = self._PLAYER.clone();
        P.upd(&[("fw", V::from([0.0, 1.0, 0.0])), ("rt", V::from([1.0, 0.0, 0.0])), ("up", V::from([0.0, 0.0, 1.0])),
                ("om", V::zeros3()), ("beam", V::None)]);
        P.set("rt", V::from(np::cross3(P.gk("fw").v3(), P.gk("up").v3())));
        P.upd(&[("mode", V::s("off")), ("target", V::None), ("cant_hold", V::B(false)), ("burning", V::B(false))]);
        p01_log(w, "PLAYER: your ship is on the park orbit -- flight assist OFF".to_string());
        V::None
    }

    /// `def _xbdz(v):`  (reference line 543)
    pub fn _xbdz(&mut self, v: &V) -> V {
        V::F(p01_xbdz(v.f()))
    }

    /// `def _xb_edges(s, xb):`  (reference line 547)
    /// 2026-11-08 FREE MODE: Xbox buttons pressed since the last frame (press counters) + hat clicks (hat_up/...).
    /// (Python returns a set: its iteration order is hash order; here insertion order -- callers test membership.)
    pub fn _xb_edges(&mut self, s: &V, xb: &V) -> V {
        let prs = { let p = xb.g("press"); if p.truthy() { p } else { V::new_dict() } };
        let old = s.g("xb_free_prev");
        let cur = V::new_dict();
        for (k, v) in prs.items() { cur.set(k, V::I(v.i())); }
        let hv = { let h = xb.g("hat"); if h.truthy() { h } else { list![0, 0] } };
        let hat = V::tuple(hv.slice(None, Some(2)).iter_vec().iter().map(|x| V::I(np::pyround(x.f()))).collect());
        let mut edges = V::new_set();
        if old.is_some() {
            edges = V::new_set();
            let o0 = old.at(0);
            for (k, c) in cur.items() {
                if c != o0.get_or(k.clone(), c.clone()) { edges.push(k); }
            }
            if hat != old.at(1) {
                let (h0, h1) = (hat.at(0).i(), hat.at(1).i());
                if h0 > 0 { edges.push("hat_right"); }
                if h0 < 0 { edges.push("hat_left"); }
                if h1 < 0 { edges.push("hat_up"); }               // (evdev ABS_HAT0Y: up = -1)
                if h1 > 0 { edges.push("hat_down"); }
            }
        }
        s.set("xb_free_prev", tup![cur, hat]);
        edges
    }

    /// `def _player_aim(w, x, fw, kinds=("moon", "star"), rng=None):`  (reference line 565)
    /// What the crosshair (the nose ray) hits first within rng: (distance, name) or (rng, None).
    pub fn _player_aim(&mut self, w: &V, x: &V, fw: &V, kinds: &V, rng: &V) -> V {
        let (x, fw) = (x.v3(), fw.v3());
        let mut tbest = if rng.is_none() { PLAYER_LASER_RANGE } else { rng.f() };
        let mut hit = V::None;
        for b in self.bodies(w).iter_vec() {
            let bn = b.at(0);
            if bn.str_eq(PLAYER) || !kinds.contains(&self.kind(&bn)) {
                continue;
            }
            let (c, r) = (b.at(1).v3(), b.at(2).f());
            let oc = np::sub3(x, c);
            let bb = np::dot3(oc, fw);
            let disc = bb * bb - (np::dot3(oc, oc) - r * r);
            if disc >= 0.0 {
                let t = -bb - disc.sqrt();
                if 0.0 < t && t < tbest {
                    tbest = t;
                    hit = bn;
                }
            }
        }
        tup![tbest, hit]
    }

    /// `def _player_want(w, x, v):`  (reference line 581)
    /// The velocity the current flight mode wants (world frame), or None. Sets _PLAYER['target'] = None when it is gone.
    pub fn _player_want(&mut self, w: &V, x: &V, v: &V) -> V {
        let x = x.v3();
        let st = self.part(w, 0).pt();
        let (sx, sv) = (st.xyz(), st.vxyz());
        let md = self._PLAYER.gk("mode");
        if md.str_eq("park") {
            return V::from(sv);
        }
        if md.str_eq("orbit") {
            let r = np::sub3(x, sx);
            let rn = np::pymax(np::norm3(r), 1e-6);
            let rp = np::pymax(np::hypot2(r[0], r[1]), 1e-6);
            let tang = np::div3([-r[1], r[0], 0.0], rp);
            return V::from(np::add3(sv, np::scale3(tang, (st.m / rn).sqrt())));
        }
        if md.str_eq("moon") {
            let T = self._PLAYER.gk("target");
            if T.is_none() || !w.gk("ids").contains(&T) || !self.kind(&T).str_eq("moon") {
                self._PLAYER.set("target", V::None);
                return V::None;
            }
            let q = self._pp(w, &T).pt();
            let (qx, qv) = (q.xyz(), q.vxyz());
            let d = np::sub3(x, qx);
            let dn = np::pymax(np::norm3(d), 1e-6);
            let a_m = np::pymax(np::norm3(np::sub3(qx, sx)), 1e-6);
            let hill = a_m * (q.m / (3.0 * st.m)).powf(1.0 / 3.0);
            if dn < hill && dn > q.r {
                let dp = [d[0], d[1], 0.0];
                let dpn = np::pymax(np::norm3(dp), 1e-6);
                return V::from(np::add3(qv, np::scale3(np::div3([-dp[1], dp[0], 0.0], dpn), (q.m / dn).sqrt())));
            }
            return V::from(qv);
        }
        V::None
    }

    /// `def player_step(w, xb, dt, h, now):`  (reference line 612)
    /// Spin, thrust, lasers for shipP from the Xbox pad (cockpit only). dt = real s, h = sim units.
    /// `def autopilot_step(w, xa, dt, h, now):`  2026-11-21 AUTOPILOT (scope.md): outside the manual cockpit the host's
    /// virtual pad (inputs["xb_auto"]) flies shipP through player_step; press counters masked, a hold switched off once.
    pub fn autopilot_step(&mut self, w: &V, xa: &V, dt: &V, h: &V, now: &V) -> V {
        if !self._PLAYER.gk("mode").str_eq("off") {
            self._PLAYER.upd(&[("mode", V::s("off")), ("target", V::None)]);
            w.gk("log").push(V::from("AUTOPILOT: flight hold off -- the pilot flies".to_string()));
        }
        let prs0 = self._PLAYER.gk("prs").shallow_copy();
        let xa = xa.shallow_copy();
        xa.set("press", prs0.shallow_copy());
        self.player_step(w, &xa, dt, h, now);
        self._PLAYER.set("prs", prs0);
        V::None
    }

    pub fn player_step(&mut self, w: &V, xb: &V, dt: &V, h: &V, now: &V) -> V {
        self.tr("player_step", w);
        let s = w.gk("ships").g(PLAYER);
        if s.is_none() || !w.gk("ids").contains_str(PLAYER) {
            if s.is_none() || (s.g("dead_until").is_some() && self.sim_t(w) >= s.gk("dead_until").f()) {
                self.player_spawn(w);
            }
            return V::None;
        }
        let P = self._PLAYER.clone();
        let pl = V::s(PLAYER);
        let p = self._pp(w, &pl);
        let x = p.xyz();
        let xv = V::from(x);
        let ls = { let v = xb.g("ls"); if v.truthy() { v } else { list![0.0, 0.0] } };
        let rs = { let v = xb.g("rs"); if v.truthy() { v } else { list![0.0, 0.0] } };
        let btn = { let v = xb.g("btn"); if v.truthy() { v } else { V::new_dict() } };
        let (dt, h) = (dt.f(), h.f());
        // FLIGHT MODE BUTTONS (2026-10-25): press counters -> edges (the first frame only records them)
        let prs = { let v = xb.g("press"); if v.truthy() { v } else { V::new_dict() } };
        let mut edges: Vec<&str> = vec![];
        let pprs = P.gk("prs");
        for k in ["a", "b", "x"] {
            let c = prs.get_or(k, V::I(0)).i();
            if pprs.has(k) && V::I(c) != pprs.gk(k) {
                edges.push(k);
            }
            pprs.set(k, V::I(c));
        }
        if edges.contains(&"a") {
            if P.gk("mode").str_eq("orbit") {
                P.upd(&[("mode", V::s("off")), ("target", V::None)]);
                p01_log(w, "FLIGHT: star orbit hold OFF".into());
            } else {
                P.upd(&[("mode", V::s("orbit")), ("target", V::None), ("om", V::zeros3()), ("cant_hold", V::B(false))]);
                p01_log(w, "FLIGHT: star orbit hold ON -- the circular orbit through wherever you are".into());
            }
        }
        if edges.contains(&"b") {
            let fw0 = P.gk("fw");
            let hit = self._player_aim(w, &xv, &fw0, &tup!["moon"], &V::F(R_EXIT)).at(1);
            let dh = if hit.is_some() { np::norm3(np::sub3(self._pp(w, &hit).xyz(), x)) } else { 0.0 };
            if hit.is_none() {
                p01_log(w, "FLIGHT: formation -- no moon in the crosshair".into());
            } else if dh > PLAYER_FORM_R {
                p01_log(w, format!("FLIGHT: {} is too far for formation ({} > {}) -- fly closer", hit.pystr(),
                                   pyfmt::fmt(dh, ".2f"), pyfmt::repr_f(PLAYER_FORM_R)));
            } else if P.gk("mode").str_eq("moon") {
                P.upd(&[("mode", V::s("off")), ("target", V::None)]);
                p01_log(w, "FLIGHT: formation OFF".into());
            } else {
                P.upd(&[("mode", V::s("moon")), ("target", hit.clone()), ("om", V::zeros3()), ("cant_hold", V::B(false))]);
                p01_log(w, format!("FLIGHT: formation with {} -- riding along at this offset", hit.pystr()));
            }
        }
        if edges.contains(&"x") {
            let on = !P.gk("mode").str_eq("park");
            P.upd(&[("mode", V::s(if on { "park" } else { "off" })), ("target", V::None), ("om", V::zeros3()),
                    ("cant_hold", V::B(false))]);
            p01_log(w, (if on { "FLIGHT: park ON (holding still relative to the star)" } else { "FLIGHT: park OFF" }).into());
        }
        // SPIN (inertial): body rates om = (pitch, yaw, roll); nose up / nose left / right wing down positive.
        let acc = np::scale3([p01_xbdz(ls.at(1).f()), -p01_xbdz(rs.at(0).f()), p01_xbdz(ls.at(0).f())], PLAYER_ROT_ACC);
        let om0 = np::add3(P.gk("om").v3(), np::scale3(acc, dt));
        let mut om = [p01_npclip(om0[0], -PLAYER_ROT_MAX, PLAYER_ROT_MAX), p01_npclip(om0[1], -PLAYER_ROT_MAX, PLAYER_ROT_MAX),
                      p01_npclip(om0[2], -PLAYER_ROT_MAX, PLAYER_ROT_MAX)];
        let any_acc = acc.iter().any(|a| *a != 0.0);
        if !P.gk("mode").str_eq("off") && !any_acc {
            om = np::scale3(om, (-dt / PLAYER_SPIN_TAU).exp());
        }
        P.set("om", V::from(om));
        let (mut fw, mut rt, mut up) = (P.gk("fw").v3(), P.gk("rt").v3(), P.gk("up").v3());
        if om[0] != 0.0 {
            let (a, b) = (p01_rot(fw, rt, om[0] * dt), p01_rot(up, rt, om[0] * dt));
            fw = a; up = b;
        }
        if om[1] != 0.0 {
            let (a, b) = (p01_rot(fw, up, om[1] * dt), p01_rot(rt, up, om[1] * dt));
            fw = a; rt = b;
        }
        if om[2] != 0.0 {
            let (a, b) = (p01_rot(rt, fw, om[2] * dt), p01_rot(up, fw, om[2] * dt));
            rt = a; up = b;
        }
        fw = np::div3(fw, np::pymax(np::norm3(fw), 1e-9));
        rt = np::sub3(rt, np::scale3(fw, np::dot3(rt, fw)));
        rt = np::div3(rt, np::pymax(np::norm3(rt), 1e-9));
        up = np::cross3(rt, fw);
        P.upd(&[("fw", V::from(fw)), ("rt", V::from(rt)), ("up", V::from(up))]);
        // THRUST (Newtonian): RT forward, LT back, LB = boost
        if btn.get_or("lb", V::I(0)).i() != 0 && now.f() - P.gk("boost_t").f() > PLAYER_BOOST[2] {
            P.set("boost_t", now.clone());
            P.set("boost_until", V::F(now.f() + PLAYER_BOOST[1]));
        }
        let boost = now.f() < P.gk("boost_until").f();
        let mut thr = xb.get_or("rt", 0.0).f() - xb.get_or("lt", 0.0).f();
        if boost {
            thr = np::pymax(thr, 1.0) * PLAYER_BOOST[0];
        }
        let vert = -p01_xbdz(rs.at(1).f());
        let mut a = np::add3(np::scale3(fw, thr * PLAYER_A), np::scale3(up, vert * PLAYER_A_VERT));
        // FLIGHT MODE (2026-10-25): every mode is a HOLD -- manual thrust nudges, release -> the hold settles you again
        P.set("burning", V::B(false));
        P.set("cant_hold", V::B(false));
        let want = if !P.gk("mode").str_eq("off") { self._player_want(w, &xv, &V::from(p.vxyz())) } else { V::None };
        if P.gk("mode").str_eq("moon") && P.gk("target").is_none() {
            P.set("mode", "off");
            p01_log(w, "FLIGHT: formation target gone".into());
        }
        if want.is_some() {
            let dv = np::sub3(want.v3(), p.vxyz());
            let dvn = np::norm3(dv);
            let md = P.gk("mode");
            let cap = PLAYER_A * (if md.str_eq("orbit") && dvn > 0.05 { PLAYER_BOOST[0] } else { 1.0 });
            let need = np::div3(dv, np::pymax(h, 1e-9));
            let nn = np::norm3(need);
            let hold = if nn <= cap { need } else { np::scale3(need, cap / nn) };
            P.set("burning", V::B(md.str_eq("orbit") && dvn > PLAYER_MATCH_DV));
            if md.str_eq("park") {
                let rs_ = np::pymax(np::norm3(np::sub3(x, self.part(w, 0).xyz())), 1e-6);
                let sm = self.part(w, 0).pt().m;
                P.set("cant_hold", V::B(sm / (rs_ * rs_) > cap));
            } else if md.str_eq("moon") {
                P.set("cant_hold", V::B(nn > cap && dvn > 0.05));
            }
            a = np::add3(a, hold);
        }
        p.pmut(|q| { q.vx += a[0] * h; q.vy += a[1] * h; q.vz += a[2] * h; });
        s.set("a", V::from(a));
        // TWIN LASERS (RB): both converge on what the crosshair (the nose) sees
        P.set("beam", V::None);
        let laser = btn.get_or("rb", V::I(0)).i() != 0;
        s.set("laser", V::B(laser));
        if laser {
            self.p01_lasers(w, x, fw, fw, rt, up, h);
        }
        V::None
    }

    /// The twin-laser block shared by player_step / player_fly_step (aim = the beam direction, up = _PLAYER["up"]).
    fn p01_lasers(&mut self, w: &V, x: V3, aim: V3, fw: V3, rt: V3, up: V3, h: f64) {
        let r = self._player_aim(w, &V::from(x), &V::from(aim), &tup!["moon", "star"], &V::None);
        let (tbest, hit) = (r.at(0).f(), r.at(1));
        let Pb = np::add3(x, np::scale3(aim, tbest));
        self._PLAYER.set("beam", V::from(Pb));
        if hit.is_some() && self.kind(&hit).str_eq("moon") {
            let e0 = self.energy(w).f();
            for side in [-1.0, 1.0] {
                let wing = np::add3(np::sub3(np::add3(x, np::scale3(rt, side * PLAYER_WING[0])), np::scale3(up, PLAYER_WING[1])),
                                    np::scale3(fw, PLAYER_WING[2]));
                let d = np::sub3(Pb, wing);
                let J = np::scale3(np::div3(d, np::pymax(np::norm3(d), 1e-9)), F_LASER * h);
                self.laser_push(w, &hit, &V::from(J), &V::F(1.0), &V::F(1.0), &V::F(-1.0), &V::None, &V::None);
            }
            let e1 = self.energy(w).f();
            w.set("E_ext", V::F(w.gk("E_ext").f() + (e1 - e0)));
            if !w.gk("ids").contains(&hit) {
                self._PLAYER.set("beam", V::None);
            }
        }
    }

    /// `def fly_tap(w, ro, rd):`  (reference line 743)
    /// A tap while flying: lock / formation / unlock (see above).
    pub fn fly_tap(&mut self, w: &V, ro: &V, rd: &V) -> V {
        let k = self._pick(w, ro, rd);
        let nm = if k.is_some() { w.gk("ids").at(k.i()) } else if self._ray_hits_star(w, ro, rd).truthy() { V::s("star") } else { V::None };
        let F = self._FLY.clone();
        if nm.is_some() && nm == F.gk("lock") && self.kind(&nm).str_eq("moon") {
            let f = !F.gk("form").truthy();
            F.set("form", V::B(f));
            p01_log(w, format!("FLY: formation with {} {}", nm.pystr(), if f { "ON" } else { "OFF" }));
        } else if nm.is_some() && !nm.str_eq(PLAYER) {
            F.upd(&[("lock", nm.clone()), ("form", V::B(false))]);
            p01_log(w, format!("FLY: locked on {}", nm.pystr()));
        } else if F.gk("lock").is_some() {
            F.upd(&[("lock", V::None), ("form", V::B(false))]);
            p01_log(w, "FLY: lock off".into());
        }
        V::None
    }

    /// `def _yaw(fw, ang):`  (reference line 758)
    pub fn _yaw(&mut self, fw: &V, ang: &V) -> V {
        V::from(p01_rot(fw.v3(), [0.0, 0.0, 1.0], ang.f()))
    }

    /// `def player_fly_step(w, fly, dt, h, now):`  (reference line 762)
    pub fn player_fly_step(&mut self, w: &V, fly: &V, dt: &V, h: &V, now: &V) -> V {
        self.tr("player_fly_step", w);
        let s = w.gk("ships").g(PLAYER);
        let F = self._FLY.clone();
        let P = self._PLAYER.clone();
        if s.is_none() || !w.gk("ids").contains_str(PLAYER) {
            if s.is_none() || (s.g("dead_until").is_some() && self.sim_t(w) >= s.gk("dead_until").f()) {
                self.player_spawn(w);
                F.set("on", V::B(false));
            }
            return V::None;
        }
        let (dt, h) = (dt.f(), h.f());
        let p = self._pp(w, &V::s(PLAYER));
        let st = self.part(w, 0);
        let (x, v) = (p.xyz(), p.vxyz());
        let (sx, sv) = (st.xyz(), st.vxyz());
        let zr = x[2] - sx[2];
        if !F.gk("on").truthy() {                                 // entering: keep the height, nose level AT THE SUN, no lock
            F.upd(&[("on", V::B(true)), ("cmd", V::arr1(vec![0.0, 0.0])),
                    ("z", V::F(np::pymax(-FLY_Z_MAX, np::pymin(FLY_Z_MAX, zr)))), ("lock", V::None), ("form", V::B(false))]);
            let mut tos = np::sub3(sx, x);
            tos[2] = 0.0;
            if np::norm3(tos) > 1e-6 {
                P.set("fw", V::from(np::div3(tos, np::norm3(tos))));
            }
            p01_log(w, "FLY: tilt to move, level = drift with the ring; tap a body = lock".into());
        }
        if F.gk("lock").is_some() && !w.gk("ids").contains(&F.gk("lock")) {
            p01_log(w, format!("FLY: {} is gone -- lock off", F.gk("lock").pystr()));
            F.upd(&[("lock", V::None), ("form", V::B(false))]);
        }
        // the tilt command, eased
        let tl = { let t = fly.g("tilt"); if t.truthy() { t } else { tup![0.0, 0.0] } };
        let tv = tl.iter_vec();
        assert!(tv.len() == 2, "ValueError: tilt must unpack to 2 values");
        let (tf, tr) = (tv[0].f(), tv[1].f());
        let k = 1.0 - (-dt / FLY_TAU).exp();
        let cmd = F.gk("cmd").fvec();
        let cmd = vec![cmd[0] + (tf - cmd[0]) * k, cmd[1] + (tr - cmd[1]) * k];
        F.set("cmd", V::arr1(cmd.clone()));
        let (cf, cr) = (cmd[0], cmd[1]);
        let mag = np::pymin(1.0, np::hypot2(cf, cr));
        // the nose: level, then turned (lock: toward the target; else auto-turn inside the forward cone)
        let mut fw = P.gk("fw").v3();
        fw[2] = 0.0;
        if np::norm3(fw) < 1e-6 {
            fw = np::cross3([0.0, 0.0, 1.0], np::sub3(x, sx));
        }
        fw = np::div3(fw, np::pymax(np::norm3(fw), 1e-9));
        let up = [0.0, 0.0, 1.0];
        let mut rt = np::cross3(fw, up);
        let lock = F.gk("lock");
        if lock.is_some() {
            let mut d = np::sub3(self._pp(w, &lock).xyz(), x);
            d[2] = 0.0;
            if np::norm3(d) > 1e-6 {
                let err = np::cross3(fw, d)[2].atan2(np::dot3(fw, d));
                fw = p01_rot(fw, [0.0, 0.0, 1.0], np::pymax(-FLY_LOCK_YAW * dt, np::pymin(FLY_LOCK_YAW * dt, err * 4.0 * dt)));
            }
        } else if mag > 0.05 {
            let ang = cr.atan2(cf);                               // 0 = straight ahead, + = to the right
            let aa = ang.abs();
            if aa < FLY_CONE {
                let fade = 1.0 - np::pymax(0.0, np::pymin(1.0, (aa - (2.0 / 3.0) * FLY_CONE) / (FLY_CONE / 3.0))).powf(2.0);
                fw = p01_rot(fw, [0.0, 0.0, 1.0], -FLY_YAW * (ang / FLY_CONE) * fade * mag * dt);
            }
        }
        fw = np::div3(fw, np::pymax(np::norm3(fw), 1e-9));
        rt = np::cross3(fw, up);
        P.upd(&[("fw", V::from(fw)), ("rt", V::from(rt)), ("up", V::from(np::cross3(rt, fw))), ("om", V::zeros3())]);
        // height: the edge swipe moves the hold, the assist flies there
        let z = np::pymax(-FLY_Z_MAX, np::pymin(FLY_Z_MAX, F.gk("z").f() + fly.get_or("dz", 0.0).f()));
        F.set("z", V::F(z));
        let vz = np::pymax(-FLY_V, np::pymin(FLY_V, (z - zr) / FLY_Z_TAU));
        // the base velocity: formation with the locked moon, else the circular orbit through this point (in the plane)
        let mut base = V::None;
        let lock = F.gk("lock");
        if F.gk("form").truthy() && lock.is_some() && self.kind(&lock).str_eq("moon") {
            P.upd(&[("mode", V::s("moon")), ("target", lock.clone())]);
            base = self._player_want(w, &V::from(x), &V::from(v));
        }
        let base: V3 = if base.is_none() {
            P.upd(&[("mode", V::s("orbit")), ("target", V::None)]);
            let r = np::sub3(x, sx);
            let rp = np::pymax(np::hypot2(r[0], r[1]), 1e-6);
            let tang = np::div3([-r[1], r[0], 0.0], rp);
            np::add3(sv, np::scale3(tang, (st.pt().m / rp).sqrt()))
        } else { base.v3() };
        let mut want = np::add3(base, np::scale3(np::add3(np::scale3(fw, cf), np::scale3(rt, cr)), FLY_V));
        want[2] = sv[2] + vz;
        let dv = np::sub3(want, v);
        let need = np::div3(dv, np::pymax(h, 1e-9));
        let nn = np::norm3(need);
        let cap = PLAYER_A * (if np::norm3(dv) > 0.05 { PLAYER_BOOST[0] } else { 1.0 });
        let a = if nn <= cap { need } else { np::scale3(need, cap / nn) };
        P.set("cant_hold", V::B(nn > cap && np::norm3(dv) > 0.05));
        P.set("burning", V::B(np::norm3(dv) > PLAYER_MATCH_DV));
        p.pmut(|q| { q.vx += a[0] * h; q.vy += a[1] * h; q.vz += a[2] * h; });
        s.set("a", V::from(a));
        // lasers: hold the fire zone; with a lock they aim at the target
        P.set("beam", V::None);
        let laser = fly.g("fire").truthy();
        s.set("laser", V::B(laser));
        if laser {
            let mut aim = fw;
            let lock = F.gk("lock");
            if lock.is_some() {
                let d = np::sub3(self._pp(w, &lock).xyz(), x);
                aim = np::div3(d, np::pymax(np::norm3(d), 1e-9));
            }
            let upP = P.gk("up").v3();
            self.p01_lasers(w, x, aim, fw, rt, upP, h);
        }
        V::None
    }

    /// `def _ease(prev, want, dt, tau=RIDE_TAU):`  (reference line 861)
    pub fn _ease(&mut self, prev: &V, want: &V, dt: &V, tau: &V) -> V {
        if prev.is_none() {
            return p01_farray(want);
        }
        let k = 1.0 - (-dt.f() / tau.f()).exp();
        let (p, wv) = (prev.v3(), want.v3());
        V::from(np::add3(p, np::scale3(np::sub3(wv, p), k)))
    }

    /// `def ride_update(w, nm, dt):`  (reference line 868)
    /// Per frame: aim the ride cam at the chosen body (or "sun"). Returns False when the target is missing (-> normal).
    pub fn ride_update(&mut self, w: &V, nm: &V, dt: &V) -> V {
        let R = self._RIDE.clone();
        let dtf = dt.f();
        if nm.str_eq("sun") {
            let at0 = R.gk("at");
            if !self.ride_update(w, &V::s(SUNCAM_SHIP), dt).truthy() {   // its checks: the ship exists and is not a wreck
                return V::B(false);
            }
            let x = self._pp(w, &V::s(SUNCAM_SHIP)).xyz();
            let sun = self.part(w, 0).xyz();
            let out = np::sub3(x, sun);
            let out = np::div3(out, np::pymax(np::norm3(out), 1e-9));
            R.set("ro", V::from(np::add3(np::add3(x, np::scale3(out, SUNCAM_BACK)), [0.0, 0.0, SUNCAM_UP])));
            R.set("at", V::from(p01_ease(p01_opt3(&at0), sun, dtf, RIDE_TAU)));
            return V::B(true);
        }
        if nm.is_none() || w.g("sim").is_none() || !w.gk("ids").contains(nm) {
            R.upd(&[("ro", V::None), ("at", V::None), ("dir", V::None)]);
            return V::B(false);
        }
        let is_ship = p01_in(nm, SHIPS);
        if is_ship && w.gk("ships").gk(nm.clone()).g("dead_until").is_some() {
            R.upd(&[("ro", V::None), ("at", V::None), ("dir", V::None)]);
            return V::B(false);
        }
        let p = self._pp(w, nm).pt();
        let st = self.part(w, 0).pt();
        let x = p.xyz();
        let v = np::sub3(p.vxyz(), st.vxyz());
        let zup = [0.0, 0.0, 1.0];
        let (ro_want, at_want);
        if is_ship {
            let sp = np::norm3(v);
            let rdir = p01_opt3(&R.gk("dir"));
            let want_dir = if sp > 1e-6 { np::div3(v, sp) } else { rdir.unwrap_or([1.0, 0.0, 0.0]) };
            let d = p01_ease(rdir, want_dir, dtf, RIDE_TAU);
            let d = np::div3(d, np::pymax(np::norm3(d), 1e-9));
            R.set("dir", V::from(d));
            ro_want = np::add3(np::sub3(x, np::scale3(d, RIDE_BACK)), np::scale3(zup, RIDE_UP));
            at_want = np::add3(x, np::scale3(d, RIDE_AHEAD));
        } else {
            let rC = p.r;
            let out = np::sub3(x, st.xyz());
            let out = np::div3(out, np::pymax(np::norm3(out), 1e-9));
            ro_want = np::add3(np::add3(x, np::scale3(out, 2.0 * rC)), np::scale3(zup, 2.5 * rC));
            at_want = st.xyz();
        }
        R.set("ro", V::from(p01_ease(p01_opt3(&R.gk("ro")), ro_want, dtf, RIDE_TAU)));
        R.set("at", V::from(p01_ease(p01_opt3(&R.gk("at")), at_want, dtf, RIDE_TAU)));
        V::B(true)
    }

    /// `def _grains_setting(default):`  (reference line 917)
    /// The pool side from GRAINS_FILE: '51M' = grains, a bare number <= 16384 = side; rounded to the 16-wide workgroup.
    pub fn _grains_setting(&mut self, default: &V) -> V {
        let txt = match std::fs::read_to_string(GRAINS_FILE()) {
            Ok(t) => t.trim().to_uppercase().replace(' ', ""),
            Err(_) => return default.clone(),
        };
        let n = if txt.ends_with('M') {
            match p01_pyfloat(&txt[..txt.len() - 1]) { Some(x) => x * 1e6, None => return default.clone() }
        } else {
            match p01_pyfloat(&txt) { Some(x) => x, None => return default.clone() }
        };
        let side = if n <= 16384.0 { n } else { n.sqrt() };
        let q = side / 16.0;
        if !q.is_finite() {                                      // round(inf / nan) raises -> default
            return default.clone();
        }
        V::I(256.max(8192.min(np::pyround(q).saturating_mul(16))))
    }

    /// `def pack_update(s, w):`  (reference line 963)
    /// RING PACKING (2026-11-02): last count frame's radial profile -> push table + viscosity scale for ring.comp.
    /// The Python reads / writes the s["rad"] / s["pack"] textures, which needs the Api: the stub has no api
    /// parameter, so the body lives in `p01_pack_update(api, s, w)` (callers with an api call that).
    pub fn pack_update(&mut self, s: &V, w: &V) -> V {
        panic!("pack_update(s, w) needs the GPU api: call Rb::p01_pack_update(api, s, w)")
    }

    /// pack_update with the api (s["rad"].read() / .write(), s["pack"].write()).
    pub fn p01_pack_update(&mut self, api: &mut dyn Api, s: &V, w: &V) -> V {
        let nb = RAD_NB as usize;
        let rows = RAD_ROWS as usize;
        let bytes = api.tex_read(&s.gk("rad"));
        assert!(bytes.len() == rows * nb * 4, "cannot reshape rad counters of {} bytes", bytes.len());
        let raw2: Vec<f64> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect();
        api.tex_write(&s.gk("rad"), &vec![0u8; rows * nb * 4], None);
        let row = |k: usize| -> &[f64] { &raw2[k * nb..(k + 1) * nb] };
        let raw = row(0);
        let (r0, r1) = (RING_BAND[0], RING_BAND[1]);
        // np.linspace(r0, r1, RAD_NB + 1)
        let div = nb as f64;
        let step = (r1 - r0) / div;
        let mut edges: Vec<f64> = (0..=nb).map(|i| i as f64 * step + r0).collect();
        edges[nb] = r1;
        let rc: Vec<f64> = (0..nb).map(|i| 0.5 * (edges[i + 1] + edges[i])).collect();
        let dr = edges[1] - edges[0];
        let sigma0 = self.N_RING0 as f64 / (std::f64::consts::PI * (R_OUT.powf(2.0) - R_IN.powf(2.0)));
        let d0: Vec<f64> = (0..nb).map(|i| {
            raw[i] * CNT_SAMPLE as f64 / (std::f64::consts::PI * (edges[i + 1] * edges[i + 1] - edges[i] * edges[i])) / sigma0
        }).collect();
        // np.convolve(np.pad(d, 2, mode="edge"), [1, 4, 6, 4, 1] / 16, mode="valid")
        let mut pad = vec![d0[0], d0[0]];
        pad.extend_from_slice(&d0);
        pad.push(d0[nb - 1]);
        pad.push(d0[nb - 1]);
        let ker = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
        let d: Vec<f64> = (0..nb).map(|i| np::dotn(&pad[i..i + 5], &ker)).collect();
        let em = PACK_EMA;
        let ema = |old: &V, new: &[f64]| -> V {
            if old.is_none() { V::arr1(new.to_vec()) } else {
                let o = old.fvec();
                V::arr1((0..new.len()).map(|i| (1.0 - em) * o[i] + em * new[i]).collect())
            }
        };
        s.set("rad_d", ema(&s.g("rad_d"), &d));
        let ds = s.gk("rad_d").fvec();
        let c2: Vec<f64> = ds.iter().map(|x| self.PACK_C.powf(2.0) * p01_npmax(x - 1.0, 0.0) / (PACK_DMAX - 1.0)).collect();
        // np.gradient(ds, dr)
        let mut grad = vec![0.0; nb];
        for i in 1..nb - 1 { grad[i] = (ds[i + 1] - ds[i - 1]) / (2.0 * dr); }
        grad[0] = (ds[1] - ds[0]) / dr;
        grad[nb - 1] = (ds[nb - 1] - ds[nb - 2]) / dr;
        let a: Vec<f64> = (0..nb).map(|i| p01_npclip(-c2[i] / p01_npmax(ds[i], 0.05) * grad[i], -PACK_AMAX, PACK_AMAX)).collect();
        let vs: Vec<f64> = ds.iter().map(|x| p01_npclip(*x, PACK_VISC_MIN, 1.0)).collect();
        let have: Vec<bool> = raw.iter().map(|x| *x > 0.0).collect();
        let share = |k: usize| -> Vec<f64> {
            let rk = row(k);
            (0..nb).map(|i| { let q = rk[i] / p01_npmax(raw[i], 1.0); if have[i] { q } else { 0.0 } }).collect()
        };
        let fa = share(1);
        s.set("rad_fa", ema(&s.g("rad_fa"), &fa));
        let fr = share(7);
        s.set("rad_f", ema(&s.g("rad_f"), &fr));
        let fp = share(2);
        s.set("rad_p", ema(&s.g("rad_p"), &fp));
        let n0v = s.g("rad_n");
        let n0: Vec<f64> = if n0v.is_none() {
            let mut z = vec![0.0; 3 * nb];
            for i in 0..nb { z[2 * nb + i] = 1.0; }
            z
        } else { n0v.fvec() };
        let t0v = s.g("rad_t");
        let t0: Vec<f64> = if t0v.is_none() { vec![PLANE_T0; nb] } else { t0v.fvec() };
        let cnt_: Vec<f64> = raw.iter().map(|x| p01_npmax(*x, 1.0)).collect();
        let mut Ls = vec![0.0; 3 * nb];
        for r in 0..3 {
            let rk = row(3 + r);
            for i in 0..nb { Ls[r * nb + i] = (rk[i] - PLANE_FIX * raw[i]) / (PLANE_FIX * cnt_[i]); }
        }
        // np.linalg.norm(.., axis=0) = sqrt((x0^2 + x1^2) + x2^2)
        let colnorm = |m: &[f64], i: usize| -> f64 {
            ((m[i] * m[i] + m[nb + i] * m[nb + i]) + m[2 * nb + i] * m[2 * nb + i]).sqrt()
        };
        let Ln: Vec<f64> = (0..nb).map(|i| colnorm(&Ls, i)).collect();
        let mut n1 = vec![0.0; 3 * nb];
        for i in 0..nb {
            let dom = have[i] && Ln[i] > PLANE_DOM;
            for r in 0..3 {
                let q = Ls[r * nb + i] / p01_npmax(Ln[i], 1e-12);
                n1[r * nb + i] = if dom { q } else { n0[r * nb + i] };
            }
        }
        for i in 0..nb {
            let sdot = (n1[i] * n0[i] + n1[nb + i] * n0[nb + i]) + n1[2 * nb + i] * n0[2 * nb + i];
            if sdot < 0.0 {
                for r in 0..3 { n1[r * nb + i] = -n1[r * nb + i]; }
            }
        }
        let mut nn = vec![0.0; 3 * nb];
        for r in 0..3 {
            for i in 0..nb {
                let j = r * nb + i;
                let e = (1.0 - em) * n0[j] + em * n1[j];
                nn[j] = if have[i] { e } else { n0[j] };
            }
        }
        for i in 0..nb { nn[2 * nb + i] += 1e-6; }
        let nrm: Vec<f64> = (0..nb).map(|i| p01_npmax(colnorm(&nn, i), 1e-12)).collect();
        for r in 0..3 { for i in 0..nb { nn[r * nb + i] /= nrm[i]; } }
        let t1: Vec<f64> = (0..nb).map(|i| row(6)[i] / (PLANE_FIX * cnt_[i])).collect();
        s.set("rad_n", V::arr(Arr { dtype: "f8", shape: vec![3, nb], data: nn.clone() }));
        let rt: Vec<f64> = (0..nb).map(|i| { let e = (1.0 - em) * t0[i] + em * t1[i]; if have[i] { e } else { t0[i] } }).collect();
        s.set("rad_t", V::arr1(rt.clone()));
        w.set("rad_prof", tup![V::arr1(rc.clone()), s.gk("rad_d"), s.gk("rad_f"), s.gk("rad_p")]);   // 2026-11-05 RETRO FEED
        let rd = s.gk("rad_d").fvec();                        // 2026-11-21 MINIMAP REAL RING: the map's planes + densities
        self.hud_ring_src(&rc, &rd, [&nn[0..nb], &nn[nb..2 * nb], &nn[2 * nb..3 * nb]]);
        let sense: Vec<f64> = s.gk("rad_fa").fvec().iter().map(|x| 1.0 - 2.0 * x).collect();
        self._polar_src(w, &rc, &rd, &nn[0..nb], &nn[nb..2 * nb], &nn[2 * nb..3 * nb], &sense);   // 11-21 POLAR SENSE
        let mut pk: Vec<f64> = Vec::with_capacity(7 * nb);
        pk.extend_from_slice(&a);
        pk.extend_from_slice(&vs);
        pk.extend_from_slice(&sense);
        pk.extend_from_slice(&nn);
        pk.extend_from_slice(&rt);
        let pbytes: Vec<u8> = pk.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect();
        api.tex_write(&s.gk("pack"), &pbytes, None);
        let sel_mean = |m: &dyn Fn(usize) -> bool| -> f64 {
            let v: Vec<f64> = (0..nb).filter(|i| m(*i)).map(|i| ds[i]).collect();
            np::np_mean(&v)
        };
        let cov: Vec<f64> = (0..nb).filter(|i| rc[*i] > R_IN && rc[*i] < R_OUT).map(|i| if ds[i] > 0.3 { 1.0 } else { 0.0 }).collect();
        w.set("ring_cover", V::F(np::np_mean(&cov)));
        let dmax = p01_npmaxall(&ds);
        w.set("ring_dpeak", V::F(dmax));
        let now = self.clock.time();
        if now - s.get_or("pack_t_log", 0.0).f() > 30.0 {
            s.set("pack_t_log", V::F(now));
            let amax = p01_npmaxall(&a.iter().map(|x| x.abs()).collect::<Vec<f64>>());
            let edge_i = (0..nb).find(|i| ds[*i] > 0.3).unwrap_or(0);
            let msg = format!(
                "ringbox: PACKING peak density x{} of a fresh ring | cover {} % (bins {}-{} above 0.3) | push max {} | INNER r<1.35 mean x{} edge {}, OUTER 1.6-2.4 mean x{}",
                pyfmt::fmt(dmax, ".2f"), pyfmt::fmt(100.0 * w.gk("ring_cover").f(), ".0f"), pyfmt::repr_f(R_IN),
                pyfmt::repr_f(R_OUT), pyfmt::fmt(amax, ".4f"), pyfmt::fmt(sel_mean(&|i| rc[i] < 1.35), ".2f"),
                pyfmt::fmt(rc[edge_i], ".2f"), pyfmt::fmt(sel_mean(&|i| rc[i] > 1.6 && rc[i] < 2.4), ".2f"));
            self.eprint(msg);
            // np.arange(0.6, 2.6, 0.1): len = ceil((stop - start) / step); x[i] = start + i * (x[1] - x[0])
            let (st0, stp) = (0.6f64, 0.1f64);
            let len = ((2.6f64 - st0) / stp).ceil() as usize;
            let x1 = st0 + stp;
            let delta = x1 - st0;
            let mut parts: Vec<String> = vec![];
            for i in 0..len {
                let e0 = if i == 0 { st0 } else if i == 1 { x1 } else { st0 + i as f64 * delta };
                let m = sel_mean(&|j| rc[j] >= e0 && rc[j] < e0 + 0.1);
                parts.push(format!("{}:{}", pyfmt::fmt(e0, ".1f"), pyfmt::fmt(m, ".2f")));
            }
            self.eprint(format!("ringbox: PROFILE (x fresh, 0.1 bins) {}", parts.join(" ")));   // TEMP 2026-11-05 inner ring
        }
        V::None
    }
}

/// _xbdz on a float
fn p01_xbdz(v: f64) -> f64 { if v.abs() < XB_DZ { 0.0 } else { v } }
