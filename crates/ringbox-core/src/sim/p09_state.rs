#![allow(unused_imports, unused_variables, unused_mut, unreachable_code)]
use crate::rb::{Api, Rb};
use crate::value::{Arr, V, V3};
use crate::consts::*;
use crate::np;
use crate::pyfmt;
use crate::{dict, list, tup};

/// sim.py _TEX_DT: the texture dtypes a save image may have (KeyError otherwise)
fn p09_tex_dt(dt: &str) -> &'static str {
    match dt {
        "f4" => "f4",
        "u4" => "u4",
        "f2" => "f2",
        "i4" => "i4",
        _ => panic!("KeyError: {}", pyfmt::repr_str(dt)),
    }
}

/// `x in REMOVED_MODES` (x any value: only a str can match)
fn p09_removed(x: &V) -> bool {
    match x { V::S(s) => REMOVED_MODES.contains(&&**s), _ => false }
}

/// a C-ordered float32 array of shape (n, 4) as an Arr (values kept as f64 of the f32s)
fn p09_f4_rows(data: Vec<f32>) -> V {
    let n = data.len() / 4;
    V::arr(Arr { dtype: "f4", shape: vec![n, 4], data: data.into_iter().map(|x| x as f64).collect() })
}

/// x.tobytes() of an array (its own dtype)
fn p09_tobytes(a: &V) -> Vec<u8> {
    let a = a.arr_ref();
    crate::pickle::encode(a.dtype, &a.data)
}

/// np.zeros(3)
fn p09_zeros3() -> V { V::from([0.0, 0.0, 0.0]) }

/// _grains_init's numpy part: (P, V) rows of 4 float32 for n grains (default_rng(1), bit-exact)
fn p09_grains(n: usize) -> (Vec<f32>, Vec<f32>) {
    let mut rng = P09Rng::new(1);
    let lo = R_IN.powf(2.0);
    let hi = R_OUT.powf(2.0);
    let r: Vec<f64> = (0..n).map(|_| rng.uniform(lo, hi).sqrt()).collect();
    let th: Vec<f64> = (0..n).map(|_| rng.uniform(0.0, 2.0 * std::f64::consts::PI)).collect();
    let z: Vec<f64> = (0..n).map(|_| rng.normal(0.0, 0.004)).collect();
    let v: Vec<f64> = (0..n).map(|i| (1.0 / r[i]).sqrt() * (1.0 + rng.normal(0.0, 0.001))).collect();
    let mut P = vec![0.0f32; n * 4];
    let mut Vv = vec![0.0f32; n * 4];
    for i in 0..n {
        let (c, s) = (th[i].cos(), th[i].sin());
        P[4 * i] = (r[i] * c) as f32;
        P[4 * i + 1] = (r[i] * s) as f32;
        P[4 * i + 2] = z[i] as f32;
        P[4 * i + 3] = 1.0;                                     // w = 1 alive, 0 absorbed
        Vv[4 * i] = (-v[i] * s) as f32;
        Vv[4 * i + 1] = (v[i] * c) as f32;
    }
    for i in 0..n {
        Vv[4 * i + 2] = rng.normal(0.0, 0.002) as f32;
    }
    (P, Vv)
}

impl Rb {
    /// `def _grains_init(n):`  (reference line 6761)
    /// Grains on circular orbits around the star (massless: their speed is the two-body speed around the star);
    /// surface density ~ flat between R_IN and R_OUT, a hair of thickness (z ~ 0.004) and eccentricity.
    /// (Phone: brain.py replaces it by `lambda n: (np.zeros((1, 4), "f4"), np.zeros((1, 4), "f4"))` = self.phone_grains.)
    /// numpy's default_rng(1) stream is reproduced bit-exactly (P09Rng: SeedSequence + PCG64 + ziggurat normal).
    pub fn _grains_init(&mut self, n: &V) -> V {
        if self.phone_grains {
            return tup![p09_f4_rows(vec![0.0; 4]), p09_f4_rows(vec![0.0; 4])];
        }
        let (P, Vv) = p09_grains(n.us());
        tup![p09_f4_rows(P), p09_f4_rows(Vv)]
    }

    /// `def _reset(api, s, why):`  (reference line 6777)
    pub fn _reset(&mut self, api: &mut dyn Api, s: &V, why: &V) -> V {
        let w = self.new_world();
        s.set("w", w);
        // DESKTOP (ringbox-py): the grain pool comes from the Python side as bytes (numpy's _grains_init + this same
        // scatter): 51M grains as f64 arrays here would be 1.6 GB per array. The phone (phone_grains) and tests run below.
        if let Some(mut hook) = self.grains_hook.take() {
            let (pb, vb) = hook(self.GW * self.GH);
            self.grains_hook = Some(hook);
            api.tex_write(&s.gk("gpos"), &pb, None);
            api.tex_write(&s.gk("gvel"), &vb, None);
            return self.p09_reset_rest(api, s, why);
        }
        let pv = self._grains_init(&V::I(self.GW * self.GH));
        let (P, Vg) = (pv.at(0), pv.at(1));
        // ROOM TO OVERFILL (2026-11-02): the rest of the pool = free slots, SCATTERED -- the debris spawner scans a window of
        // the pool assuming free slots are spread evenly (a contiguous free block made ~half the debris "no free slot" dust)
        {
            let mut a = P.arr_mut();
            let rows = a.shape[0];
            let mut rng = P09Rng::new(7);
            let fill = RING_FILL0 as f32;                         // numpy 2: a Python float vs a float32 array compares in float32
            for i in 0..rows {
                if rng.next_float() >= fill {
                    a.data[4 * i + 3] = 0.0;
                }
            }
        }
        api.tex_write(&s.gk("gpos"), &p09_tobytes(&P), None);
        api.tex_write(&s.gk("gvel"), &p09_tobytes(&Vg), None);
        self.p09_reset_rest(api, s, why)
    }

    /// _reset() after the grain pool is written (ejecta pool, counters, grab, the log line)
    fn p09_reset_rest(&mut self, api: &mut dyn Api, s: &V, why: &V) -> V {
        let Z = vec![0u8; (self.EW * self.EW * 4 * 4) as usize];   // the ejecta pool starts empty (w = 0 = no grain)
        api.tex_write(&s.gk("epos"), &Z, None);
        api.tex_write(&s.gk("evel"), &Z, None);
        s.set("e_off", 0i64);
        s.set("e_wrapped", false);
        s.set("e_seed", 1i64);
        api.tex_write(&s.gk("cnt"), &[0u8; 16 * 4], None);
        s.set("cnt_t", 0.0);
        s.set("cnt_pending", false);
        s.set("cnt_names", list![]);
        s.set("g_off", 0i64);
        s.set("grab", dict! {"on" => false, "held" => list![], "pv" => V::None, "vel" => p09_zeros3()});
        if s.gk("w").gk("sim").is_none() {
            self.eprint("ringbox: REBOUND NOT INSTALLED -- nothing moves");
        } else {
            let gm: Vec<String> = MOONS.iter().map(|m| pyfmt::fmt(m.2, ".0e")).collect();
            let msg = format!(
                "ringbox: {} -- REBOUND {} IAS15, star + {} moons (GM {}), {} ring grains in a pool of {}, box half-width {}",
                why.pystr(), "5.2.2", N_MOONS, gm.join(", "), self.N_RING0, self.GW * self.GH, pyfmt::fmt(BOX_W, ".1f"));
            self.eprint(msg);
        }
        V::None
    }

    /// `def setup(api):`  (reference line 6801)
    pub fn setup(&mut self, api: &mut dyn Api) -> V {
        let s = self.s.clone();
        s.set("k_clear", api.kernel("ring.comp", "CLEAR"));
        s.set("k_grain", api.kernel("ring.comp", "GRAIN"));
        s.set("gpos", api.texture2d("gpos", (self.GW, self.GH), "rgba32f", true));
        s.set("gvel", api.texture2d("gvel", (self.GW, self.GH), "rgba32f", true));
        s.set("k_spawn", api.kernel("ring.comp", "SPAWN"));
        s.set("k_spawnr", api.kernel("ring.comp", "SPAWNR"));
        s.set("k_shift", api.kernel("ring.comp", "SHIFT"));       // 2026-10-24 star-centred frame
        s.set("epos", api.texture2d("epos", (self.EW, self.EW), "rgba32f", true));
        s.set("evel", api.texture2d("evel", (self.EW, self.EW), "rgba32f", true));
        let c = api.ctx_texture("cnt", (16, 1), 1, "u4");          // RING GAUGE counters (ring.comp cntImg)
        api.tex_filter_nearest(&c);
        s.set("cnt", c);
        let g4 = api.ctx_texture("grid", (RING_GRID_N, RING_GRID_N), 1, "u4");   // RING PULLS BACK density grid (ring.comp gridImg)
        api.tex_filter_nearest(&g4);
        api.tex_write(&g4, &vec![0u8; (RING_GRID_N * RING_GRID_N * 4) as usize], None);
        s.set("grid", g4);
        s.set("grid_pending", false);
        s.set("grid_t", 0.0);
        let cd = api.ctx_texture("catd", (RING_GRID_N, RING_GRID_N), 1, "f4");   // RING CATCH density (ring.comp catImg)
        api.tex_write(&cd, &vec![0u8; (RING_GRID_N * RING_GRID_N * 4) as usize], None);
        s.set("catd", cd);
        s.set("cat_seed", 0i64);
        let rd = api.ctx_texture("rad", (RAD_NB, RAD_ROWS), 1, "u4");   // RING PACKING profile counters (radImg; 8 rows POLAR RING)
        api.tex_filter_nearest(&rd);                              // row 1 = retrograde per bin (DUAL RING 2026-11-04)
        api.tex_write(&rd, &vec![0u8; (RAD_ROWS * RAD_NB * 4) as usize], None);
        let pk = api.ctx_texture("pack", (RAD_NB, PACK_ROWS), 1, "f4");   // RING PACKING push + viscosity + flow + plane n + thickness
        let nb = RAD_NB as usize;
        let mut pack: Vec<f64> = Vec::with_capacity(7 * nb);
        for row in [0.0, 1.0, 1.0, 0.0, 0.0, 1.0, PLANE_T0] {
            pack.extend(std::iter::repeat(row).take(nb));
        }
        api.tex_write(&pk, &crate::pickle::encode("f4", &pack), None);
        s.set("rad", rd);
        s.set("pack", pk);
        s.set("rad_pending", false);
        s.set("rad_d", V::None);
        s.set("pack_t_log", 0.0);
        let cv = self.hand_canvas(api);
        let (cw, ch) = (cv.at(0).i(), cv.at(1).i());
        s.set("canvas", tup![cw, ch]);
        let g = api.ctx_texture("acc", (cw, ch), 1, "u4");
        api.tex_filter_nearest(&g);
        s.set("acc", g.clone());
        api.expose("u_acc", &g);
        let gh = api.ctx_texture("acc_hot", (cw, ch), 1, "u4");  // SUBLIMATION glow accumulator (ring.comp accHotImg)
        api.tex_filter_nearest(&gh);
        s.set("acc_hot", gh.clone());
        api.expose("u_accHot", &gh);
        let gt = api.ctx_texture("acc_tag", (cw, ch), 1, "u4");  // DEBRIS ORIGIN accumulator (ring.comp accTagImg, 2026-10-26)
        s.set("acc_tag", gt.clone());
        api.expose("u_accTag", &gt);
        s.set("t_log", 0.0);
        s.set("itime", 0.0);
        self._reset(api, &s, &V::s("fresh system"));
        V::None
    }

    /// `def _img_array(t):`  (reference line 6861)
    /// t.read() needs the api, which this universal signature lacks: save_state uses p09_img_array(api, t). Calling
    /// this one is a bug (see the report: add `api` to the stub).
    pub fn _img_array(&mut self, t: &V) -> V {
        panic!("_img_array needs the api (tex.read()): use Rb::p09_img_array(api, t)")
    }

    /// _img_array(t) with the api that reads the texture
    pub fn p09_img_array(&mut self, api: &mut dyn Api, t: &V) -> V {
        let (w, h, comps, dt) = api.tex_info(t);
        let code = p09_tex_dt(&dt);
        let raw = api.tex_read(t);
        let data = crate::pickle::decode(code, &raw, false).unwrap_or_else(|e| panic!("ValueError: {e}"));
        let shape = vec![h as usize, w as usize, comps as usize];
        assert!(data.len() == shape.iter().product::<usize>(),
            "ValueError: cannot reshape array of size {} into shape ({}, {}, {})", data.len(), h, w, comps);
        V::arr(Arr { dtype: code, shape, data })
    }

    /// `def _fill_missing(dst, fresh):`  (reference line 6865)
    /// Only ever ADDS keys: whatever a newer sim put into new_world() since the save gets its fresh default.
    pub fn _fill_missing(&mut self, dst: &V, fresh: &V) -> V {
        for (k, v) in fresh.items() {
            if k.str_eq("sim") {
                continue;
            }
            if !dst.has(k.clone()) {
                dst.set(k, v);
            } else if v.is_dict() && dst.gk(k.clone()).is_dict() {
                let d = dst.gk(k);
                self._fill_missing(&d, &v);
            }
        }
        V::None
    }

    /// `def save_world(api):`  (reference line 6876)
    /// The CPU half of a save: (meta, py) -- pickle py RIGHT AWAY (it is the live world). The phone brain calls this
    /// one (its GPU images are ShaderEditor's); the desktop's save_state adds the images.
    pub fn save_world(&mut self, api: &mut dyn Api) -> V {
        let s = self.s.clone();
        let w = s.gk("w");
        if w.gk("sim").is_none() {
            panic!("RuntimeError: REBOUND is not installed -- there is no world to save");
        }
        let ss = V::new_dict();
        for k in SAVE_KEYS {
            if s.has(*k) {
                ss.set(*k, s.gk(*k));
            }
        }
        let py = dict! {"w" => w.clone(), "s" => ss};
        let held = self._SAVE_HUD.gk("text");                     // the summary = the world, never the remote's pick line
        self._SAVE_HUD.set("text", V::None);
        let lines = self._hud_text(&w);
        self._SAVE_HUD.set("text", held);
        let summary = lines.iter_vec().iter()
            .map(|line| line.as_str().split_whitespace().collect::<Vec<_>>().join(" "))
            .collect::<Vec<_>>().join(" | ");
        let ring_frac = w.get_or("ring_frac", 0.0).f();
        let ring_retro = w.get_or("ring_retro", 0.0).f();
        let meta = dict! {
            "version" => SAVE_VERSION,
            "pool" => list![self.GW, self.GH],
            "ew" => self.EW,
            "t_sim" => self.sim_t(&w),
            "summary" => summary,
            "ring_pct" => np::pyround_n(100.0 * ring_frac, 1),
            "retro_pct" => np::pyround_n(100.0 * ring_retro, 1),
            "mode" => w.g("mode").pystr(),
        };
        tup![meta, py]
    }

    /// `def save_state(api):`  (reference line 6897)
    pub fn save_state(&mut self, api: &mut dyn Api) -> V {
        let mp = self.save_world(api);
        let (meta, py) = (mp.at(0), mp.at(1));
        let arrays = V::new_dict();
        for k in SAVE_IMAGES {
            let t = self.s.gk(*k);
            let a = self.p09_img_array(api, &t);
            arrays.set(*k, a);
        }
        tup![meta, py, arrays]
    }

    /// `def _check_world(meta, py):`  (reference line 6903)
    pub fn _check_world(&mut self, meta: &V, py: &V) -> V {
        if meta.get_or("version", 0i64).i() != SAVE_VERSION {
            panic!("ValueError: save format v{}, this sim reads v{}", meta.g("version").pystr(), SAVE_VERSION);
        }
        let pw = py.g("w");
        let sim = if pw.truthy() { pw.g("sim") } else { V::None };
        if sim.is_none() {
            panic!("ValueError: the save holds no REBOUND world");
        }
        V::None
    }

    /// `def load_world(api, meta, py):`  (reference line 6912)
    /// The CPU half of a load (checks first, then replaces the live world); the phone brain calls this one.
    pub fn load_world(&mut self, api: &mut dyn Api, meta: &V, py: &V) -> V {
        self._check_world(meta, py);
        let s = self.s.clone();
        let w = py.gk("w");
        let fresh = self.new_world();
        self._fill_missing(&w, &fresh);
        self._merge_resolver(&w);                                  // w["sim"].collision_resolve = _merge_resolver(w)
        s.set("w", w.clone());
        let saved_s = { let x = py.g("s"); if x.truthy() { x } else { V::new_dict() } };
        for k in SAVE_KEYS {                                       // one the save lacks = its default, never the
            if saved_s.has(*k) {                                   // old world's (a stale splash / timer)
                s.set(*k, saved_s.gk(*k));
            } else {
                s.pop(*k);
            }
        }
        s.set("cnt_t", 0.0);                                       // readbacks in flight belonged to the old world
        s.set("cnt_pending", false);
        s.set("cnt_names", list![]);
        s.set("grid_pending", false);
        s.set("rad_pending", false);
        s.set("grab", dict! {"on" => false, "held" => list![], "pv" => V::None, "vel" => p09_zeros3()});
        self.STAR_LUM = w.get_or("star_lum", 1.0).f();
        self._RIDE.upd(&[("ro", V::None), ("at", V::None), ("dir", V::None)]);   // a ride / lock may name a body that is gone
        self._FLY.upd(&[("lock", V::None), ("form", V::B(false))]);
        self._KNOB.set("t", -1e9);                                 // sim-time timers: the saved clock may be earlier
        self.rb_B.upd(&[("t", V::F(-1e9)), ("prev", V::None), ("ledger", V::None)]);
        let slot = meta.get_or("slot", "?").pystr();
        let saved = meta.get_or("saved", "?").pystr();
        w.gk("log").push(format!("SAVE STATE '{slot}' loaded (saved {saved})"));
        let t = self.sim_t(&w);
        let summ = meta.get_or("summary", "").pystr();
        self.eprint(format!("ringbox: SAVE STATE '{slot}' loaded -- sim t {}, {summ}", pyfmt::fmt(t, ".0f")));
        meta.get_or("summary", "")
    }

    /// `def load_state(api, meta, py, arrays):`  (reference line 6941)
    pub fn load_state(&mut self, api: &mut dyn Api, meta: &V, py: &V, arrays: &V) -> V {
        let s = self.s.clone();
        self._check_world(meta, py);
        for k in SAVE_IMAGES {
            let (a, t) = (arrays.g(*k), s.gk(*k));
            let (tw, th, tc, tdt) = api.tex_info(&t);
            let want = [th as usize, tw as usize, tc as usize];
            if a.is_none() {
                panic!("ValueError: the save has no '{k}' image");
            }
            let (shape, dtype) = { let a = a.arr_ref(); (a.shape.clone(), a.dtype) };
            if shape[..] != want[..] || dtype != p09_tex_dt(&tdt) {
                panic!("ValueError: '{k}' was saved {}x{}, the live one is {}x{}{}", shape[1], shape[0], want[1], want[0],
                    if *k == "gpos" || *k == "gvel" { " (a different grain pool: ~/bin/ringbox-grains)" } else { "" });
            }
        }
        // ---- checks passed: from here on the live world is replaced ----
        let msg = self.load_world(api, meta, py);
        for k in SAVE_IMAGES {
            let a = arrays.gk(*k);
            api.tex_write(&s.gk(*k), &p09_tobytes(&a), None);
        }
        msg
    }

    /// `def fresh_state(api):`  (reference line 6959)
    /// `backdrop-savestate fresh` (2026-11-04): a fresh world, the same as the hand's reset.
    pub fn fresh_state(&mut self, api: &mut dyn Api) -> V {
        let s = self.s.clone();
        self._reset(api, &s, &V::s("fresh world (save states)"));
        V::s("fresh world")
    }

    /// `def empty_world():`  (reference line 6965)
    /// 2026-11-04 EMPTY START (user: "no grain no moons"): a fresh world minus the three moons -- their slots stay, so the
    /// team's AUTO REFILL lifts new ones from the star -- and an empty ring book (the slot tool saves it with zero grains).
    pub fn empty_world(&mut self) -> V {
        let w = self.new_world();
        if w.gk("sim").is_none() {
            return w;
        }
        for m in MOONS {
            let nm = V::s(m.0);
            if w.gk("ids").contains(&nm) {
                let k = self.id_index(&w, &nm);
                self.sim_remove(&w, k);
                w.gk("ids").remove_item(&nm);
                w.gk("heat").pop(nm);
            }
        }
        w.upd(&[("ring_live", V::I(0)), ("ring_frac", V::F(0.0)), ("mass_total0", V::F(1.0))]);
        let e0 = self.energy(&w);
        let l0 = self.ang_mom(&w);
        w.set("E0", e0);
        w.set("L0", l0);
        w.gk("log").push("EMPTY START: no moons, no ring -- the team lifts new moons from the star");
        w
    }

    /// `def _pick(w, ro, rd):`  (reference line 6982)
    pub fn _pick(&mut self, w: &V, ro: &V, rd: &V) -> V {
        let B = self.bodies(w).slice(Some(1), None);
        if !B.truthy() {
            return V::None;
        }
        let bs = B.iter_vec();
        let centres = V::list(bs.iter().map(|b| b.at(1)).collect());
        let radii = V::list(bs.iter().map(|b| b.at(2)).collect());
        let r = self.hand_pick(ro, rd, &centres, &radii, &V::F(PICK_SLACK));
        let i = r.at(0);
        if i.is_none() { V::None } else { bs[i.us()].at(5) }
    }

    /// `def _ray_hits_star(w, ro, rd):`  (reference line 6990)
    /// Does the hand's ray hit the star's disc (a little slack, like the moon pick)?
    pub fn _ray_hits_star(&mut self, w: &V, ro: &V, rd: &V) -> V {
        let st = self.part(w, 0).pt();
        let oc = np::sub3(st.xyz(), ro.v3());
        let rdv = rd.v3();
        let tc = np::dot3(oc, rdv);
        if tc <= 0.0 {
            return V::B(false);
        }
        let d2 = np::dot3(oc, oc) - tc * tc;
        let r = st.r * 1.25;
        V::B(d2 < r * r)
    }

    /// `def _ring_point(w, ro, rd):`  (reference line 7002)
    /// Where the hand's ray meets the ring plane (the star's z), if it does (and not absurdly far).
    pub fn _ring_point(&mut self, w: &V, ro: &V, rd: &V) -> V {
        let sz = self.part(w, 0).pt().z;
        let (rov, rdv) = (ro.v3(), rd.v3());
        if rdv[2].abs() < 1e-6 {
            return V::None;
        }
        let t = (sz - rov[2]) / rdv[2];
        if t <= 0.0 {
            return V::None;
        }
        let P = np::add3(rov, np::scale3(rdv, t));
        if np::norm3(np::sub3(P, self.part(w, 0).xyz())) < BOX_W { V::from(P) } else { V::None }
    }

    /// `def _grab(api, s, xy, held, dt):`  (reference line 7014)
    pub fn _grab(&mut self, api: &mut dyn Api, s: &V, xy: &V, held: &V, dt: &V) -> V {
        let g = s.gk("grab");
        let w = s.gk("w");
        let cam = self.camera();
        let (ro, fw, rt, up) = (cam.at(0), cam.at(1), cam.at(2), cam.at(3));
        let canvas = self.hand_canvas(api);
        let fov = self.cam_fov();
        let rr = self.hand_ray(&xy.at(0), &xy.at(1), &canvas, &ro, &fw, &rt, &up, &fov);
        let (ro, rd) = (rr.at(0), rr.at(1));
        let (rov, rdv) = (ro.v3(), rd.v3());
        let rate = SIM_RATE * self.SIM_SPEED;                      // SIM SPEED: the hand moves things at the same screen speed
        let held = held.truthy();
        let on = g.gk("on").truthy();
        if held && !on {                                           // PRESS: catch the moon under the cursor
            let k = self._pick(&w, &ro, &rd);
            g.set("held", list![]);
            if k.is_some() {
                let p = self.part(&w, k.us());
                let nm = w.gk("ids").at(k.i());
                let depth = np::dot3(np::sub3(p.xyz(), rov), rdv);
                g.set("held", list![tup![nm.clone(), depth]]);
                w.gk("log").push(format!("HAND grab {}", nm.pystr()));
            } else {
                let pl = self._ring_point(&w, &ro, &rd);           // no moon under the cursor: PLOW the ring
                g.set("plow", pl.clone());
                if pl.is_some() {
                    w.gk("log").push("HAND plows the ring");
                }
            }
            g.set("on", true);
            g.set("pv", V::None);
            g.set("vel", p09_zeros3());
        } else if held && on {                                     // HOLD: drag at the moon's own depth
            if g.g("plow").is_some() {
                let pl = self._ring_point(&w, &ro, &rd);
                g.set("plow", pl);
            }
            for it in g.gk("held").iter_vec() {
                let (nm, depth) = (it.at(0), it.at(1).f());
                if !w.gk("ids").contains(&nm) {
                    continue;
                }
                let k = self.id_index(&w, &nm);
                let P = np::add3(rov, np::scale3(rdv, depth));
                let dtf = dt.f();
                if g.gk("pv").is_some() && dtf > 1e-4 {
                    let (vel, pv) = (g.gk("vel").v3(), g.gk("pv").v3());
                    let mut nv = [0.0; 3];
                    for j in 0..3 {
                        nv[j] = 0.7 * vel[j] + 0.3 * (P[j] - pv[j]) / dtf;
                    }
                    g.set("vel", V::from(nv));
                }
                g.set("pv", V::from(P));
                let xyz = self.part(&w, k).xyz();
                let v = np::div3(np::sub3(P, xyz), GRAB_FOLLOW_S * rate);
                self.hand_set_vel(&w, &V::I(k as i64), &V::from(v));
            }
        } else if !held && on {                                    // RELEASE: throw with the cursor's speed
            for it in g.gk("held").iter_vec() {
                let nm = it.at(0);
                if w.gk("ids").contains(&nm) {
                    let v = np::div3(np::scale3(g.gk("vel").v3(), GRAB_THROW), rate);
                    let k = self.id_index(&w, &nm);
                    self.hand_set_vel(&w, &V::I(k as i64), &V::from(v));
                    w.gk("log").push(format!("HAND throw {} at {}", nm.pystr(), pyfmt::fmt(np::norm3(v), ".3f")));
                }
            }
            g.set("on", false);
            g.set("held", list![]);
            g.set("plow", V::None);
        }
        V::None
    }

    /// `def drop_moonlets(w):`  (reference line 7053)
    /// MOONLETS were tried and REMOVED (2026-11-05, scope.md). A world (or save) still holding ml1..ml5 loses them
    /// here, booked like THE EXIT (leave): mass -> mass_out, energy / angular momentum -> E_ext / L_ext. Without this the
    /// old kind() would take them for moons.
    pub fn drop_moonlets(&mut self, w: &V) -> V {
        let sim = w.g("sim");
        let ids = w.gk("ids").iter_vec();
        if sim.is_none() || !ids.iter().any(|nm| nm.as_str().starts_with("ml")) {
            return V::None;
        }
        let gone: Vec<V> = ids.into_iter().filter(|nm| nm.as_str().starts_with("ml")).collect();
        for nm in &gone {
            self.leave(w, nm);
        }
        let names: Vec<String> = gone.iter().map(|x| x.pystr()).collect();
        w.gk("log").push(format!("MOONLETS removed from this world: {}", names.join(", ")));
        V::None
    }

    /// `def drop_removed_modes(w):`  (reference line 7066)
    /// 2026-11-05 MODE STRIP (scope.md): a world / save in a deleted mode (or with a pending request / paused resume
    /// of one) goes to NORMAL, once, logged. PING-PONG leaves like a STAR SLING (C retrograde -> one sling back to
    /// prograde); the deleted formations fly home by RETURN; the rest drop their mode state and go straight to normal.
    pub fn drop_removed_modes(&mut self, w: &V) -> V {
        let (rq, pz) = (w.g("sys_req"), w.g("mode_resume"));
        if rq.is_some() && p09_removed(&rq.g("want")) {
            w.gk("log").push(format!("MODE request {}: removed (2026-11-05) -- dropped", rq.gk("want").pystr()));
            w.set("sys_req", V::None);
        }
        if pz.is_some() && p09_removed(&pz.g("mode")) {
            w.gk("log").push(format!("UPKEEP: {} was removed (2026-11-05) -- no resume", pz.gk("mode").pystr()));
            w.set("mode_resume", V::None);
        }
        let md = w.get_or("mode", MODE_NORMAL);
        if !p09_removed(&md) || w.g("sim").is_none() {
            return V::None;
        }
        w.gk("log").push(format!("MODE {} was removed (2026-11-05 MODE STRIP) -- this world goes to normal", md.pystr()));
        w.set("overtake", V::None);
        w.set("swap", V::None);
        w.set("mode_trim", V::None);
        if md.str_eq(MODE_PING) && w.g("star").is_some() {
            w.gk("star").pop("pp");
            w.set("mode", MODE_STAR);                              // leave it as the star sling it was
            self._mode_set(w, &V::s(MODE_NORMAL), &V::None);
            return V::None;
        }
        w.set("star", V::None);
        w.set("retro", V::None);
        w.gk("team").upd(&[("target", V::None), ("mode", V::None), ("cls", V::None), ("dir", V::None),
            ("J", V::F(0.0)), ("dm", V::F(0.0)), ("prevS", V::new_dict())]);
        w.set("mode", MODE_NORMAL);
        let to = if md.str_eq(MODE_ECC) || md.str_eq(MODE_SHEP) || md.str_eq(MODE_RES) { MODE_RETURN } else { MODE_NORMAL };
        self._mode_set(w, &V::s(to), &V::None);
        V::None
    }

    /// `def speed_input(w, prs):`  (reference line 7094)
    /// SIM SPEED (2026-11-05): the remote's SPEED - / SPEED 1X / SPEED + move one stop on SPEED_LADDER.
    pub fn speed_input(&mut self, w: &V, prs: &V) -> V {
        let mut k = self.speed_index().i();
        if prs.g("SPEED +").truthy() {
            k += 1;
        } else if prs.g("SPEED -").truthy() {
            k -= 1;
        } else if prs.g("SPEED 1X").truthy() {
            k = SPEED_LADDER.iter().position(|x| *x == 1.0).expect("ValueError: 1.0 is not in list") as i64;
        } else {
            return V::None;
        }
        self.speed_set(w, &V::I(k));
        V::None
    }

    /// `def speed_index():`  (reference line 7108)
    /// SIM_SPEED's stop on SPEED_LADDER.
    pub fn speed_index(&mut self) -> V {
        let mut best = 0usize;
        let mut bk = (SPEED_LADDER[0] - self.SIM_SPEED).abs();
        for i in 1..SPEED_LADDER.len() {
            let k = (SPEED_LADDER[i] - self.SIM_SPEED).abs();
            if k < bk {
                best = i;
                bk = k;
            }
        }
        V::I(best as i64)
    }

    /// `def speed_set(w, k):`  (reference line 7113)
    /// SIM SPEED: go to ladder stop k (clamped to the ladder and SPEED_MAX). The phone's top-edge swipe calls this.
    pub fn speed_set(&mut self, w: &V, k: &V) -> V {
        let top = SPEED_LADDER.iter().enumerate().filter(|(_, v)| **v <= self.SPEED_MAX).map(|(i, _)| i as i64).max()
            .expect("ValueError: max() arg is an empty sequence");
        let v = SPEED_LADDER[0i64.max(k.i().min(top)) as usize];
        if v != self.SIM_SPEED {
            self.SIM_SPEED = v;
            self._HUD.set("t", -1e9);                              // redraw the HUD now
            let sub = 1i64.max((self.SIM_SPEED - 1e-9).ceil() as i64);
            w.gk("log").push(format!("SIM SPEED {}x ({} sub-steps per frame)", pyfmt::fmt(self.SIM_SPEED, "g"), sub));
        }
        V::None
    }
}

// ============================================================================== numpy's default_rng, bit-exact
/// numpy.random.default_rng(seed) = Generator(PCG64(SeedSequence(seed))) -- bit-exact for the calls _reset /
/// _grains_init make: uniform(lo, hi, n), normal(loc, scale, n) (ziggurat), random(n, dtype=float32).
struct P09Rng { state: u128, inc: u128, has32: bool, u32buf: u32 }
const P09_PCG_MULT: u128 = (0x2360ED051FC65DA4u128 << 64) | 0x4385DF649FCCF645u128;
impl P09Rng {
    /// SeedSequence(seed).generate_state(4, uint64) -> PCG64 seed / inc
    fn new(seed: u32) -> P09Rng {
        const INIT_A: u32 = 0x43b0d7e5; const MULT_A: u32 = 0x931e8875;
        const INIT_B: u32 = 0x8b51f9dd; const MULT_B: u32 = 0x58f38ded;
        const MIX_L: u32 = 0xca01f9dd; const MIX_R: u32 = 0x4973f715;
        let mut hc = INIT_A;
        let hashmix = |v: u32, hc: &mut u32| -> u32 {
            let mut v = v ^ *hc;
            *hc = hc.wrapping_mul(MULT_A);
            v = v.wrapping_mul(*hc);
            v ^ (v >> 16)
        };
        let mix = |x: u32, y: u32| -> u32 { let r = MIX_L.wrapping_mul(x).wrapping_sub(MIX_R.wrapping_mul(y)); r ^ (r >> 16) };
        let ent = [seed];
        let mut pool = [0u32; 4];
        for i in 0..4 { pool[i] = hashmix(if i < ent.len() { ent[i] } else { 0 }, &mut hc); }
        for s in 0..4 { for d in 0..4 { if s != d { let h = hashmix(pool[s], &mut hc); pool[d] = mix(pool[d], h); } } }
        let mut hb = INIT_B;
        let mut st = [0u32; 8];
        for (i, o) in st.iter_mut().enumerate() {
            let mut v = pool[i % 4] ^ hb;
            hb = hb.wrapping_mul(MULT_B);
            v = v.wrapping_mul(hb);
            *o = v ^ (v >> 16);
        }
        let w = |k: usize| (st[2 * k] as u64) | ((st[2 * k + 1] as u64) << 32);
        let s = ((w(0) as u128) << 64) | w(1) as u128;
        let i = ((w(2) as u128) << 64) | w(3) as u128;
        let mut r = P09Rng { state: 0, inc: (i << 1) | 1, has32: false, u32buf: 0 };
        r.step();
        r.state = r.state.wrapping_add(s);
        r.step();
        r
    }
    fn step(&mut self) { self.state = self.state.wrapping_mul(P09_PCG_MULT).wrapping_add(self.inc); }
    fn next_u64(&mut self) -> u64 {
        self.step();
        let s = self.state;
        (((s >> 64) as u64) ^ (s as u64)).rotate_right((s >> 122) as u32)
    }
    fn next_u32(&mut self) -> u32 {
        if self.has32 { self.has32 = false; return self.u32buf; }
        let n = self.next_u64();
        self.has32 = true;
        self.u32buf = (n >> 32) as u32;
        n as u32
    }
    fn next_double(&mut self) -> f64 { (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0) }
    fn next_float(&mut self) -> f32 { (self.next_u32() >> 8) as f32 * (1.0f32 / 16777216.0f32) }
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 { let rng = hi - lo; lo + rng * self.next_double() }
    fn std_normal(&mut self) -> f64 {
        const R: f64 = 3.6541528853610087963519472518;
        const INV_R: f64 = 0.27366123732975827203338247596;
        loop {
            let mut r = self.next_u64();
            let idx = (r & 0xff) as usize;
            r >>= 8;
            let sign = r & 0x1;
            let rabs = (r >> 1) & 0x000fffffffffffff;
            let mut x = rabs as f64 * f64::from_bits(P09_ZIG_WI[idx]);
            if sign & 0x1 != 0 { x = -x; }
            if rabs < P09_ZIG_KI[idx] { return x; }
            if idx == 0 {
                loop {
                    let xx = -INV_R * (-self.next_double()).ln_1p();
                    let yy = -(-self.next_double()).ln_1p();
                    if yy + yy > xx * xx {
                        return if (rabs >> 8) & 0x1 != 0 { -(R + xx) } else { R + xx };
                    }
                }
            } else {
                let fi = |k: usize| f64::from_bits(P09_ZIG_FI[k]);
                if (fi(idx - 1) - fi(idx)) * self.next_double() + fi(idx) < (-0.5 * x * x).exp() { return x; }
            }
        }
    }
    fn normal(&mut self, loc: f64, scale: f64) -> f64 { loc + scale * self.std_normal() }
}
/// numpy's ziggurat tables (ki_double; wi_double / fi_double as f64 bits), copied from numpy 2.x's compiled
/// random module (numpy/random/src/distributions/ziggurat_constants.h).
const P09_ZIG_KI: [u64; 256] = [
    0x000ef33d8025ef6a, 0x0000000000000000, 0x000c08be98fbc6a8, 0x000da354fabd8142, 0x000e51f67ec1eeea, 0x000eb255e9d3f77e,
    0x000eef4b817ecab9, 0x000f19470afa44aa, 0x000f37ed61ffcb18, 0x000f4f469561255c, 0x000f61a5e41ba396, 0x000f707a755396a4,
    0x000f7cb2ec28449a, 0x000f86f10c6357d3, 0x000f8fa6578325de, 0x000f9724c74dd0da, 0x000f9da907dbf509, 0x000fa360f581fa74,
    0x000fa86fde5b4bf8, 0x000facf160d354dc, 0x000fb0fb6718b90f, 0x000fb49f8d5374c6, 0x000fb7ec2366fe77, 0x000fbaece9a1e50e,
    0x000fbdab9d040bed, 0x000fc03060ff6c57, 0x000fc2821037a248, 0x000fc4a67ae25bd1, 0x000fc6a2977aee31, 0x000fc87aa92896a4,
    0x000fca325e4bde85, 0x000fcbcce902231a, 0x000fcd4d12f839c4, 0x000fceb54d8fec99, 0x000fd007bf1dc930, 0x000fd1464dd6c4e6,
    0x000fd272a8e2f450, 0x000fd38e4ff0c91e, 0x000fd49a9990b478, 0x000fd598b8920f53, 0x000fd689c08e99ec, 0x000fd76ea9c8e832,
    0x000fd848547b08e8, 0x000fd9178bad2c8c, 0x000fd9dd07a7add2, 0x000fda9970105e8c, 0x000fdb4d5dc02e20, 0x000fdbf95c5bfcd0,
    0x000fdc9debb99a7d, 0x000fdd3b8118729d, 0x000fddd288342f90, 0x000fde6364369f64, 0x000fdeee708d514e, 0x000fdf7401a6b42e,
    0x000fdff46599ed40, 0x000fe06fe4bc24f2, 0x000fe0e6c225a258, 0x000fe1593c28b84c, 0x000fe1c78cbc3f99, 0x000fe231e9db1caa,
    0x000fe29885da1b91, 0x000fe2fb8fb54186, 0x000fe35b33558d4a, 0x000fe3b799d0002a, 0x000fe410e99ead7f, 0x000fe46746d47734,
    0x000fe4bad34c095c, 0x000fe50baed29524, 0x000fe559f74ebc78, 0x000fe5a5c8e41212, 0x000fe5ef3e138689, 0x000fe6366fd91078,
    0x000fe67b75c6d578, 0x000fe6be661e11aa, 0x000fe6ff55e5f4f2, 0x000fe73e5900a702, 0x000fe77b823e9e39, 0x000fe7b6e37070a2,
    0x000fe7f08d774243, 0x000fe8289053f08c, 0x000fe85efb35173a, 0x000fe893dc840864, 0x000fe8c741f0cebc, 0x000fe8f9387d4ef6,
    0x000fe929cc879b1d, 0x000fe95909d388ea, 0x000fe986fb939aa2, 0x000fe9b3ac714866, 0x000fe9df2694b6d5, 0x000fea0973abe67c,
    0x000fea329cf166a4, 0x000fea5aab32952c, 0x000fea81a6d5741a, 0x000feaa797de1cf0, 0x000feacc85f3d920, 0x000feaf07865e63c,
    0x000feb13762fec13, 0x000feb3585fe2a4a, 0x000feb56ae3162b4, 0x000feb76f4e284fa, 0x000feb965fe62014, 0x000febb4f4cf9d7c,
    0x000febd2b8f449d0, 0x000febefb16e2e3e, 0x000fec0be31ebde8, 0x000fec2752b15a15, 0x000fec42049dafd3, 0x000fec5bfd29f196,
    0x000fec75406ceef4, 0x000fec8dd2500cb4, 0x000feca5b6911f12, 0x000fecbcf0c427fe, 0x000fecd38454fb15, 0x000fece97488c8b3,
    0x000fecfec47f91b7, 0x000fed1377358528, 0x000fed278f844903, 0x000fed3b10242f4c, 0x000fed4dfbad586e, 0x000fed605498c3dd,
    0x000fed721d414fe8, 0x000fed8357e4a982, 0x000fed9406a42cc8, 0x000feda42b85b704, 0x000fedb3c8746ab4, 0x000fedc2df416652,
    0x000fedd171a46e52, 0x000feddf813c8ad3, 0x000feded0f909980, 0x000fedfa1e0fd414, 0x000fee06ae124bc4, 0x000fee12c0d95a06,
    0x000fee1e579006e0, 0x000fee29734b6524, 0x000fee34150ae4bc, 0x000fee3e3db89b3c, 0x000fee47ee2982f4, 0x000fee51271db086,
    0x000fee59e9407f41, 0x000fee623528b42e, 0x000fee6a0b5897f1, 0x000fee716c3e077a, 0x000fee7858327b82, 0x000fee7ecf7b06ba,
    0x000fee84d2484ab2, 0x000fee8a60b66343, 0x000fee8f7accc851, 0x000fee94207e25da, 0x000fee9851a829ea, 0x000fee9c0e13485c,
    0x000fee9f557273f4, 0x000feea22762ccae, 0x000feea4836b42ac, 0x000feea668fc2d71, 0x000feea7d76ed6fa, 0x000feea8ce04fa0a,
    0x000feea94be8333b, 0x000feea950296410, 0x000feea8d9c0075e, 0x000feea7e7897654, 0x000feea678481d24, 0x000feea48aa29e83,
    0x000feea21d22e4da, 0x000fee9f2e352024, 0x000fee9bbc26af2e, 0x000fee97c524f2e4, 0x000fee93473c0a3a, 0x000fee8e40557516,
    0x000fee88ae369c7a, 0x000fee828e7f3dfd, 0x000fee7bdea7b888, 0x000fee749bff37ff, 0x000fee6cc3a9bd5e, 0x000fee64529e007e,
    0x000fee5b45a32888, 0x000fee51994e57b6, 0x000fee474a0006cf, 0x000fee3c53e12c50, 0x000fee30b2e02ad8, 0x000fee2462ad8205,
    0x000fee175eb83c5a, 0x000fee09a22a1447, 0x000fedfb27e349cc, 0x000fedebea76216c, 0x000feddbe422047e, 0x000fedcb0ece39d3,
    0x000fedb964042cf4, 0x000feda6dce938c9, 0x000fed937237e98d, 0x000fed7f1c38a836, 0x000fed69d2b9c02b, 0x000fed538d06ae00,
    0x000fed3c41dea422, 0x000fed23e76a2fd8, 0x000fed0a732fe644, 0x000fecefda07fe34, 0x000fecd4100eb7b8, 0x000fecb708956eb4,
    0x000fec98b61230c1, 0x000fec790a0da978, 0x000fec57f50f31fe, 0x000fec356686c962, 0x000fec114cb4b335, 0x000febeb948e6fd0,
    0x000febc429a0b692, 0x000feb9af5ee0cdc, 0x000feb6fe1c98542, 0x000feb42d3ad1f9e, 0x000feb13b00b2d4b, 0x000feae2591a02e9,
    0x000feaaeae992257, 0x000fea788d8ee326, 0x000fea3fcffd73e5, 0x000fea044c8dd9f6, 0x000fe9c5d62f563b, 0x000fe9843ba947a4,
    0x000fe93f471d4728, 0x000fe8f6bd76c5d6, 0x000fe8aa5dc4e8e6, 0x000fe859e07ab1ea, 0x000fe804f690a940, 0x000fe7ab488233c0,
    0x000fe74c751f6aa5, 0x000fe6e8102aa202, 0x000fe67da0b6abd8, 0x000fe60c9f38307e, 0x000fe5947338f742, 0x000fe51470977280,
    0x000fe48bd436f458, 0x000fe3f9bffd1e37, 0x000fe35d35eeb19c, 0x000fe2b5122fe4fe, 0x000fe20003995557, 0x000fe13c82788314,
    0x000fe068c4ee67b0, 0x000fdf82b02b71aa, 0x000fde87c57efeaa, 0x000fdd7509c63bfd, 0x000fdc46e529bf13, 0x000fdaf8f82e0282,
    0x000fd985e1b2ba75, 0x000fd7e6ef48cf04, 0x000fd613adbd650b, 0x000fd40149e2f012, 0x000fd1a1a7b4c7ac, 0x000fcee204761f9e,
    0x000fcba8d85e11b2, 0x000fc7d26ecd2d22, 0x000fc32b2f1e22ed, 0x000fbd6581c0b83a, 0x000fb606c4005434, 0x000fac40582a2874,
    0x000f9e971e014598, 0x000f89fa48a41dfc, 0x000f66c5f7f0302c, 0x000f1a5a4b331c4a,
];
const P09_ZIG_WI: [u64; 256] = [
    0x3ccf493b7815d979, 0x3c8b8d0be3fdf6c6, 0x3c9250af3c2c5bb4, 0x3c957cb938443b61, 0x3c9801fce82fa70c, 0x3c9a230c2e4cd0bc,
    0x3c9c004d2f3861f7, 0x3c9dac2f5a747274, 0x3c9f32482d4cd5c3, 0x3ca04d32278ebbad, 0x3ca0f5053b025d43, 0x3ca192a697413677,
    0x3ca227a28f7a1af5, 0x3ca2b52e3863d880, 0x3ca33c3fc05791f5, 0x3ca3bd9ec1a2b12f, 0x3ca439ef8dff9b55, 0x3ca4b1bb363dfea7,
    0x3ca52575621ad374, 0x3ca59580a707ce96, 0x3ca60231cfd97eea, 0x3ca66bd261a37c3d, 0x3ca6d2a292000570, 0x3ca736dad346f8a6,
    0x3ca798ad10b32a77, 0x3ca7f845ad46f543, 0x3ca855cc53430a77, 0x3ca8b1649e7b769a, 0x3ca90b2ea94ecf98, 0x3ca96347822c1eea,
    0x3ca9b9c98e38c546, 0x3caa0eccdca4a72c, 0x3caa62676d77cd59, 0x3caab4ad6e101630, 0x3cab05b16d136c9c, 0x3cab558487427a29,
    0x3caba4368e529f3a, 0x3cabf1d62abf8232, 0x3cac3e70f9594ef3, 0x3cac8a13a5323b61, 0x3cacd4c9fe72268b, 0x3cad1e9f0e80b748,
    0x3cad679d29e41f10, 0x3cadafce0023b8c3, 0x3cadf73aa9f17653, 0x3cae3debb5d2edfe, 0x3cae83e9337a6f00, 0x3caec93abdf982ce,
    0x3caf0de784f06226, 0x3caf51f654d8f688, 0x3caf956d9e87d7ae, 0x3cafd8537dfa2eac, 0x3cb00d56e04234ec, 0x3cb02e40f5398f9a,
    0x3cb04eea9e16a5fc, 0x3cb06f565b72a010, 0x3cb08f869071f40b, 0x3cb0af7d84bc6113, 0x3cb0cf3d664bcc7f, 0x3cb0eec84b16086b,
    0x3cb10e20329515ee, 0x3cb12d4707310fbe, 0x3cb14c3e9f8e9141, 0x3cb16b08bfc4201e, 0x3cb189a71a78da34, 0x3cb1a81b51ee6d88,
    0x3cb1c666f8f82acb, 0x3cb1e48b93e0d42e, 0x3cb2028a9940a09f, 0x3cb2206572c4c6e9, 0x3cb23e1d7de9c31f, 0x3cb25bb40ca96bfb,
    0x3cb2792a661dd37f, 0x3cb29681c719d71b, 0x3cb2b3bb62b82eda, 0x3cb2d0d862e1b853, 0x3cb2edd9e8cba98e, 0x3cb30ac10d6e48d7,
    0x3cb3278ee1f4b930, 0x3cb3444470265ea1, 0x3cb360e2baca52d5, 0x3cb37d6abe05586a, 0x3cb399dd6fb2b264, 0x3cb3b63bbfb83d03,
    0x3cb3d28698561de0, 0x3cb3eebede725a83, 0x3cb40ae571e09e74, 0x3cb426fb2da6745d, 0x3cb44300e83c30a4, 0x3cb45ef773cac75d,
    0x3cb47adf9e66c336, 0x3cb496ba32488f2f, 0x3cb4b287f602415d, 0x3cb4ce49acb311dc, 0x3cb4ea001638a605, 0x3cb505abef5e5562,
    0x3cb5214df20a8b5a, 0x3cb53ce6d56a664f, 0x3cb558774e1bb2c8, 0x3cb574000e555f78, 0x3cb58f81c60e8514, 0x3cb5aafd23241b59,
    0x3cb5c672d17d733d, 0x3cb5e1e37b2f8cd3, 0x3cb5fd4fc89f5e38, 0x3cb618b860a31fc3, 0x3cb6341de8a2b0a2, 0x3cb64f8104b7260b,
    0x3cb66ae257c99672, 0x3cb6864283b13137, 0x3cb6a1a22950b2b1, 0x3cb6bd01e8b343bb, 0x3cb6d8626128d352, 0x3cb6f3c43161f854,
    0x3cb70f27f78b68eb, 0x3cb72a8e516914c6, 0x3cb745f7dc70eedc, 0x3cb7616535e5731f, 0x3cb77cd6faeff449, 0x3cb7984dc8babd93,
    0x3cb7b3ca3c8b1409, 0x3cb7cf4cf3db22fb, 0x3cb7ead68c73dee7, 0x3cb80667a486ea1f, 0x3cb82200dac88676, 0x3cb83da2ce899f15,
    0x3cb8594e1fd1f5bd, 0x3cb875036f7a7ec5, 0x3cb890c35f47f72d, 0x3cb8ac8e9205c043, 0x3cb8c865aba10c9c, 0x3cb8e44951446a27,
    0x3cb9003a2973b58f, 0x3cb91c38dc288347, 0x3cb9384612ef0afc, 0x3cb954627903a28a, 0x3cb9708ebb70d5ee, 0x3cb98ccb892e2a31,
    0x3cb9a919933f99bf, 0x3cb9c5798cd5d92c, 0x3cb9e1ec2b6f7411, 0x3cb9fe7226fad24a, 0x3cba1b0c39f93692, 0x3cba37bb21a2c85b,
    0x3cba547f9e0bbb88, 0x3cba715a724aa9a4, 0x3cba8e4c64a0313d, 0x3cbaab563e9ff108, 0x3cbac878cd5af5ce, 0x3cbae5b4e18bb336,
    0x3cbb030b4fc3a11a, 0x3cbb207cf09a985b, 0x3cbb3e0aa0e00c00, 0x3cbb5bb541ce3d03, 0x3cbb797db93f8927, 0x3cbb9764f1e5f73c,
    0x3cbbb56bdb85256e, 0x3cbbd3936b2ec0a2, 0x3cbbf1dc9b81ae83, 0x3cbc10486cec16a0, 0x3cbc2ed7e5f07a2d, 0x3cbc4d8c136e0d1c,
    0x3cbc6c6608ec8705, 0x3cbc8b66e0eba617, 0x3cbcaa8fbd36a2ab, 0x3cbcc9e1c73bd690, 0x3cbce95e3068e037, 0x3cbd0906328b8f6e,
    0x3cbd28db1037ef20, 0x3cbd48de1533c647, 0x3cbd691096e7f123, 0x3cbd8973f4d7fba5, 0x3cbdaa0999206e70, 0x3cbdcad2f8fc490e,
    0x3cbdebd195522e37, 0x3cbe0d06fb49d21c, 0x3cbe2e74c4ea46f6, 0x3cbe501c99c1d188, 0x3cbe72002f97fe25, 0x3cbe94214b2abf0a,
    0x3cbeb681c0f76f08, 0x3cbed9237610a73a, 0x3cbefc086101eca9, 0x3cbf1f328ac25321, 0x3cbf42a40fb74d6d, 0x3cbf665f20c90168,
    0x3cbf8a6604899782, 0x3cbfaebb187122bf, 0x3cbfd360d22fe785, 0x3cbff859c118f60b, 0x3cc00ed447d3a075, 0x3cc021a8028fc947,
    0x3cc034a983a902ab, 0x3cc047da4e3ef5c7, 0x3cc05b3bf6adb37e, 0x3cc06ed023a72668, 0x3cc082988f632e17, 0x3cc0969708e8a254,
    0x3cc0aacd7571c0c4, 0x3cc0bf3dd1eed448, 0x3cc0d3ea34aa3d30, 0x3cc0e8d4cf116593, 0x3cc0fdffefa69fb6, 0x3cc1136e04207041,
    0x3cc129219bbb5d35, 0x3cc13f1d69c4096d, 0x3cc1556448602e3b, 0x3cc16bf93b9deef3, 0x3cc182df74d21261, 0x3cc19a1a564eebac,
    0x3cc1b1ad777f2f8e, 0x3cc1c99ca971a694, 0x3cc1e1ebfbe4ae39, 0x3cc1fa9fc2e2d901, 0x3cc213bc9d04cc81, 0x3cc22d477a6fd3ee,
    0x3cc24745a4ac9c24, 0x3cc261bcc77658e0, 0x3cc27cb2faa8592e, 0x3cc2982ecd770e78, 0x3cc2b437532a0a52, 0x3cc2d0d43196db97,
    0x3cc2ee0db1a978f5, 0x3cc30becd256aeee, 0x3cc32a7b5e68a4a3, 0x3cc349c405ae12a3, 0x3cc369d27a33a840, 0x3cc38ab39256410a,
    0x3cc3ac7570ae88fa, 0x3cc3cf27b31704a6, 0x3cc3f2dbaa60f475, 0x3cc417a49cb9e5da, 0x3cc43d9815545e94, 0x3cc464ce44a73a15,
    0x3cc48d62759c43bc, 0x3cc4b7739d6b5a27, 0x3cc4e3250dcd8902, 0x3cc5109f53e9ac41, 0x3cc54011523a7e42, 0x3cc571b1a94ae41b,
    0x3cc5a5c08b718dd9, 0x3cc5dc8a243ad0fe, 0x3cc61669cf861e4c, 0x3cc653ce7b006aea, 0x3cc69540be9fe5c3, 0x3cc6db6b8d09e232,
    0x3cc72728f05f7a34, 0x3cc7799556090673, 0x3cc7d42df4d6ce8c, 0x3cc839030529f234, 0x3cc8ab0fbfaa7c14, 0x3cc92ee0946f4496,
    0x3cc9cbee014057ab, 0x3cca8fdc7894775a, 0x3ccb981f3878fdb1, 0x3ccd3bb48209ad33,
];
const P09_ZIG_FI: [u64; 256] = [
    0x3ff0000000000000, 0x3fef446ac979f087, 0x3feeb7545b6ca915, 0x3fee3f11e027f077, 0x3fedd36fa704de95, 0x3fed70920657bcf2,
    0x3fed144978a119dc, 0x3fecbd33a8a72deb, 0x3fec6a5ecea9787f, 0x3fec1b1cd9eebaea, 0x3febceeb4ee1dc82, 0x3feb85653a8ff552,
    0x3feb3e3a8234dd10, 0x3feaf92a3f6ce8a2, 0x3feab5fef17a2504, 0x3fea748bd550c9e1, 0x3fea34aafdf5af0f, 0x3fe9f63bee651fd8,
    0x3fe9b9228d240681, 0x3fe97d4657617ac1, 0x3fe94291c21b7a47, 0x3fe908f1bd31714f, 0x3fe8d0554fe60aa8, 0x3fe898ad48badf02,
    0x3fe861ebfc37bcac, 0x3fe82c050f56cf6e, 0x3fe7f6ed4b20e2cb, 0x3fe7c29a779c6858, 0x3fe78f033ca0b0d5, 0x3fe75c1f0770d856,
    0x3fe729e5f43f6d12, 0x3fe6f850baea7aee, 0x3fe6c7589e635a89, 0x3fe696f75e513b2a, 0x3fe667272a92e323, 0x3fe637e298550c18,
    0x3fe6092498802665, 0x3fe5dae86f4aff6a, 0x3fe5ad29acc85c89, 0x3fe57fe4264c8d8f, 0x3fe55313f08d9e46, 0x3fe526b55a656cd5,
    0x3fe4fac4e820b667, 0x3fe4cf3f4f494ec0, 0x3fe4a42172dc5278, 0x3fe479685fdf5012, 0x3fe44f114a493679, 0x3fe425198a355fe3,
    0x3fe3fb7e99585b82, 0x3fe3d23e10af31a3, 0x3fe3a955a662cd0e, 0x3fe380c32bda00d5, 0x3fe358848bf550e9, 0x3fe33097c9703a35,
    0x3fe308fafd6438ef, 0x3fe2e1ac55ea3bee, 0x3fe2baaa14d7954a, 0x3fe293f28e93cd15, 0x3fe26d84290504ed, 0x3fe2475d5a90db84,
    0x3fe2217ca92ff7f2, 0x3fe1fbe0a9929620, 0x3fe1d687fe549969, 0x3fe1b171573fd111, 0x3fe18c9b709b3c50, 0x3fe16805128639da,
    0x3fe143ad105ea99c, 0x3fe11f9248311f38, 0x3fe0fbb3a2325913, 0x3fe0d810104142a0, 0x3fe0b4a68d70d9ae, 0x3fe091761d995d81,
    0x3fe06e7dccf03c36, 0x3fe04bbcafa63f2e, 0x3fe02931e18b822a, 0x3fe006dc85b8cac4, 0x3fdfc9778c7bbda1, 0x3fdf859da7a900ca,
    0x3fdf4229cb2f7af3, 0x3fdeff1a717e8f95, 0x3fdebc6e20bd1f54, 0x3fde7a236a4ec3c5, 0x3fde3838ea5f9b85, 0x3fddf6ad47763a09,
    0x3fddb57f320b56b1, 0x3fdd74ad6426de33, 0x3fdd3436a1021080, 0x3fdcf419b4ae5b6d, 0x3fdcb45573c0a848, 0x3fdc74e8bb00d7c7,
    0x3fdc35d26f1d2cb8, 0x3fdbf7117c616a17, 0x3fdbb8a4d6716d91, 0x3fdb7a8b7807131b, 0x3fdb3cc462b331ca, 0x3fdaff4e9ea18552,
    0x3fdac2293a5f5a9e, 0x3fda85534aa4d880, 0x3fda48cbea20c04d, 0x3fda0c923946843e, 0x3fd9d0a55e1e93df, 0x3fd995048418c0c6,
    0x3fd959aedbe09f93, 0x3fd91ea39b33cb17, 0x3fd8e3e1fcb9f115, 0x3fd8a9693fde9188, 0x3fd86f38a8ac5ab6, 0x3fd8354f7faa0dd9,
    0x3fd7fbad11b8d911, 0x3fd7c250aff414b0, 0x3fd78939af9252eb, 0x3fd7506769c7b1ed, 0x3fd717d93ba9614c, 0x3fd6df8e86124caa,
    0x3fd6a786ad88de21, 0x3fd66fc11a25cbe2, 0x3fd6383d377be515, 0x3fd600fa7480d2c8, 0x3fd5c9f84376c244, 0x3fd5933619d6eebe,
    0x3fd55cb3703d0100, 0x3fd5266fc2533bed, 0x3fd4f06a8ebf6d92, 0x3fd4baa357109ca2, 0x3fd485199fad6ad4, 0x3fd44fccefc324fe,
    0x3fd41abcd1357a19, 0x3fd3e5e8d08ed2db, 0x3fd3b1507cf143ae, 0x3fd37cf368081379, 0x3fd348d125f9d19e, 0x3fd314e94d5af62f,
    0x3fd2e13b77210766, 0x3fd2adc73e963fdd, 0x3fd27a8c414db11e, 0x3fd2478a1f17de89, 0x3fd214c079f7cc9e, 0x3fd1e22ef6188116,
    0x3fd1afd539c2f050, 0x3fd17db2ed5454e8, 0x3fd14bc7bb34ee67, 0x3fd11a134fcf2423, 0x3fd0e895598709c4, 0x3fd0b74d88b242da,
    0x3fd0863b8f904336, 0x3fd0555f2242e9d9, 0x3fd024b7f6c7747e, 0x3fcfe88b89df93c5, 0x3fcf88108cb83235, 0x3fcf27fe6ce998d2,
    0x3fcec854a4c99c44, 0x3fce6912b2283cdd, 0x3fce0a3816457184, 0x3fcdabc455c7900a, 0x3fcd4db6f8b2514f, 0x3fccf00f8a5e6fcc,
    0x3fcc92cd9971df53, 0x3fcc35f0b7d89d47, 0x3fcbd9787abe18a1, 0x3fcb7d647a8731aa, 0x3fcb21b452ccd13a, 0x3fcac667a2571807,
    0x3fca6b7e0b19267e, 0x3fca10f7322d7e3d, 0x3fc9b6d2bfd2fe5a, 0x3fc95d105f6a7c27, 0x3fc903afbf74fa69, 0x3fc8aab09192815b,
    0x3fc852128a819a38, 0x3fc7f9d5621f7175, 0x3fc7a1f8d368a323, 0x3fc74a7c9c7ab5a6, 0x3fc6f3607e964716, 0x3fc69ca43e21f25c,
    0x3fc64647a2adf19c, 0x3fc5f04a76f883f9, 0x3fc59aac88f31d6c, 0x3fc5456da9c86835, 0x3fc4f08dade31fc1, 0x3fc49c0c6cf5ce2d,
    0x3fc447e9c20375d5, 0x3fc3f4258b6931ae, 0x3fc3a0bfaae8d7ee, 0x3fc34db805b4ab88, 0x3fc2fb0e847c2a65, 0x3fc2a8c3137a071a,
    0x3fc256d5a2835eb7, 0x3fc2054625183c34, 0x3fc1b41492757d42, 0x3fc16340e5a82d63, 0x3fc112cb1da26eb9, 0x3fc0c2b33d5209ba,
    0x3fc072f94bb8bf85, 0x3fc0239d54067d2a, 0x3fbfa93ecb6b222c, 0x3fbf0bff29520e1c, 0x3fbe6f7bf29aa54b, 0x3fbdd3b56176e88f,
    0x3fbd38abb9bd91e5, 0x3fbc9e5f493b740a, 0x3fbc04d0680b1015, 0x3fbb6bff78f2e233, 0x3fbad3ece9caf633, 0x3fba3c9933ea6286,
    0x3fb9a604dc9d5b19, 0x3fb9103075a4a0ab, 0x3fb87b1c9dbf2852, 0x3fb7e6ca013eefd6, 0x3fb753395aaa1176, 0x3fb6c06b73694a4c,
    0x3fb62e6124854d18, 0x3fb59d1b577466a4, 0x3fb50c9b06fa2bae, 0x3fb47ce1401b2213, 0x3fb3edef23269a86, 0x3fb35fc5e4d93e70,
    0x3fb2d266cf9b3111, 0x3fb245d344dd0d91, 0x3fb1ba0cbe97897d, 0x3fb12f14d0f2179d, 0x3fb0a4ed2c159625, 0x3fb01b979e30e497,
    0x3faf262c2b6c6e35, 0x3fae16d547b25181, 0x3fad092efeadf162, 0x3fabfd3e0f282a2c, 0x3faaf30790385f70, 0x3fa9ea90f9295563,
    0x3fa8e3e02a68b5ab, 0x3fa7defb77af271e, 0x3fa6dbe9b398d064, 0x3fa5dab23cf2add4, 0x3fa4db5d0e11275d, 0x3fa3ddf2ce98eecb,
    0x3fa2e27ce83df497, 0x3fa1e9059f1f6abc, 0x3fa0f1982e968011, 0x3f9ff881d718a5c4, 0x3f9e121adb828c75, 0x3f9c301983cd091a,
    0x3f9a529f4e22ebf8, 0x3f9879d1b600c10a, 0x3f96a5daf40bbf82, 0x3f94d6eaf2fbb064, 0x3f930d388dab5e13, 0x3f91490334603012,
    0x3f8f152a4f72dd49, 0x3f8ba48d274f8fac, 0x3f8841040d8da478, 0x3f84eb96421acfe0, 0x3f81a59229952f92, 0x3f7ce160f8ec6837,
    0x3f769ea8d90cb85d, 0x3f708a1f03b0b1fd, 0x3f655f9f43c1b067, 0x3f54a605b6b9f70f,
];

#[cfg(test)]
mod tests {
    use super::*;

    /// values from numpy 2.5.2 (default_rng(1).bit_generator.random_raw / uniform / normal; default_rng(7).random f4)
    #[test]
    fn numpy_default_rng() {
        let mut r = P09Rng::new(1);
        assert_eq!(r.next_u64(), 9441442522235856127);
        assert_eq!(r.next_u64(), 17532960557476522086);
        let mut r = P09Rng::new(1);
        let lo = R_IN.powf(2.0);
        let hi = R_OUT.powf(2.0);
        let u: Vec<f64> = (0..3).map(|_| r.uniform(lo, hi)).collect();
        assert_eq!(u, [3.4362709335732218, 5.524207194511452, 1.6861997565454565]);
        let n: Vec<f64> = (0..3).map(|_| r.normal(0.0, 0.004)).collect();
        assert_eq!(n, [-0.005212628926417444, 0.003621423466692471, 0.0017854982894560452]);
        let mut r = P09Rng::new(7);
        let f: Vec<f32> = (0..3).map(|_| r.next_float()).collect();
        assert_eq!(f, [0.9449049f32, 0.6250954, 0.6841799]);
    }

    /// writes _grains_init(4096) to $GRAINS_OUT for a byte compare with sim.py's own (numpy) _grains_init
    #[test]
    fn grains_dump() {
        if let Ok(out) = std::env::var("GRAINS_OUT") {
            let (p, v) = p09_grains(4096);
            let mut b: Vec<u8> = p.iter().flat_map(|x| x.to_le_bytes()).collect();
            b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
            std::fs::write(out, b).unwrap();
        }
    }
}
