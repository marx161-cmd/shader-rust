#![allow(unused_imports, unused_variables, unused_mut, unreachable_code)]
use crate::rb::{Api, Rb};
use crate::value::{Arr, V, V3};
use crate::consts::*;
use crate::np;
use crate::pyfmt;
use crate::{dict, list, tup};

thread_local! {
    static P02_K_RING_CELLS: V = V::s("ring_cells");
}

/// os.stat(path).st_mtime (CPython: sec + nsec * 1e-9), follows symlinks
fn p02_mtime(path: &str) -> std::io::Result<f64> {
    use std::os::unix::fs::MetadataExt;
    let m = std::fs::metadata(path)?;
    Ok(m.mtime() as f64 + m.mtime_nsec() as f64 * 1e-9)
}

/// str(OSError) for an io::Error on `path`: "[Errno 2] No such file or directory: '/x'"
fn p02_oserr(e: &std::io::Error, path: &str) -> String {
    match e.raw_os_error() {
        Some(code) => {
            let full = e.to_string();
            let txt = match full.rfind(" (os error ") { Some(i) => full[..i].to_string(), None => full };
            format!("[Errno {}] {}: {}", code, txt, pyfmt::repr_str(path))
        }
        None => e.to_string(),
    }
}

/// np.load(path)["theta"] as float64 values (error text = str(the Python exception), best effort)
fn p02_load_theta(path: &str) -> Result<Vec<f64>, String> {
    let z = crate::npz::Npz::open(path).map_err(|e| p02_oserr(&e, path))?;
    if !z.has("theta") {
        return Err("'theta is not a file in the archive'".to_string());
    }
    z.f64("theta").map_err(|e| e.to_string())
}

/// numpy's shape text in reshape errors: (39,48) / (48,)
fn p02_shape_txt(sh: &[usize]) -> String {
    if sh.len() == 1 { format!("({},)", sh[0]) } else { format!("({})", sh.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")) }
}

/// x.reshape(sh) of a flat float64 vector (ValueError text on a size mismatch)
fn p02_reshape(data: Vec<f64>, sh: &[usize]) -> Result<V, String> {
    let n: usize = sh.iter().product();
    if data.len() != n {
        return Err(format!("cannot reshape array of size {} into shape {}", data.len(), p02_shape_txt(sh)));
    }
    Ok(V::arr(Arr { dtype: "f8", shape: sh.to_vec(), data }))
}

fn p02_pilot_shapes() -> [Vec<usize>; 6] {
    let s = PILOT_SHAPES;
    [vec![s.0 .0 as usize, s.0 .1 as usize], vec![s.1 .0 as usize], vec![s.2 .0 as usize, s.2 .1 as usize],
     vec![s.3 .0 as usize], vec![s.4 .0 as usize, s.4 .1 as usize], vec![s.5 .0 as usize]]
}

/// pilot_unpack, fallible (the ValueError of a short theta)
fn p02_pilot_unpack(theta: &[f64]) -> Result<V, String> {
    let mut out = Vec::new();
    let mut k = 0usize;
    for sh in p02_pilot_shapes().iter() {
        let n: usize = sh.iter().product();
        let lo = k.min(theta.len());
        let hi = (k + n).min(theta.len());
        out.push(p02_reshape(theta[lo..hi].to_vec(), sh)?);
        k += n;
    }
    Ok(V::list(out))
}

// ------------------------------------------------------------------ a minimal json.load (Python's json module)
struct P02Json<'a> { s: &'a [u8], i: usize }
impl<'a> P02Json<'a> {
    fn ws(&mut self) { while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') { self.i += 1; } }
    fn lit(&mut self, t: &str) -> bool {
        if self.s[self.i..].starts_with(t.as_bytes()) { self.i += t.len(); true } else { false }
    }
    fn value(&mut self) -> Option<V> {
        self.ws();
        let c = *self.s.get(self.i)?;
        match c {
            b'{' => {
                self.i += 1;
                let d = V::new_dict();
                self.ws();
                if self.s.get(self.i) == Some(&b'}') { self.i += 1; return Some(d); }
                loop {
                    self.ws();
                    if self.s.get(self.i) != Some(&b'"') { return None; }
                    let k = self.string()?;
                    self.ws();
                    if self.s.get(self.i) != Some(&b':') { return None; }
                    self.i += 1;
                    let v = self.value()?;
                    d.set(k, v);
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => { self.i += 1; }
                        Some(b'}') => { self.i += 1; return Some(d); }
                        _ => return None,
                    }
                }
            }
            b'[' => {
                self.i += 1;
                let mut l = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b']') { self.i += 1; return Some(V::list(l)); }
                loop {
                    l.push(self.value()?);
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => { self.i += 1; }
                        Some(b']') => { self.i += 1; return Some(V::list(l)); }
                        _ => return None,
                    }
                }
            }
            b'"' => self.string().map(V::from),
            _ => {
                if self.lit("true") { return Some(V::B(true)); }
                if self.lit("false") { return Some(V::B(false)); }
                if self.lit("null") { return Some(V::None); }
                if self.lit("NaN") { return Some(V::F(f64::NAN)); }
                if self.lit("Infinity") { return Some(V::F(f64::INFINITY)); }
                if self.lit("-Infinity") { return Some(V::F(f64::NEG_INFINITY)); }
                self.number()
            }
        }
    }
    fn number(&mut self) -> Option<V> {
        let st = self.i;
        if self.s.get(self.i) == Some(&b'-') { self.i += 1; }
        let d0 = self.i;
        while self.i < self.s.len() && self.s[self.i].is_ascii_digit() { self.i += 1; }
        if self.i == d0 { return None; }
        if self.s[d0] == b'0' && self.i - d0 > 1 { self.i = d0 + 1; }
        let mut is_f = false;
        if self.s.get(self.i) == Some(&b'.') && self.s.get(self.i + 1).map(|c| c.is_ascii_digit()).unwrap_or(false) {
            is_f = true;
            self.i += 1;
            while self.i < self.s.len() && self.s[self.i].is_ascii_digit() { self.i += 1; }
        }
        if matches!(self.s.get(self.i), Some(b'e') | Some(b'E')) {
            let save = self.i;
            self.i += 1;
            if matches!(self.s.get(self.i), Some(b'+') | Some(b'-')) { self.i += 1; }
            let e0 = self.i;
            while self.i < self.s.len() && self.s[self.i].is_ascii_digit() { self.i += 1; }
            if self.i == e0 { self.i = save; } else { is_f = true; }
        }
        let t = std::str::from_utf8(&self.s[st..self.i]).ok()?;
        if is_f { t.parse::<f64>().ok().map(V::F) } else {
            match t.parse::<i64>() { Ok(i) => Some(V::I(i)), Err(_) => t.parse::<f64>().ok().map(V::F) }
        }
    }
    fn string(&mut self) -> Option<String> {
        self.i += 1;
        let mut o: Vec<u16> = Vec::new();
        let mut out = String::new();
        loop {
            let c = *self.s.get(self.i)?;
            if c == b'"' { self.i += 1; break; }
            if c == b'\\' {
                let e = *self.s.get(self.i + 1)?;
                self.i += 2;
                let ch = match e {
                    b'"' => '"', b'\\' => '\\', b'/' => '/', b'b' => '\u{8}', b'f' => '\u{c}', b'n' => '\n', b'r' => '\r', b't' => '\t',
                    b'u' => {
                        let h = std::str::from_utf8(self.s.get(self.i..self.i + 4)?).ok()?;
                        let u = u16::from_str_radix(h, 16).ok()?;
                        self.i += 4;
                        o.push(u);
                        // surrogate pairs
                        if (0xD800..0xDC00).contains(&u) { continue; }
                        let s = String::from_utf16_lossy(&o);
                        o.clear();
                        out.push_str(&s);
                        continue;
                    }
                    _ => return None,
                };
                if !o.is_empty() { out.push_str(&String::from_utf16_lossy(&o)); o.clear(); }
                out.push(ch);
                continue;
            }
            if c < 0x20 { return None; }
            if !o.is_empty() { out.push_str(&String::from_utf16_lossy(&o)); o.clear(); }
            // copy one UTF-8 char
            let rest = std::str::from_utf8(&self.s[self.i..]).ok()?;
            let ch = rest.chars().next()?;
            out.push(ch);
            self.i += ch.len_utf8();
        }
        if !o.is_empty() { out.push_str(&String::from_utf16_lossy(&o)); }
        Some(out)
    }
}
/// json.load(open(path)) -> None on any failure (the callers catch every Exception)
fn p02_json_load(path: &str) -> Option<V> {
    let txt = std::fs::read_to_string(path).ok()?;
    let mut p = P02Json { s: txt.as_bytes(), i: 0 };
    let v = p.value()?;
    p.ws();
    if p.i != p.s.len() { return None; }
    Some(v)
}
/// d[key] of a json value (None = KeyError / TypeError)
fn p02_jget(d: &V, key: &str) -> Option<V> {
    if !d.is_dict() { return None; }
    if !d.has(key) { return None; }
    Some(d.g(key))
}
/// Python float(x) of a json value
fn p02_pyfloat(x: &V) -> Option<f64> {
    match x {
        V::F(_) | V::I(_) | V::B(_) => Some(x.f()),
        V::S(s) => {
            let t = s.trim().replace('_', "");
            t.parse::<f64>().ok()
        }
        _ => None,
    }
}
/// Python int(x) of a json value
fn p02_pyint(x: &V) -> Option<i64> {
    match x {
        V::I(i) => Some(*i),
        V::B(b) => Some(*b as i64),
        V::F(f) => if f.is_finite() { Some(f.trunc() as i64) } else { None },
        V::S(s) => s.trim().replace('_', "").parse::<i64>().ok(),
        _ => None,
    }
}

impl Rb {
    /// `def ring_cells_from_counts(counts):`  (reference line 1029)
    /// (K, 3) cell centres + (K,) masses for the non-empty cells of a RING_GRID_N^2 count array [iy, ix].
    pub fn ring_cells_from_counts(&mut self, counts: &V) -> V {
        let a = counts.arr_ref();
        assert!(a.shape.len() == 2, "ring_cells_from_counts: counts must be 2-D");
        let nx = a.shape[1];
        let cell = 2.0 * RING_GRID_HALF / RING_GRID_N as f64;
        let mut p = Vec::new();
        let mut m = Vec::new();
        for (idx, c) in a.data.iter().enumerate() {
            if *c != 0.0 {
                let iy = (idx / nx) as f64;
                let ix = (idx % nx) as f64;
                p.push(-RING_GRID_HALF + (ix + 0.5) * cell);
                p.push(-RING_GRID_HALF + (iy + 0.5) * cell);
                p.push(0.0);
                m.push(*c * RING_GRID_SAMPLE as f64 * self.RING_GRAIN_M);
            }
        }
        if m.is_empty() {
            return V::None;
        }
        let k = m.len();
        tup![V::arr(Arr { dtype: "f8", shape: vec![k, 3], data: p }), V::arr1(m)]
    }

    /// FAST PATH of ring_acc (no allocation): the ring's pull at x as a 3-vector. Same float order as the Python:
    /// d = P - x; r2 = ((dx*dx + dy*dy) + dz*dz) + RING_EPS2; (M / (r2 * sqrt(r2))) @ d (sequential fma per column).
    pub fn p02_ring_acc3(&self, w: &V, x: V3) -> V3 {
        if !RING_PULL {
            return [0.0; 3];
        }
        let cells = P02_K_RING_CELLS.with(|k| w.dref().get(k).cloned());
        let cells = match cells { Some(c) if !c.is_none() => c, _ => return [0.0; 3] };
        let (pv, mv) = match &cells {
            V::T(t) => (t[0].clone(), t[1].clone()),
            _ => (cells.at(0), cells.at(1)),
        };
        let pa = pv.arr_ref();
        let ma = mv.arr_ref();
        let pd = &pa.data;
        let md = &ma.data;
        let mut o = [0.0f64; 3];
        for (i, m) in md.iter().enumerate() {
            let dx = pd[3 * i] - x[0];
            let dy = pd[3 * i + 1] - x[1];
            let dz = pd[3 * i + 2] - x[2];
            let r2 = ((dx * dx + dy * dy) + dz * dz) + RING_EPS2;
            let c = m / (r2 * r2.sqrt());
            if i == 0 {
                o = [c * dx, c * dy, c * dz];
            } else {
                o = [np::fma(c, dx, o[0]), np::fma(c, dy, o[1]), np::fma(c, dz, o[2])];
            }
        }
        o
    }

    /// `def ring_acc(w, x):`  (reference line 1039)
    /// The ring's pull at x (G = 1), from the last read grid; zero until the first read / with RING_PULL off.
    pub fn ring_acc(&mut self, w: &V, x: &V) -> V {
        V::from(self.p02_ring_acc3(w, x.v3()))
    }

    /// `def ring_kick(w, h):`  (reference line 1050)
    /// RING PULLS BACK (ledger): one velocity kick per step on the star + moons (same splitting as THE ENGINE); the
    /// kinetic energy it adds/removes is booked in E_ext (the ring is an external, time-varying field: no reaction).
    pub fn ring_kick(&mut self, w: &V, h: &V) -> V {
        self.tr("ring_kick", w);
        // 2026-11-22 RING PULLS THE MOONS (ctrl_ringbox_grav.mp / ringbox_grav_phone.glsl; = that sim.py layer's
        // ring_kick + phone-ringbox/brain.py _ring_kick): with w["ring_acc_ext"] (the shader's exact pull of every grain,
        // name -> acceleration, set by the brain) the kick is (1 - k) x the grid pull + k x that, k = w["ring_pull_k"].
        // Without it (the live ringbox_phone.glsl exports none): the grid pull below, unchanged.
        let ext = w.g("ring_acc_ext");
        let k = w.get_or("ring_pull_k", 0.0).f();
        if ext.is_some() && k > 0.0 && w.g("sim").is_some() {
            return self.p02_ring_kick_ext(w, h.f(), &ext, k);
        }
        self.p02_ring_kick_grid(w, h)
    }

    /// the ringbox's grid pull (RING PULLS BACK, ledger 2026-10-23) -- ring_kick before 2026-11-22
    fn p02_ring_kick_grid(&mut self, w: &V, h: &V) -> V {
        let sim = w.gk("sim");
        if !RING_PULL || sim.is_none() || w.g("ring_cells").is_none() {
            return V::None;
        }
        let h = h.f();
        let mut dKE = 0.0;
        for b in self.bodies(w).iter_vec() {
            let c = b.at(1).v3();
            let m = b.at(3).f();
            let k = b.at(5).us();
            let p = sim.particle(k);
            let dv = np::scale3(self.p02_ring_acc3(w, c), h);
            let v0 = p.vxyz();
            p.pmut(|q| { q.vx += dv[0]; q.vy += dv[1]; q.vz += dv[2]; });   // RING PULL (ledger 2026-10-23)
            let v1 = np::add3(v0, dv);
            dKE += 0.5 * m * (np::dot3(v1, v1) - np::dot3(v0, v0));
        }
        let e = w.gk("E_ext").f();
        w.set("E_ext", e + dKE);
        V::None
    }

    /// RING PULLS THE MOONS, exact (see ring_kick): (1 - k) x the grid kick, then k x ext[name] x h on each body named in
    /// ext; the kinetic energy it adds / removes is booked in E_ext like the grid pull.
    fn p02_ring_kick_ext(&mut self, w: &V, h: f64, ext: &V, k: f64) -> V {
        if k < 1.0 {
            self.p02_ring_kick_grid(w, &V::from(h * (1.0 - k)));
        }
        let sim = w.gk("sim");
        let mut dKE = 0.0;
        for b in self.bodies(w).iter_vec() {
            let a = ext.g(b.at(0));
            if a.is_none() {
                continue;
            }
            let m = b.at(3).f();
            let p = sim.particle(b.at(5).us());
            let dv = np::scale3(a.v3(), h * k);
            let v0 = p.vxyz();
            p.pmut(|q| { q.vx += dv[0]; q.vy += dv[1]; q.vz += dv[2]; });   // RING PULL, exact (2026-11-22)
            let v1 = np::add3(v0, dv);
            dKE += 0.5 * m * (np::dot3(v1, v1) - np::dot3(v0, v0));
        }
        let e = w.gk("E_ext").f();
        w.set("E_ext", e + dKE);
        V::None
    }

    /// `def pilot_unpack(theta):`  (reference line 1157)
    pub fn pilot_unpack(&mut self, theta: &V) -> V {
        match p02_pilot_unpack(&theta.fvec()) {
            Ok(v) => v,
            Err(e) => panic!("ValueError: {e}"),
        }
    }

    /// `def pilot_set(theta):`  (reference line 1166)
    /// The trainer (and the live poller) install a policy; None = back to the spring.
    pub fn pilot_set(&mut self, theta: &V) -> V {
        self._PILOT = if theta.is_none() { V::None } else { self.pilot_unpack(theta) };
        V::None
    }

    /// `def pilot_poll(now):`  (reference line 1172)
    /// Live: re-read the policy file when it changes; only while PILOT_ON exists.
    pub fn pilot_poll(&mut self, now: &V) -> V {
        if now.f() - self._PILOT_T.gk("t").f() < 2.0 {
            return V::None;
        }
        self._PILOT_T.set("t", now.clone());
        let r: Result<(), String> = (|| {
            if !std::path::Path::new(&PILOT_ON()).exists() {
                if !self._PILOT.is_none() {
                    self.pilot_set(&V::None);
                    self._PILOT_T.set("mtime", V::None);
                    self.eprint("ringbox: PILOT off (spring)");
                }
                return Ok(());
            }
            let pf = PILOT_FILE();
            let mt = p02_mtime(&pf).map_err(|e| p02_oserr(&e, &pf))?;
            if V::F(mt) != self._PILOT_T.gk("mtime") {
                let theta = p02_load_theta(&pf)?;
                self._PILOT = p02_pilot_unpack(&theta)?;
                self._PILOT_T.set("mtime", mt);
                self.eprint("ringbox: PILOT loaded (learned flight)");
            }
            Ok(())
        })();
        if let Err(e) = r {
            if !self._PILOT.is_none() {
                self.pilot_set(&V::None);
            }
            self.eprint(format!("ringbox: PILOT load failed: {e}"));
        }
        V::None
    }

    /// `def pilot_obs(w, sn, x, v, S, vS, aS, T, need, gate, a_spring):`  (reference line 1193)
    /// The ship's view, in the target moon's orbital frame (radial / prograde / normal round the star): everything
    /// relative, so one policy serves any moon, any side, any phase of the orbit.
    pub fn pilot_obs(&mut self, w: &V, sn: &V, x: &V, v: &V, S: &V, vS: &V, aS: &V, T: &V, need: &V, gate: &V, a_spring: &V) -> V {
        let st = self.part(w, 0).pt();
        let (xs, vs) = (st.xyz(), st.vxyz());
        let kT = self.id_index(w, T);
        let pT = self.part(w, kT).pt();
        let (xT, vT) = (pT.xyz(), pT.vxyz());
        let (x3, v3, S3, vS3, aS3, need3, asp3) = (x.v3(), v.v3(), S.v3(), vS.v3(), aS.v3(), need.v3(), a_spring.v3());
        let r = np::sub3(xT, xs);
        let er = np::div3(r, np::pymax(np::norm3(r), 1e-9));
        let mut ez = np::cross3(r, np::sub3(vT, vs));
        ez = np::div3(ez, np::pymax(np::norm3(ez), 1e-9));
        let et = np::cross3(ez, er);
        let R = [er, et, ez];                                     // world -> frame
        let rm = |a: V3| -> V3 { [np::dot3(R[0], a), np::dot3(R[1], a), np::dot3(R[2], a)] };
        let ids = w.gk("ids");
        let other: Vec<&str> = SHIPS.iter().copied().filter(|o| !sn.str_eq(o) && ids.contains_str(o)).collect();
        let xo = if !other.is_empty() {
            let k = self.id_index(w, &V::s(other[0]));
            np::sub3(self.part(w, k).xyz(), x3)
        } else { [0.0; 3] };
        let g = self.grav(w, x, &V::None).v3();
        let mut o: Vec<f64> = Vec::with_capacity(PILOT_OBS as usize);
        o.extend(np::div3(rm(np::sub3(x3, xT)), D_STAND));       // 3 where I am round the moon (station distances = 1)
        o.extend(rm(np::sub3(v3, vT)));                           // 3 my motion relative to the moon
        o.extend(np::div3(rm(np::sub3(S3, x3)), D_STAND));       // 3 the station from me
        o.extend(rm(np::sub3(vS3, v3)));                          // 3 the station's motion relative to mine
        o.extend(np::div3(rm(np::sub3(x3, xs)), 2.0));           // 3 me from the star
        o.extend(rm(np::sub3(v3, vs)));                           // 3 my motion relative to the star
        o.extend(np::div3(rm(g), A_SHIP));                        // 3 gravity here, in thrust units
        o.extend(np::div3(rm(aS3), A_SHIP));                      // 3 the station's acceleration (the moon's)
        o.extend(np::div3(rm(xo), 2.0));                          // 3 the other ship
        o.extend(np::div3(rm(need3), 0.2));                       // 3 the push the moon needs
        o.extend(np::div3(rm(asp3), A_SHIP));                     // 3 what the spring wants to do (the net adds to it)
        let laser = w.gk("ships").gk(sn.clone()).gk("laser").truthy();
        o.extend([pT.r / 0.1, np::norm3(np::sub3(x3, xs)) / 2.0, if gate.str_eq("eff") { 1.0 } else { 0.0 },
                  if laser { 1.0 } else { 0.0 }, np::norm3(np::sub3(S3, x3)) / D_STAND, 1.0]);
        for e in o.iter_mut() { *e = np::clip(*e, -5.0, 5.0); }
        let mut rd = Vec::with_capacity(9);
        for row in R.iter() { rd.extend(row.iter().copied()); }
        tup![V::arr1(o), V::arr(Arr { dtype: "f8", shape: vec![3, 3], data: rd })]
    }

    /// `def pilot_act(obs):`  (reference line 1226)
    /// -> dict(a=thrust vector, laser=gate, nuke=gate, aim=correction (moon frame), yscale=yield multiplier).
    pub fn pilot_act(&mut self, obs: &V) -> V {
        let ws = self._PILOT.iter_vec();
        assert!(ws.len() == 6, "ValueError: not enough values to unpack");
        let layer = |inp: &[f64], wm: &V, b: &V| -> Vec<f64> {
            let wa = wm.arr_ref();
            let k = wa.shape[1];
            let ba = b.arr_ref();
            let z = np::vec_mat(inp, &wa.data, k);
            z.iter().zip(ba.data.iter()).map(|(a, c)| crate::nptanh::tanh(a + c)).collect()
        };
        let ob = obs.fvec();
        let h = layer(&ob, &ws[0], &ws[1]);
        let h = layer(&h, &ws[2], &ws[3]);
        let o = layer(&h, &ws[4], &ws[5]);
        dict! {
            "a" => [o[0] * A_SHIP, o[1] * A_SHIP, o[2] * A_SHIP],
            "laser" => o[3],
            "nuke" => o[4],
            "aim" => [o[5] * PILOT_AIM, o[6] * PILOT_AIM, o[7] * PILOT_AIM],
            "yscale" => (0.5 * o[8]).exp(),
        }
    }

    /// `def _gate(rule, g):`  (reference line 1236)
    /// A net gate overrides a rule only when it is decided (|g| > 0.5); near 0 the rule stands (warm start).
    pub fn _gate(&mut self, rule: &V, g: &V) -> V {
        let g = g.f();
        if g > 0.5 { V::B(true) } else if g < -0.5 { V::B(false) } else { rule.clone() }
    }

    fn p02_knob_base_init(&mut self) {
        if self._KNOB.gk("base").is_none() {
            let b = V::new_dict();
            for k in KNOBS.iter() { b.set(k.0, self.knob_get(k.0)); }
            self._KNOB.set("base", b);
        }
    }

    /// knob_set, fallible (the reshape ValueError)
    fn p02_knob_set(&mut self, theta: Option<Vec<f64>>) -> Result<(), String> {
        self.p02_knob_base_init();
        let is_none = theta.is_none();
        let wv = match theta {
            None => V::None,
            Some(t) => p02_reshape(t, &[KNOB_OBS as usize, KNOBS.len()])?,
        };
        self._KNOB.set("W", wv);
        self._KNOB.set("t", -1e9);
        if is_none {
            let base = self._KNOB.gk("base");
            self.knob_globals(&base);
        }
        Ok(())
    }

    /// `def knob_set(theta):`  (reference line 1268)
    /// None = the plain rules (bases restored); else the flat weight vector (KNOB_OBS x len(KNOBS)).
    pub fn knob_set(&mut self, theta: &V) -> V {
        let t = if theta.is_none() { None } else { Some(theta.fvec()) };
        if let Err(e) = self.p02_knob_set(t) {
            panic!("ValueError: {e}");
        }
        V::None
    }

    /// `def knob_obs(w):`  (reference line 1278)
    pub fn knob_obs(&mut self, w: &V) -> V {
        let simt = self.sim_t(w);
        let tm = w.gk("team");
        let mut o: Vec<f64> = vec![1.0, w.get_or("ring_frac", 1.0).f() - 0.6];
        let mut errs: Vec<f64> = Vec::new();
        let ids = w.gk("ids");
        for m in MOONS.iter() {
            let nm = m.0;
            if ids.contains_str(nm) {
                let k = self.id_index(w, &V::s(nm));
                let p = self.part(w, k).pt();
                o.push(np::pymin(np::pymax(p.m / m.2 - 1.0, -1.0), 3.0));
                let ta = self.target_a(w, &V::s(nm));
                let e = self.orbit_err(w, &V::from(p.xyz()), &V::from(p.vxyz()), &V::F(p.m), &ta).f();
                errs.push(e);
            } else {
                o.push(-1.0);
            }
        }
        o.push(if tm.get_or("reload", 0.0).f() <= simt { 1.0 } else { 0.0 });
        o.push(if tm.g("mode").str_eq("feed") || !w.g("feed").is_none() { 1.0 } else { 0.0 });
        o.push(if tm.g("mode").str_eq("trim") { 1.0 } else { 0.0 });
        o.push(if !errs.is_empty() { np::pymin(np::np_mean(&errs) / 0.05, 3.0) } else { 3.0 });
        let md = w.get_or("mode", MODE_NORMAL);
        for m in [MODE_SLING, MODE_ROSETTE, MODE_STAR, MODE_FARM] {
            o.push(if md == V::s(m) { 1.0 } else { 0.0 });
        }
        V::arr1(o)
    }

    /// `def knob_base(nm):`  (reference line 1300)
    /// A knob's RULE value (what the goals are measured against), whatever a policy has set it to now.
    pub fn knob_base(&mut self, nm: &V) -> V {
        let b = self._KNOB.gk("base");
        if !b.is_none() && b.has(nm.clone()) { b.gk(nm.clone()) } else { V::F(self.knob_get(nm.as_str())) }
    }

    /// `def knob_apply(w):`  (reference line 1306)
    /// Once per KNOB_EVERY sim units: knobs from the policy (no-op while the rules run plain).
    pub fn knob_apply(&mut self, w: &V) -> V {
        self.tr("knob_apply", w);
        let W = self._KNOB.gk("W");
        if W.is_none() || w.gk("sim").is_none() || self.sim_t(w) - self._KNOB.gk("t").f() < KNOB_EVERY {
            return V::None;
        }
        let t = self.sim_t(w);
        self._KNOB.set("t", t);
        let ob = self.knob_obs(w).fvec();
        let out: Vec<f64> = {
            let wa = W.arr_ref();
            let k = wa.shape[1];
            np::vec_mat(&ob, &wa.data, k).into_iter().map(|z| crate::nptanh::tanh(z)).collect()
        };
        let vals = self.knob_values(&V::arr1(out));
        self.knob_globals(&vals);
        w.set("knobs", vals);
        V::None
    }

    /// `def knob_values(out):`  (reference line 1316)
    /// tanh outputs (-1..1, one per KNOBS entry) -> {global: value}; 0 = the rule's base value. (RL brain shares it.)
    pub fn knob_values(&mut self, out: &V) -> V {
        self.p02_knob_base_init();
        let base = self._KNOB.gk("base");
        let vals = V::new_dict();
        let out = out.fvec();
        for (&(nm, how, span, lo, hi), t) in KNOBS.iter().zip(out.iter()) {
            let b = base.gk(nm).f();
            let v = if how == "add" { b + span * *t } else { b * (span * *t).exp() };
            vals.set(nm, np::pymin(np::pymax(v, lo), hi));
        }
        let tl = np::pymin(vals.gk("TRIM_LO").f(), vals.gk("TRIM_HI").f() - 0.05);
        vals.set("TRIM_LO", tl);
        vals
    }

    /// `def knob_globals(vals):`  (reference line 1329)
    pub fn knob_globals(&mut self, vals: &V) -> V {
        for (k, v) in vals.items() {
            self.knob_put(k.as_str(), v.f());
        }
        V::None
    }

    /// `def knob_poll(now):`  (reference line 1333)
    /// Live: re-read the knob policy when it changes; only while KNOB_ON exists.
    pub fn knob_poll(&mut self, now: &V) -> V {
        if now.f() - self._KNOB.gk("poll").f() < 2.0 {
            return V::None;
        }
        self._KNOB.set("poll", now.clone());
        let r: Result<(), String> = (|| {
            if !std::path::Path::new(&KNOB_ON()).exists() {
                if !self._KNOB.gk("W").is_none() {
                    self.p02_knob_set(None)?;
                    self._KNOB.set("mtime", V::None);
                    self.eprint("ringbox: KNOB PILOT off (plain rules)");
                }
                return Ok(());
            }
            let kf = KNOB_FILE();
            let mt = p02_mtime(&kf).map_err(|e| p02_oserr(&e, &kf))?;
            if V::F(mt) != self._KNOB.gk("mtime") {
                let theta = p02_load_theta(&kf)?;
                self.p02_knob_set(Some(theta))?;
                self._KNOB.set("mtime", mt);
                self.eprint("ringbox: KNOB PILOT loaded");
            }
            Ok(())
        })();
        if let Err(e) = r {
            if !self._KNOB.gk("W").is_none() {
                let _ = self.p02_knob_set(None);
            }
            self.eprint(format!("ringbox: KNOB PILOT load failed: {e}"));
        }
        V::None
    }

    /// `def _size_norm(smax, big, dot):`  (reference line 1754)
    /// 1 / mean drawn weight for these settings (a big grain = dot^2 pixels at half weight): the ring's mean brightness
    /// stays where it was without sizes. Exact integral of s^2 x n(s), n ~ s^-3 on [1, smax].
    pub fn _size_norm(&mut self, smax: &V, big: &V, dot: &V) -> V {
        let (smax, big) = (smax.f(), big.f());
        if smax == 0.0 { panic!("ZeroDivisionError: 0.0 cannot be raised to a negative power"); }
        let den = 1.0 - smax.powf(-2.0);
        if den == 0.0 { panic!("ZeroDivisionError: float division by zero"); }
        let c = 2.0 / den;                                      // n(s) = c s^-3
        let mb = np::pymin(big, smax);
        if mb <= 0.0 { panic!("ValueError: math domain error"); }
        let lo = c * mb.ln();                                   // mean s^2 over the 1-pixel grains
        let hi = if big < smax {
            let q = smax / big;
            if q <= 0.0 { panic!("ValueError: math domain error"); }
            c * q.ln()
        } else { 0.0 };                                         // ... over the big ones
        let half_dd = match dot {
            V::I(d) => 0.5 * *d as f64 * *d as f64,
            _ => 0.5 * dot.f() * dot.f(),
        };
        let den2 = lo + hi * half_dd;
        if den2 == 0.0 { panic!("ZeroDivisionError: float division by zero"); }
        V::F(1.0 / den2)
    }

    /// `def size_params():`  (reference line 1763)
    /// (max, big, norm, dot) for ring.comp, from GRAIN_SIZES or the test override file.
    pub fn size_params(&mut self) -> V {
        let path = SIZES_TEST_FILE();
        let m: V = match p02_mtime(&path) { Ok(t) => V::F(t), Err(_) => V::None };
        if m != self._SIZES.gk("m") || self._SIZES.gk("p").is_none() {
            let (mut smax, mut big, mut dot) = (GRAIN_SIZES.0, GRAIN_SIZES.1, GRAIN_SIZES.2);
            if !m.is_none() {
                let parsed = (|| -> Option<(f64, f64, i64)> {
                    let d = p02_json_load(&path)?;
                    let a = p02_pyfloat(&p02_jget(&d, "max")?)?;
                    let b = p02_pyfloat(&p02_jget(&d, "big")?)?;
                    let c = p02_pyint(&p02_jget(&d, "dot")?)?;
                    Some((a, b, c))
                })();
                if let Some((a, b, c)) = parsed { smax = a; big = b; dot = c; }
            }
            let nrm = self._size_norm(&V::F(smax), &V::F(big), &V::I(dot));
            self._SIZES.set("m", m);
            self._SIZES.set("p", tup![smax, big, nrm, dot]);
        }
        self._SIZES.gk("p")
    }

    /// `def _cam_test():`  (reference line 1786)
    pub fn _cam_test(&mut self) -> V {
        let path = CAM_TEST_FILE();
        let m = match p02_mtime(&path) {
            Ok(t) => t,
            Err(_) => {
                self._CAMTEST.set("m", V::None);
                self._CAMTEST.set("k", V::None);
                return V::None;
            }
        };
        if V::F(m) != self._CAMTEST.gk("m") {
            let k = (|| -> Option<f64> {
                let d = p02_json_load(&path)?;
                p02_pyfloat(&p02_jget(&d, "k")?)
            })();
            self._CAMTEST.set("m", m);
            self._CAMTEST.set("k", V::from(k));
        }
        self._CAMTEST.gk("k")
    }

    /// `def camera():`  (reference line 1800)
    /// The phone brain monkeypatches sim.camera: its hook (when installed) answers first; None = the desktop camera.
    pub fn camera(&mut self) -> V {
        if let Some(hook) = self.camera_hook.take() {
            let r = hook(self);
            self.camera_hook = Some(hook);
            if let Some((ro, fw, rt, up)) = r {
                return tup![ro, fw, rt, up];
            }
        }
        self.camera_desktop()
    }

    /// The ORIGINAL sim.camera (the phone brain's wrapper calls this one).
    /// `def ridep_update(dt):`  2026-11-21 RIDE: the view follows the cockpit orientation, critically damped
    pub fn ridep_update(&mut self, dt: &V) -> V {
        let tf = self._PLAYER.gk("fw").v3();
        let tu = self._PLAYER.gk("up").v3();
        if self._RIDEP.gk("fw").is_none() {
            self._RIDEP.upd(&[("fw", V::from(tf)), ("up", V::from(tu)), ("vf", V::zeros3()), ("vu", V::zeros3())]);
            return V::None;
        }
        let (w2, w) = (RIDEP_W * RIDEP_W, 2.0 * RIDEP_W);
        let dt = dt.f();
        for (k, kv, t) in [("fw", "vf", tf), ("up", "vu", tu)] {
            let x0 = self._RIDEP.gk(k).v3();
            let v0 = self._RIDEP.gk(kv).v3();
            let v = np::add3(v0, np::scale3(np::sub3(np::scale3(np::sub3(t, x0), w2), np::scale3(v0, w)), dt));
            let x = np::add3(x0, np::scale3(v, dt));
            self._RIDEP.set(kv, V::from(v));
            self._RIDEP.set(k, V::from(np::div3(x, np::pymax(np::norm3(x), 1e-9))));
        }
        V::None
    }

    pub fn camera_desktop(&mut self) -> V {
        fn std_view(el: f64, az: f64, dist: f64) -> (V3, V3, V3) {
            let (ce, se) = (el.cos(), el.sin());
            let (ca, sa) = (az.cos(), az.sin());
            let ro = [dist * ce * sa, -dist * ce * ca, dist * se];   // z up; the ring lies in z = 0
            let fw = np::div3(np::neg3(ro), np::norm3(ro));
            let rt = np::cross3(fw, [0.0, 0.0, 1.0]);
            let rt = np::div3(rt, np::norm3(rt));
            (ro, fw, rt)
        }
        let k_test = self._cam_test();
        if !k_test.is_none() {                                // TEST HOOK: the standard view at CAM_D x k
            let (ro, fw, rt) = std_view(CAM_EL, CAM_AZ, CAM_D * k_test.f());
            return tup![ro, fw, rt, np::cross3(rt, fw)];
        }
        if self.CAM_MODE == "pilot" && !self._PLAYER.gk("ro").is_none() && !self._RIDEP.gk("fw").is_none() {   // RIDE: the smoothed view
            let fw = self._RIDEP.gk("fw").v3();
            let rt = np::cross3(fw, self._RIDEP.gk("up").v3());
            let rt = np::div3(rt, np::pymax(np::norm3(rt), 1e-9));
            return tup![self._PLAYER.gk("ro").arr_copy(), V::from(fw), V::from(rt), V::from(np::cross3(rt, fw))];
        }
        if (self.CAM_MODE == "cockpit" || self.CAM_MODE == "pilot") && !self._PLAYER.gk("ro").is_none() {
            let p = self._PLAYER.clone();
            return tup![p.gk("ro").arr_copy(), p.gk("fw"), p.gk("rt"), p.gk("up")];
        }
        if self.CAM_MODE == "free" && !self._FREE.gk("ro").is_none() {
            let b = self.free_basis();
            return tup![self._FREE.gk("ro").arr_copy(), b.at(0), b.at(1), b.at(2)];
        }
        if self.CAM_MODE == "ride" && !self._RIDE.gk("ro").is_none() {
            let ro = self._RIDE.gk("ro").v3();
            let mut fw = np::sub3(self._RIDE.gk("at").v3(), ro);
            fw = np::div3(fw, np::pymax(np::norm3(fw), 1e-9));
            let mut rt = np::cross3(fw, [0.0, 0.0, 1.0]);
            if np::norm3(rt) < 1e-6 {
                rt = np::cross3(fw, [0.0, 1.0, 0.0]);
            }
            rt = np::div3(rt, np::norm3(rt));
            let up = np::cross3(rt, fw);
            return tup![ro, fw, rt, up];
        }
        let (el, az, dist) = if self.CAM_MODE == "portrait" {
            (PORTRAIT_EL, PORTRAIT_AZ, CAM_D * self.PORTRAIT_ZOOM)
        } else {
            (CAM_EL, CAM_AZ, CAM_D)
        };
        let (ro, fw, mut rt) = std_view(el, az, dist);
        let mut up = np::cross3(rt, fw);
        if self.CAM_MODE == "portrait" {
            // roll the whole image basis about the view axis; ring.comp and image.glsl share it, so the
            // splat and the bodies stay locked together.
            let (cr, sr) = (PORTRAIT_ROLL.cos(), PORTRAIT_ROLL.sin());
            let rt2 = np::add3(np::scale3(rt, cr), np::scale3(up, sr));
            let up2 = np::add3(np::scale3(rt, -sr), np::scale3(up, cr));
            rt = rt2;
            up = up2;
        }
        tup![ro, fw, rt, up]
    }
}
