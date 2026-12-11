//! `ringbox_rs.Core`: the RINGBOX world (ringbox-core) for the desktop renderer. sim.py keeps its GPU plumbing (the
//! renderer's compute-stage api: kernels, textures, run, render_uniform); this module drives it from Rust through
//! that same api object. Installed by shaders/_lib/ringbox_rust.py when RINGBOX_RUST=1.
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PySet, PyString, PyTuple};
use ringbox_core::{tup, Api, Arr, Clock, Rb, V};
use std::collections::HashMap;

/// Python object -> V (api.inputs, save metadata)
fn to_v(o: &Bound<'_, PyAny>) -> PyResult<V> {
    if o.is_none() { return Ok(V::None); }
    if o.is_instance_of::<PyBool>() { return Ok(V::B(o.extract()?)); }
    if o.is_instance_of::<PyInt>() { return Ok(V::I(o.extract()?)); }
    if o.is_instance_of::<PyFloat>() { return Ok(V::F(o.extract()?)); }
    if o.is_instance_of::<PyString>() { return Ok(V::from(o.extract::<String>()?)); }
    if let Ok(t) = o.downcast::<PyTuple>() { return Ok(V::tuple(t.iter().map(|x| to_v(&x)).collect::<PyResult<_>>()?)); }
    if let Ok(l) = o.downcast::<PyList>() { return Ok(V::list(l.iter().map(|x| to_v(&x)).collect::<PyResult<_>>()?)); }
    if let Ok(d) = o.downcast::<PyDict>() {
        let out = V::new_dict();
        for (k, v) in d.iter() { out.set(to_v(&k)?, to_v(&v)?); }
        return Ok(out);
    }
    if let Ok(s) = o.downcast::<PySet>() { return Ok(V::set_from(s.iter().map(|x| to_v(&x)).collect::<PyResult<_>>()?)); }
    if o.hasattr("dtype")? && o.hasattr("shape")? {
        let shape: Vec<usize> = o.getattr("shape")?.extract()?;
        if shape.is_empty() {   // numpy scalar / 0-d
            let item = o.call_method0("item")?;
            return to_v(&item);
        }
        let kind: String = o.getattr("dtype")?.getattr("kind")?.extract()?;
        let flat: Vec<f64> = o.call_method1("astype", ("float64",))?.call_method0("ravel")?.call_method0("tolist")?.extract()?;
        let dtype = match kind.as_str() { "f" => "f8", "i" => "i8", "u" => "u4", "b" => "?", _ => "f8" };
        return Ok(V::arr(Arr { dtype, shape, data: flat }));
    }
    if o.hasattr("item")? { return to_v(&o.call_method0("item")?); }
    Ok(V::handle(&o.repr()?.to_string()))
}

/// V -> Python object (uniform values, state)
fn to_py(py: Python<'_>, v: &V, objs: &HashMap<String, Py<PyAny>>) -> PyResult<Py<PyAny>> {
    Ok(match v {
        V::None | V::Sim(_) | V::P(..) => py.None(),
        V::B(b) => PyBool::new(py, *b).to_owned().into_any().unbind(),
        V::I(i) => i.into_pyobject(py)?.into_any().unbind(),
        V::F(x) => x.into_pyobject(py)?.into_any().unbind(),
        V::S(s) => PyString::new(py, s).into_any().unbind(),
        V::H(h) => objs.get(&**h).map(|o| o.clone_ref(py)).unwrap_or_else(|| py.None()),
        V::T(t) => {
            let items = t.iter().map(|x| to_py(py, x, objs)).collect::<PyResult<Vec<_>>>()?;
            PyTuple::new(py, items)?.into_any().unbind()
        }
        V::L(_) | V::Q(_) => {
            let items = v.iter_vec().iter().map(|x| to_py(py, x, objs)).collect::<PyResult<Vec<_>>>()?;
            PyList::new(py, items)?.into_any().unbind()
        }
        V::D(_) => {
            let d = PyDict::new(py);
            for (k, x) in v.items() { d.set_item(to_py(py, &k, objs)?, to_py(py, &x, objs)?)?; }
            d.into_any().unbind()
        }
        V::Set(_) => {
            let items = v.iter_vec().iter().map(|x| to_py(py, x, objs)).collect::<PyResult<Vec<_>>>()?;
            PySet::new(py, &items)?.into_any().unbind()
        }
        V::A(a) => {
            let a = a.borrow();
            let items: Vec<f64> = a.data.clone();
            PyTuple::new(py, items)?.into_any().unbind()
        }
    })
}

/// The renderer's compute-stage api, seen from Rust.
struct PyApi<'a, 'py> {
    py: Python<'py>,
    api: &'a Bound<'py, PyAny>,
    objs: &'a mut HashMap<String, Py<PyAny>>,
    err: &'a mut Option<PyErr>,
}
impl<'a, 'py> PyApi<'a, 'py> {
    fn obj(&self, h: &V) -> Bound<'py, PyAny> {
        let k = h.as_str();
        self.objs.get(k).unwrap_or_else(|| panic!("unknown GPU handle {k}")).bind(self.py).clone()
    }
    fn ok<T>(&mut self, r: PyResult<T>) -> Option<T> {
        match r { Ok(x) => Some(x), Err(e) => { if self.err.is_none() { *self.err = Some(e); } None } }
    }
}
impl<'a, 'py> Api for PyApi<'a, 'py> {
    fn kernel(&mut self, path: &str, name: &str) -> V {
        let r = self.api.call_method1("kernel", (path, name));
        let key = format!("kernel:{name}");
        if let Some(k) = self.ok(r) { self.objs.insert(key.clone(), k.unbind()); }
        V::handle(&key)
    }
    fn texture2d(&mut self, key: &str, size: (i64, i64), fmt: &str, nearest: bool) -> V {
        let kw = PyDict::new(self.py);
        let _ = kw.set_item("nearest", nearest);
        let r = self.api.call_method("texture2d", (size, fmt), Some(&kw));
        if let Some(t) = self.ok(r) { self.objs.insert(key.to_string(), t.unbind()); }
        V::handle(key)
    }
    fn ctx_texture(&mut self, key: &str, size: (i64, i64), comps: i64, dtype: &str) -> V {
        let kw = PyDict::new(self.py);
        let _ = kw.set_item("dtype", dtype);
        let r = self.api.getattr("ctx").and_then(|c| c.call_method("texture", (size, comps), Some(&kw)));
        if let Some(t) = self.ok(r) { self.objs.insert(key.to_string(), t.unbind()); }
        V::handle(key)
    }
    fn tex_filter_nearest(&mut self, tex: &V) {
        let t = self.obj(tex);
        let r = self.py.import("moderngl").and_then(|m| m.getattr("NEAREST")).and_then(|n| t.setattr("filter", (n.clone(), n)));
        self.ok(r);
    }
    fn tex_write(&mut self, tex: &V, data: &[u8], viewport: Option<(i64, i64, i64, i64)>) {
        let t = self.obj(tex);
        let b = PyBytes::new(self.py, data);
        let r = match viewport {
            None => t.call_method1("write", (b,)),
            Some(vp) => { let kw = PyDict::new(self.py); let _ = kw.set_item("viewport", vp); t.call_method("write", (b,), Some(&kw)) }
        };
        self.ok(r);
    }
    fn tex_read(&mut self, tex: &V) -> Vec<u8> {
        let t = self.obj(tex);
        let r = t.call_method0("read").and_then(|b| b.extract::<Vec<u8>>());
        self.ok(r).unwrap_or_default()
    }
    fn tex_info(&mut self, tex: &V) -> (i64, i64, i64, String) {
        let t = self.obj(tex);
        let r = (|| -> PyResult<(i64, i64, i64, String)> {
            let (w, h): (i64, i64) = t.getattr("size")?.extract()?;
            Ok((w, h, t.getattr("components")?.extract()?, t.getattr("dtype")?.extract()?))
        })();
        self.ok(r).unwrap_or((0, 0, 0, String::new()))
    }
    fn tex_release(&mut self, tex: &V) { let t = self.obj(tex); let r = t.call_method0("release"); self.ok(r); }
    fn expose(&mut self, uniform: &str, tex: &V) { let t = self.obj(tex); let r = self.api.call_method1("expose", (uniform, t)); self.ok(r); }
    fn run(&mut self, kernel: &V, groups: (i64, i64, i64), images: &[(i64, V)], samplers: &[(i64, V)], uniforms: &V) {
        let py = self.py;
        let r = (|| -> PyResult<()> {
            let k = self.obj(kernel);
            let im = PyDict::new(py);
            for (u, t) in images { im.set_item(*u, self.obj(t))?; }
            let kw = PyDict::new(py);
            kw.set_item("images", im)?;
            if !samplers.is_empty() {
                let sm = PyDict::new(py);
                for (u, t) in samplers { sm.set_item(*u, self.obj(t))?; }
                kw.set_item("samplers", sm)?;
            }
            kw.set_item("uniforms", to_py(py, uniforms, self.objs)?)?;
            self.api.call_method("run", (k, groups), Some(&kw))?;
            Ok(())
        })();
        self.ok(r);
    }
    fn render_uniform(&mut self, name: &str, value: &V) {
        let r = to_py(self.py, value, self.objs).and_then(|v| self.api.call_method1("render_uniform", (name, v)).map(|_| ()));
        self.ok(r);
    }
}

/// time.monotonic() / time.time() from Python's own `time` module: the core sees exactly the clock sim.py would
/// (and a test harness that fakes `time` fakes both worlds alike)
struct PyClock;
impl Clock for PyClock {
    fn monotonic(&self) -> f64 {
        Python::attach(|py| py.import("time").and_then(|t| t.call_method0("monotonic")).and_then(|v| v.extract()).unwrap_or(0.0))
    }
    fn time(&self) -> f64 {
        Python::attach(|py| py.import("time").and_then(|t| t.call_method0("time")).and_then(|v| v.extract()).unwrap_or(0.0))
    }
}

#[pyclass(unsendable)]
struct Core {
    rb: Rb,
    objs: HashMap<String, Py<PyAny>>,
}

impl Core {
    fn with_api<R>(&mut self, api: &Bound<'_, PyAny>, f: impl FnOnce(&mut Rb, &mut dyn Api) -> R) -> PyResult<R> {
        let py = api.py();
        let mut err = None;
        let r = {
            let mut a = PyApi { py, api, objs: &mut self.objs, err: &mut err };
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&mut self.rb, &mut a)));
            match res {
                Ok(r) => r,
                Err(p) => {
                    let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                    return Err(pyo3::exceptions::PyRuntimeError::new_err(format!("ringbox core panicked: {msg}")));
                }
            }
        };
        if let Some(e) = err { return Err(e); }
        Ok(r)
    }
    fn sync_inputs(&mut self, api: &Bound<'_, PyAny>) -> PyResult<()> {
        self.rb.inputs = to_v(&api.getattr("inputs")?)?;
        Ok(())
    }
}

#[pymethods]
impl Core {
    #[new]
    fn new() -> Self {
        let mut rb = Rb::new(Box::new(PyClock));
        rb.rb_B = rb.ringbrain_init_state();
        Core { rb, objs: HashMap::new() }
    }
    /// sim.setup(api); grains(n) -> (P bytes, V bytes) = numpy's _grains_init + the free-slot scatter
    fn setup(&mut self, api: &Bound<'_, PyAny>, grains: Py<PyAny>) -> PyResult<()> {
        self.rb.grains_hook = Some(Box::new(move |n: i64| {
            Python::attach(|py| {
                let r = grains.call1(py, (n,)).expect("grains callback");
                r.extract::<(Vec<u8>, Vec<u8>)>(py).expect("grains callback result")
            })
        }));
        self.sync_inputs(api)?;
        self.with_api(api, |rb, a| { rb.setup(a); })
    }
    /// sim.step(api, dt)
    fn step(&mut self, api: &Bound<'_, PyAny>, dt: f64) -> PyResult<()> {
        self.sync_inputs(api)?;
        self.with_api(api, |rb, a| { rb.step(a, &V::F(dt)); })
    }
    /// sim.save_world(api) -> (meta dict, pickled py bytes)
    fn save_world(&mut self, py: Python<'_>, api: &Bound<'_, PyAny>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let mv = self.with_api(api, |rb, a| rb.save_world(a))?;
        let meta = mv.at(0);
        let blob = ringbox_core::pickle::dumps(&mv.at(1));
        Ok((to_py(py, &meta, &self.objs)?, PyBytes::new(py, &blob).into_any().unbind()))
    }
    /// sim.load_world(api, meta, py) with py given as pickle bytes
    fn load_world(&mut self, api: &Bound<'_, PyAny>, meta: &Bound<'_, PyAny>, blob: Vec<u8>) -> PyResult<String> {
        let m = to_v(meta)?;
        let pyv = ringbox_core::pickle::loads(&blob).map_err(pyo3::exceptions::PyValueError::new_err)?;
        let r = self.with_api(api, |rb, a| rb.load_world(a, &m, &pyv))?;
        Ok(r.pystr())
    }
    /// sim.fresh_state(api)
    fn fresh_state(&mut self, api: &Bound<'_, PyAny>) -> PyResult<String> {
        Ok(self.with_api(api, |rb, a| rb.fresh_state(a))?.pystr())
    }
    /// the GPU objects by api.state key (save states read / write their images in Python)
    fn textures(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let d = PyDict::new(py);
        for (k, o) in &self.objs { d.set_item(k, o.clone_ref(py))?; }
        Ok(d.into_any().unbind())
    }
    /// api.state[key] as a Python value (handles -> their GPU objects)
    fn state(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> { to_py(py, &self.rb.s.g(key), &self.objs) }
    // ---- 2026-11-21 FREE MODE mouse grab (shader-backdrop ctrl_ringbox.mp/freegrab.py): the desktop input layer drives the
    // SAME core functions the phone brain's touch layer calls (free_apply / free_chip) -- no core change, binding only.
    /// FREE editor view for the hit-test: {mode, free_map, free_sel, free_goals, paired, rect = _hud_rect(canvas, big)}
    fn free_view(&mut self, py: Python<'_>, canvas: (f64, f64)) -> PyResult<Py<PyAny>> {
        let w = self.rb.s.g("w");
        let d = V::new_dict();
        if w.truthy() {
            d.set("mode", w.g("mode"));
            d.set("free_map", w.get_or("free_map", true));
            d.set("free_sel", w.get_or("free_sel", "AB"));
            d.set("free_goals", w.g("free_goals"));
            let pr = if w.g("free_goals").truthy() { self.rb._free_paired(&w) } else { V::B(false) };
            d.set("paired", pr);
        }
        d.set("rect", self.rb._hud_rect(&tup![canvas.0, canvas.1], &V::B(true)));
        to_py(py, &d, &self.objs)
    }
    /// sim.free_apply(w, da, de, di, dn, snap_near=...) on the core's world (the phone touch's call)
    #[pyo3(signature = (da=0.0, de=0.0, di=0.0, dn=0.0, snap_near=false))]
    fn free_apply(&mut self, da: f64, de: f64, di: f64, dn: f64, snap_near: bool) {
        let w = self.rb.s.g("w");
        if w.truthy() {
            self.rb.free_apply(&w, &V::F(da), &V::F(de), &V::F(di), &V::F(dn), &V::I(0), &V::F(0.0), &V::B(false), &V::B(snap_near));
        }
    }
    /// sim.free_chip(w, nm): A / B / C / AB select, ROUND, RES, MENU (the phone's chip tap)
    fn free_chip(&mut self, nm: &str) {
        let w = self.rb.s.g("w");
        if w.truthy() {
            self.rb.free_chip(&w, &V::s(nm));
        }
    }
    // ---- 2026-11-21 MAP MENU (ctrl_ringbox.mp/freegrab.py): the desktop's clicks on the minimap / the menu
    /// sim.hud_menu_tap(w, canvas, xy, dry) -> (taken, (kind, arg) or None)
    #[pyo3(signature = (canvas, xy, dry=false))]
    fn hud_menu_tap(&mut self, canvas: (f64, f64), xy: (f64, f64), dry: bool) -> (bool, Option<(String, String)>) {
        let w = self.rb.s.g("w");
        if !w.truthy() {
            return (false, None);
        }
        self.rb.hud_menu_tap(&w, &tup![canvas.0, canvas.1], xy, dry)
    }
    /// sim.hud_menu_lists(slots): the save slots for the SAVE / LOAD pages (newest first)
    fn hud_menu_lists(&mut self, slots: Vec<String>) {
        self.rb.hud_menu_lists(&slots);
    }
}

// ------------------------------------------------------------------------------------------------ AUTOPILOT
/// `ringbox_rs.Autopilot`: shipP's optimizer pilot (crate ringbox-pilot) for the desktop input layer
/// ctrl_ringbox.mp/autopilot.py. tick_core(core, ...) reads the Rust world; tick(snap_dict, ...) takes the Python
/// world's snapshot. Both -> {"pad": xb dict | None, "uniforms": [(name, tuple)], "src", "summary", "plans"}.
#[pyclass(unsendable)]
struct Autopilot {
    ap: ringbox_pilot::Autopilot,
}

fn stderr_log() -> pilot_core::Log {
    std::sync::Arc::new(|m: &str| eprintln!("ringbox: {m}"))
}

fn v3_of(o: &Bound<'_, PyAny>) -> PyResult<[f64; 3]> {
    let v: Vec<f64> = o.extract()?;
    Ok([v[0], v[1], v[2]])
}

fn snap_of(d: &Bound<'_, PyDict>) -> PyResult<ringbox_pilot::Snap> {
    let g = |k: &str| -> PyResult<Bound<'_, PyAny>> {
        d.get_item(k)?.ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(k.to_string()))
    };
    let mut bodies = vec![];
    for b in g("bodies")?.try_iter()? {
        let b = b?;
        bodies.push(ringbox_pilot::Body {
            name: b.get_item(0)?.extract()?, star: b.get_item(1)?.extract()?, x: v3_of(&b.get_item(2)?)?,
            v: v3_of(&b.get_item(3)?)?, m: b.get_item(4)?.extract()?, r: b.get_item(5)?.extract()?,
        });
    }
    let sh = g("ship")?;
    let ship = if sh.is_none() { None } else {
        let s = sh.downcast::<PyDict>()?;
        let f = |k: &str| -> PyResult<Bound<'_, PyAny>> { s.get_item(k)?.ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(k.to_string())) };
        Some(ringbox_pilot::ShipSt {
            x: v3_of(&f("x")?)?, v: v3_of(&f("v")?)?, fw: v3_of(&f("fw")?)?, rt: v3_of(&f("rt")?)?, up: v3_of(&f("up")?)?,
            om: v3_of(&f("om")?)?, boost_t: f("boost_t")?.extract()?, boost_until: f("boost_until")?.extract()?, now: f("now")?.extract()?,
        })
    };
    // 2026-11-21 TWO JOBS: the farming team's job state (autopilot.py snap_py "team"; missing = no team info)
    let team = match d.get_item("team")? {
        Some(t) if !t.is_none() => team_of(t.downcast::<PyDict>()?)?,
        _ => ringbox_pilot::Team::default(),
    };
    Ok(ringbox_pilot::Snap { t: g("t")?.extract()?, su_per_s: g("su_per_s")?.extract()?, bodies, ship,
                             manual: g("manual")?.extract()?, star_mode: g("star_mode")?.extract()?, team })
}

/// team = {racing, target (str | None), mode (str | None), feed, farm, herd, ships: [(name, x, v, laser, beam | None)],
/// nukes: [(x, v, target, age)]}
fn team_of(t: &Bound<'_, PyDict>) -> PyResult<ringbox_pilot::Team> {
    let b = |k: &str| -> PyResult<bool> { Ok(match t.get_item(k)? { Some(v) if !v.is_none() => v.is_truthy()?, _ => false }) };
    let st = |k: &str| -> PyResult<Option<String>> { Ok(match t.get_item(k)? { Some(v) if !v.is_none() => Some(v.str()?.to_string()), _ => None }) };
    let mut out = ringbox_pilot::Team { racing: b("racing")?, target: st("target")?, mode: st("mode")?.unwrap_or_default(),
                                        feed: b("feed")?, farm: b("farm")?, herd: b("herd")?, ships: vec![], nukes: vec![] };
    if let Some(sh) = t.get_item("ships")? {
        for s in sh.try_iter()? {
            let s = s?;
            let bm = s.get_item(4)?;
            out.ships.push(ringbox_pilot::TeamShip { name: s.get_item(0)?.extract()?, x: v3_of(&s.get_item(1)?)?, v: v3_of(&s.get_item(2)?)?,
                                                     laser: s.get_item(3)?.is_truthy()?, beam: if bm.is_none() { None } else { Some(v3_of(&bm)?) } });
        }
    }
    if let Some(nk) = t.get_item("nukes")? {
        for n in nk.try_iter()? {
            let n = n?;
            out.nukes.push(ringbox_pilot::Nuke { x: v3_of(&n.get_item(0)?)?, v: v3_of(&n.get_item(1)?)?, target: n.get_item(2)?.str()?.to_string(),
                                                 age: n.get_item(3)?.extract()? });
        }
    }
    Ok(out)
}

impl Autopilot {
    fn out(&mut self, py: Python<'_>, snap: &ringbox_pilot::Snap, song: Option<(String, f64)>, bpm: f64) -> PyResult<Py<PyAny>> {
        let o = self.ap.tick(snap, &song, bpm);
        let d = PyDict::new(py);
        match &o.pad {
            None => d.set_item("pad", py.None())?,
            Some(p) => {
                let x = PyDict::new(py);
                x.set_item("ls", (p.ls[0], p.ls[1]))?;
                x.set_item("rs", (p.rs[0], p.rs[1]))?;
                x.set_item("rt", p.rt)?;
                x.set_item("lt", p.lt)?;
                let b = PyDict::new(py);
                b.set_item("lb", p.lb as i64)?;
                b.set_item("rb", p.rb as i64)?;
                x.set_item("btn", b)?;
                d.set_item("pad", x)?;
            }
        }
        let l = o.lights;
        let u = vec![
            ("u_apLight", (l.pulse, l.ship, 0.0, 1.0)),
            ("u_apStarCol", (l.star_col[0], l.star_col[1], l.star_col[2], 0.0)),
            ("u_apShipCol", (l.ship_col[0], l.ship_col[1], l.ship_col[2], 0.0)),
            ("u_apShipP", (l.ship_p[0], l.ship_p[1], l.ship_p[2], ringbox_pilot::lights::SHIP_RANGE)),
        ];
        d.set_item("uniforms", u)?;
        d.set_item("src", self.ap.src())?;
        d.set_item("summary", self.ap.last_summary.clone())?;
        d.set_item("plans", self.ap.plans)?;
        d.set_item("plan_age", o.plan_age)?;
        Ok(d.into_any().unbind())
    }
}

#[pymethods]
impl Autopilot {
    /// cfg keys: drums_dir, derived_dir, labels_dir (None = off), live_path (None = no live accents), config_path,
    /// threaded (True), replan_s (0.5), budget ("desktop" | "phone"), keep_labels (False), replay_dir (silent REPLAY
    /// packs; default RINGBOX_PILOT_REPLAY_DIR or ~/.local/share/shader-backdrop/features_v2; "" = off)
    #[new]
    fn new(cfg: &Bound<'_, PyDict>) -> PyResult<Self> {
        let s = |k: &str| -> PyResult<Option<String>> { Ok(match cfg.get_item(k)? { Some(v) if !v.is_none() => Some(v.extract()?), _ => None }) };
        let threaded = match cfg.get_item("threaded")? { Some(v) => v.extract()?, None => true };
        let replan_s = match cfg.get_item("replan_s")? { Some(v) => v.extract()?, None => 0.5 };
        let budget = if s("budget")?.as_deref() == Some("phone") { ringbox_pilot::plan::Budget::PHONE } else { ringbox_pilot::plan::Budget::DESKTOP };
        let log = stderr_log();
        let rhythm = pilot_core::rhythm::RhythmCfg { drums_dir: s("drums_dir")?.unwrap_or_default(), v2_dir: None, derived_dir: s("derived_dir")? };
        let live = match s("live_path")? {
            Some(p) => {
                let l = pilot_core::live::LiveAccents::idle();
                pilot_core::live::spawn_shm_reader(&l, p, s("config_path")?.unwrap_or_default(), log.clone());
                Some(l)
            }
            None => None,
        };
        // silent REPLAY packs: cfg replay_dir, else RINGBOX_PILOT_REPLAY_DIR, else the features_v2 folder song_replay.py
        // shuffles; "" = off
        let replay_dir = match s("replay_dir")? {
            Some(d) => Some(d),
            None => Some(std::env::var("RINGBOX_PILOT_REPLAY_DIR").unwrap_or_else(|_| {
                format!("{}/.local/share/shader-backdrop/features_v2", std::env::var("HOME").unwrap_or_default())
            })),
        }.filter(|d| !d.is_empty());
        let mut ap = ringbox_pilot::Autopilot::new(ringbox_pilot::Cfg { rhythm, labels_dir: s("labels_dir")?, log, threaded, replan_s, budget, replay_dir }, live);
        ap.keep_labels = match cfg.get_item("keep_labels")? { Some(v) => v.extract()?, None => false };
        Ok(Autopilot { ap })
    }
    /// one frame on the Rust world (RINGBOX_RUST=1): now = time.monotonic(), song = inputs["song"], bpm = u_beat_bpm
    #[pyo3(signature = (core, now, song=None, bpm=0.0))]
    fn tick_core(&mut self, py: Python<'_>, core: &mut Core, now: f64, song: Option<(String, f64)>, bpm: f64) -> PyResult<Py<PyAny>> {
        let snap = ringbox_pilot::snap::from_rb(&mut core.rb, now);
        self.out(py, &snap, song, bpm)
    }
    /// one frame on the Python world's snapshot dict (autopilot.py builds it)
    #[pyo3(signature = (snap, song=None, bpm=0.0))]
    fn tick(&mut self, py: Python<'_>, snap: &Bound<'_, PyDict>, song: Option<(String, f64)>, bpm: f64) -> PyResult<Py<PyAny>> {
        let snap = snap_of(snap)?;
        self.out(py, &snap, song, bpm)
    }
    fn preempt(&mut self) { self.ap.preempt(); }
    /// the host's music gate: False = not music (the synthetic clock runs), None = unknown (the pilot's own rule)
    #[pyo3(signature = (h=None))]
    fn music_hint(&mut self, h: Option<bool>) { self.ap.set_music_hint(h); }
    /// stop the live-accents reader (sim.py hot reload: the old layer's pilot)
    fn close(&self) { self.ap.close(); }
    fn resume(&mut self) { self.ap.resume(); }
    /// the kept labels as JSON strings (keep_labels=True), cleared
    fn take_labels(&mut self) -> Vec<String> { self.ap.labels.drain(..).map(|v| v.to_string()).collect() }
    /// the realized show so far (JSON): hits, landed, kinds, near misses, wrecks
    fn report(&self) -> String { self.ap.stats.json().to_string() }
}

#[pymodule]
fn ringbox_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Core>()?;
    m.add_class::<Autopilot>()?;
    Ok(())
}
