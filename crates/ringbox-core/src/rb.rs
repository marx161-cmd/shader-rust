//! `Rb` = the sim.py MODULE: its run-time-mutable globals, api.state / api.inputs, the clock, the stderr echo, and
//! the hooks the phone brain installs (camera, cam_fov, grains_init) -- everything sim.py functions reach through
//! module scope. Every sim.py function is a method on `Rb` (split over src/sim/*.rs by line range).
#![allow(non_snake_case)]
use crate::value::{V, V3};
use crate::{dict, tup};

/// The GPU side sim.py talks to through `api` (renderer.py on the desktop, FakeApi in the phone brain).
/// Textures / kernels are opaque handles (`V::H(name)`); the name is the api.state key sim.py stores them under.
pub trait Api {
    /// api.kernel(path, name)
    fn kernel(&mut self, path: &str, name: &str) -> V;
    /// api.texture2d(size, fmt, nearest=...) stored under s[key]
    fn texture2d(&mut self, key: &str, size: (i64, i64), fmt: &str, nearest: bool) -> V;
    /// api.ctx.texture(size, comps, dtype=...) stored under s[key]
    fn ctx_texture(&mut self, key: &str, size: (i64, i64), comps: i64, dtype: &str) -> V;
    /// tex.filter = (NEAREST, NEAREST)
    fn tex_filter_nearest(&mut self, _tex: &V) {}
    /// tex.write(data) / tex.write(data, viewport=(x, y, w, h))
    fn tex_write(&mut self, tex: &V, data: &[u8], viewport: Option<(i64, i64, i64, i64)>);
    /// tex.read()
    fn tex_read(&mut self, tex: &V) -> Vec<u8>;
    /// (tex.size[0], tex.size[1], tex.components, tex.dtype)
    fn tex_info(&mut self, tex: &V) -> (i64, i64, i64, String);
    /// tex.release()
    fn tex_release(&mut self, _tex: &V) {}
    /// api.expose(uniform, tex)
    fn expose(&mut self, uniform: &str, tex: &V);
    /// api.run(kernel, groups, images={unit: tex}, samplers={unit: tex}, uniforms={...})
    fn run(&mut self, kernel: &V, groups: (i64, i64, i64), images: &[(i64, V)], samplers: &[(i64, V)], uniforms: &V);
    /// api.render_uniform(name, value)
    fn render_uniform(&mut self, name: &str, value: &V);
}

/// time.monotonic() / time.time(): real by default, a fake one in the parity harness
pub trait Clock {
    fn monotonic(&self) -> f64;
    fn time(&self) -> f64;
}
pub struct RealClock;
impl Clock for RealClock {
    fn monotonic(&self) -> f64 {
        let mut ts = libc_timespec { tv_sec: 0, tv_nsec: 0 };
        unsafe { clock_gettime(1, &mut ts) };
        ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
    }
    fn time(&self) -> f64 {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
    }
}
#[repr(C)]
struct libc_timespec { tv_sec: i64, tv_nsec: i64 }
extern "C" { fn clock_gettime(clk: i32, ts: *mut libc_timespec) -> i32; }

/// Hooks the phone brain installs in place of sim.camera / sim.cam_fov (brain.py monkeypatches them).
pub type CameraHook = Box<dyn Fn(&mut Rb) -> Option<(V3, V3, V3, V3)>>;
pub type FovHook = Box<dyn Fn(&mut Rb) -> Option<f64>>;

pub struct Rb {
    // ---------------- api.state / api.inputs (Python dicts)
    pub s: V,
    pub inputs: V,
    // ---------------- run-time-mutable module globals (same names as sim.py)
    pub CAM_MODE: String,
    pub STAR_LUM: f64,
    pub SIM_SPEED: f64,
    pub SPEED_MAX: f64,
    pub STAR_TAP_COLOUR: bool,
    pub STAR_MODES: Vec<String>,
    pub ORIGIN_TAGS: bool,
    pub GW: i64,
    pub GH: i64,
    pub EW: i64,
    pub N_RING0: i64,
    pub SPLAT_K_RING: f64,
    pub RING_GRAIN_M: f64,
    pub PACK_C: f64,
    pub PORTRAIT_ZOOM: f64,
    pub HUD_CORNER: (f64, f64),
    pub HUD_PAD: Option<(f64, f64)>,
    pub HUD_SIZE: f64,
    pub HUD_SIZE_FREE: f64,
    /// 2026-11-21 MAP MENU (sim.py HUD_MENU_ROW / HUD_MENU_TOP / HUD_MENU_CAMS): row height x min(canvas); px from the
    /// canvas top to the chip row over the big block (None = AUTO); the host's camera stops (None = cam_list)
    pub HUD_MENU_ROW: f64,
    pub HUD_MENU_TOP: Option<f64>,
    pub HUD_MENU_CAMS: Option<Vec<String>>,
    /// 2026-11-21 REAL RING (sim.py _HUD["ring_src"]): the ring's binned profile (centres, density, plane normal x / y / z)
    pub hud_ring_src: Option<(Vec<f64>, Vec<f64>, [Vec<f64>; 3])>,
    pub HEADLESS: bool,
    // the KNOBS (knob_globals / the RL brain set them; knob_base reads _KNOB["base"])
    pub RING_LOW: f64, pub DIVE_DV_MAX: f64, pub DIVE_DV_SHARE: f64, pub TRIM_HI: f64, pub TRIM_LO: f64,
    pub NUKE_DV: f64, pub NUKE_SHARE: f64, pub LIFT_X: f64, pub FEED_OPP: f64, pub OVT_LEAD: f64, pub OVT_TAU: f64,
    pub OVT_DAMP: f64, pub OVT_GAP: f64, pub ROSETTE_KP: f64, pub ROSETTE_KD: f64, pub STAR_F: f64, pub RING_PAUSE: f64,
    pub FORM_TAU: f64, pub FORM_SWAP: f64,
    // the module's state dicts (Python dicts, same keys)
    pub _PILOT: V,
    pub _GC_T: V,
    pub _RIDE: V,
    /// 2026-11-21 AUTOPILOT RIDE view: the smoothed nose / up (+ rates); None = outside RIDE
    pub _RIDEP: V,
    pub _FREE: V,
    pub _SAVE_HUD: V,
    pub _HUD: V,
    pub _PLAYER: V,
    pub _FLY: V,
    pub _PILOT_T: V,
    pub _KNOB: V,
    pub _SIZES: V,
    pub _CAMTEST: V,
    // ---------------- other modules' state
    /// ringbrain._B
    pub rb_B: V,
    /// losslog module state (_CODE etc.)
    pub ll: V,
    // ---------------- environment
    pub clock: Box<dyn Clock>,
    /// every "ringbox: ..." line printed to stderr this step (the phone brain's _Tee reads them)
    pub stderr_lines: Vec<String>,
    /// also write them to the real stderr (the brain's log)
    pub echo_stderr: bool,
    pub camera_hook: Option<CameraHook>,
    pub fov_hook: Option<FovHook>,
    /// brain.py: sim._grains_init = lambda n: (zeros((1, 4)), zeros((1, 4)))  -- the phone seeds its own ring
    pub phone_grains: bool,
    /// DESKTOP (ringbox-py): the grain pool from the Python side -- returns the final (P, V) float32 bytes of
    /// _reset() (= _grains_init(GW * GH) + the RING_FILL0 free-slot scatter), so numpy's own RNG stays the source
    pub grains_hook: Option<Box<dyn FnMut(i64) -> (Vec<u8>, Vec<u8>)>>,
    /// PARITY TRACE (diagnostics only): RBX_TRACE=<file> + RBX_TRACE_T0/T1 (sim time window) -> every traced function
    /// entry writes its name + all body states (f64 bits); py_harness.py writes the same from the Python side
    pub trace: Option<(std::fs::File, f64, f64)>,
    pub trace_live: bool,
}

/// knob value by name (knob_globals / globals()[name])
macro_rules! knob_fields { ($m:ident) => { $m!(RING_LOW DIVE_DV_MAX DIVE_DV_SHARE TRIM_HI TRIM_LO NUKE_DV NUKE_SHARE LIFT_X FEED_OPP OVT_LEAD OVT_TAU OVT_DAMP OVT_GAP ROSETTE_KP ROSETTE_KD STAR_F RING_PAUSE FORM_TAU FORM_SWAP) }; }

impl Rb {
    /// The module as `import sim` leaves it on the DESKTOP (renderer). The phone brain then applies its overrides
    /// (Rb::phone_overrides). `grains_setting` = sim._grains_setting(GRAINS_DEFAULT) (desktop: reads GRAINS_FILE).
    pub fn new(clock: Box<dyn Clock>) -> Rb {
        let mut r = Rb {
            s: V::new_dict(),
            inputs: V::new_dict(),
            CAM_MODE: "normal".into(),
            STAR_LUM: 1.0,
            SIM_SPEED: 1.0,
            SPEED_MAX: 5.0,
            STAR_TAP_COLOUR: false,
            STAR_MODES: ["white/blue", "orange", "red", "phone", "laser", "radar", "gravity", "loud"].iter().map(|s| s.to_string()).collect(),
            ORIGIN_TAGS: true,
            GW: 0, GH: 0, EW: 1024, N_RING0: 0, SPLAT_K_RING: 0.0, RING_GRAIN_M: 0.0,
            PACK_C: 0.05,
            PORTRAIT_ZOOM: 1.2,
            HUD_CORNER: (0.0, 0.0),
            HUD_PAD: None,
            HUD_SIZE: 0.1,
            HUD_SIZE_FREE: 0.2,
            HUD_MENU_ROW: 0.015,
            HUD_MENU_TOP: None,
            HUD_MENU_CAMS: None,
            hud_ring_src: None,
            HEADLESS: std::env::var("RINGBOX_HEADLESS").map(|v| v == "1").unwrap_or(false),
            RING_LOW: 1.0, DIVE_DV_MAX: 0.6, DIVE_DV_SHARE: 0.35, TRIM_HI: 1.05, TRIM_LO: 1.01, NUKE_DV: 0.12,
            NUKE_SHARE: 0.6, LIFT_X: 1.0, FEED_OPP: 0.95, OVT_LEAD: 0.08, OVT_TAU: 1.5, OVT_DAMP: 0.3, OVT_GAP: 0.26,
            ROSETTE_KP: 2.2, ROSETTE_KD: 2.6, STAR_F: 0.55, RING_PAUSE: 0.15, FORM_TAU: 1.5, FORM_SWAP: 1.5,
            _PILOT: V::None,
            _GC_T: V::new_dict(),
            _RIDE: dict! {"ro" => V::None, "at" => V::None, "dir" => V::None},
            _RIDEP: dict! {"fw" => V::None, "up" => V::None, "vf" => V::None, "vu" => V::None},
            _FREE: dict! {"ro" => V::None, "yaw" => 0.0, "pitch" => 0.0},
            _SAVE_HUD: dict! {"text" => V::None},
            _HUD: dict! {"on" => V::None, "t" => -1e9, "u" => V::new_dict(), "pos" => V::None, "drag" => V::None,
                         "menu" => V::None, "slots" => V::list(vec![]), "cam" => V::None, "cam_cur" => V::None},
            _PLAYER: dict! {"fw" => [1.0, 0.0, 0.0], "rt" => [0.0, -1.0, 0.0], "up" => [0.0, 0.0, 1.0], "om" => [0.0, 0.0, 0.0],
                "beam" => V::None, "boost_t" => -1e9, "boost_until" => -1e9, "ro" => V::None, "mode" => "off",
                "target" => V::None, "prs" => V::new_dict(), "cant_hold" => false, "burning" => false},
            _FLY: dict! {"cmd" => V::arr1(vec![0.0, 0.0]), "z" => 0.0, "lock" => V::None, "form" => false, "on" => false},
            _PILOT_T: dict! {"t" => -1e9, "mtime" => V::None},
            _KNOB: dict! {"W" => V::None, "base" => V::None, "t" => -1e9, "poll" => -1e9, "mtime" => V::None},
            _SIZES: dict! {"m" => V::None, "p" => V::None},
            _CAMTEST: dict! {"m" => V::None, "k" => V::None},
            rb_B: V::None,
            ll: dict! {"_CODE" => V::None},
            clock,
            stderr_lines: Vec::new(),
            echo_stderr: true,
            camera_hook: None,
            fov_hook: None,
            phone_grains: false,
            grains_hook: None,
            trace_live: false,
            trace: std::env::var("RBX_TRACE").ok().and_then(|p| std::fs::File::create(p).ok()).map(|f| {
                let g = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
                (f, g("RBX_TRACE_T0", 0.0), g("RBX_TRACE_T1", 1e18))
            }),
        };
        let g = r._grains_setting(&V::I(crate::consts::GRAINS_DEFAULT)).i();
        let g = std::env::var("RINGBOX_GW").ok().and_then(|v| v.parse::<i64>().ok()).unwrap_or(g);
        r.set_pool(g);
        r.rb_B = V::new_dict(); // ringbrain_init_state() is called by the brain / the driver after construction
        let _ = tup![1.0];
        r
    }

    /// GW = GH = side; N_RING0, SPLAT_K_RING, RING_GRAIN_M follow (sim.py module top / brain.py lines 189-193)
    pub fn set_pool(&mut self, side: i64) {
        use crate::consts::*;
        self.GW = side;
        self.GH = side;
        self.N_RING0 = ((self.GW * self.GH) as f64 * RING_FILL0) as i64;
        self.SPLAT_K_RING = SPLAT_K * (1024.0 * 1024.0) / self.N_RING0 as f64;
        self.RING_GRAIN_M = M_RING0 / self.N_RING0 as f64;
    }

    /// print(..., file=sys.stderr): the brain's log + its status echo
    pub fn eprint<S: Into<String>>(&mut self, s: S) {
        let s = s.into();
        if self.echo_stderr { eprintln!("{s}"); }
        for l in s.lines() { self.stderr_lines.push(l.to_string()); }
    }

    /// PARITY TRACE point (see `trace`): name + every body's x y z vx vy vz m r as f64 bit patterns
    pub fn tr(&mut self, name: &str, w: &V) {
        if self.trace.is_none() { return; }
        let simv = w.g("sim");
        if simv.is_none() { return; }
        let s = simv.sim_rc().borrow();
        let t = s.t();
        let (lo, hi) = (self.trace.as_ref().unwrap().1, self.trace.as_ref().unwrap().2);
        self.trace_live = t >= lo && t <= hi;
        if t < lo || t > hi { return; }
        let mut line = format!("{name} {:016x}", t.to_bits());
        for p in s.particles() {
            for v in [p.x, p.y, p.z, p.vx, p.vy, p.vz, p.m, p.r] { line.push_str(&format!(" {:016x}", v.to_bits())); }
        }
        line.push('\n');
        use std::io::Write;
        let _ = self.trace.as_mut().unwrap().0.write_all(line.as_bytes());
    }

    /// PARITY TRACE of a function RESULT (values as f64 bits), while the last `tr` point was inside the window
    pub fn trv(&mut self, name: &str, vals: &[f64]) {
        if !self.trace_live || self.trace.is_none() { return; }
        let mut line = format!("={name}");
        for v in vals { line.push_str(&format!(" {:016x}", v.to_bits())); }
        line.push('\n');
        use std::io::Write;
        let _ = self.trace.as_mut().unwrap().0.write_all(line.as_bytes());
    }

    /// globals()[name] for a knob
    pub fn knob_get(&self, name: &str) -> f64 {
        macro_rules! get { ($($f:ident)*) => { match name { $(stringify!($f) => self.$f,)* _ => panic!("not a knob: {name}") } }; }
        knob_fields!(get)
    }
    /// globals()[name] = v for a knob
    pub fn knob_put(&mut self, name: &str, v: f64) {
        macro_rules! put { ($($f:ident)*) => { match name { $(stringify!($f) => self.$f = v,)* _ => panic!("not a knob: {name}") } }; }
        knob_fields!(put)
    }
}
