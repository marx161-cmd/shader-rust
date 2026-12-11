//! REBOUND 5.2.2 for Rust: raw FFI (shim.c) + a small safe `Sim` wrapper with the calls ctrl_ringbox sim.py makes
//! through the Python package (rebound.Simulation): add / remove / integrate / particles[k] / energy /
//! angular_momentum / move_to_com / pickling (= reb_binarydata_simulation_to_stream, Simulation(bytes)).
use std::os::raw::{c_char, c_int, c_void};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Particle {
    pub x: f64, pub y: f64, pub z: f64,
    pub vx: f64, pub vy: f64, pub vz: f64,
    pub ax: f64, pub ay: f64, pub az: f64,
    pub m: f64, pub r: f64,
    pub name: *const c_char,
    pub ap: *mut c_void,
    pub sim: *mut c_void,
}
impl Particle {
    pub fn xyz(&self) -> [f64; 3] { [self.x, self.y, self.z] }
    pub fn vxyz(&self) -> [f64; 3] { [self.vx, self.vy, self.vz] }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Vec6d { pub x: f64, pub y: f64, pub z: f64, pub vx: f64, pub vy: f64, pub vz: f64 }

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Collision { pub p1: usize, pub p2: usize, pub gb: Vec6d, pub ri: usize }

#[repr(C)]
pub struct RebSim { _p: [u8; 0] }

pub type ResolveFn = extern "C" fn(*mut RebSim, Collision) -> c_int;

extern "C" {
    pub fn rbx_create() -> *mut RebSim;
    pub fn rbx_free(r: *mut RebSim);
    pub fn rbx_setup_ringbox(r: *mut RebSim);
    pub fn rbx_set_resolve(r: *mut RebSim, f: Option<ResolveFn>);
    pub fn rbx_t(r: *mut RebSim) -> f64;
    pub fn rbx_set_t(r: *mut RebSim, t: f64);
    pub fn rbx_dt(r: *mut RebSim) -> f64;
    pub fn rbx_G(r: *mut RebSim) -> f64;
    pub fn rbx_n(r: *mut RebSim) -> usize;
    pub fn rbx_particles(r: *mut RebSim) -> *mut Particle;
    pub fn rbx_particle_size() -> usize;
    pub fn rbx_add(r: *mut RebSim, m: f64, rad: f64, x: f64, y: f64, z: f64, vx: f64, vy: f64, vz: f64);
    pub fn rbx_remove(r: *mut RebSim, i: usize) -> c_int;
    pub fn rbx_integrate(r: *mut RebSim, tmax: f64) -> c_int;
    pub fn rbx_move_to_com(r: *mut RebSim);
    pub fn rbx_energy(r: *mut RebSim) -> f64;
    pub fn rbx_angular_momentum(r: *mut RebSim, out: *mut f64);
    pub fn rbx_pop_message(r: *mut RebSim, buf: *mut c_char) -> c_int;
    pub fn rbx_to_bytes(r: *mut RebSim, buf: *mut *mut c_char, size: *mut usize);
    pub fn rbx_free_buf(buf: *mut c_char);
    pub fn rbx_from_bytes(buf: *mut c_char, size: usize, warnings: *mut c_int) -> *mut RebSim;
}

/// Owned REBOUND simulation (freed on drop).
pub struct Sim { ptr: *mut RebSim }

impl Sim {
    /// rebound.Simulation() + sim.integrator = "ias15" + sim.collision = "line" (sim.py new_world)
    pub fn new_ringbox() -> Sim {
        assert_eq!(unsafe { rbx_particle_size() }, std::mem::size_of::<Particle>(), "reb_particle layout");
        let ptr = unsafe { rbx_create() };
        unsafe { rbx_setup_ringbox(ptr) };
        Sim { ptr }
    }
    pub fn raw(&self) -> *mut RebSim { self.ptr }
    pub fn t(&self) -> f64 { unsafe { rbx_t(self.ptr) } }
    pub fn set_t(&mut self, t: f64) { unsafe { rbx_set_t(self.ptr, t) } }
    pub fn dt(&self) -> f64 { unsafe { rbx_dt(self.ptr) } }
    #[allow(non_snake_case)]
    pub fn G(&self) -> f64 { unsafe { rbx_G(self.ptr) } }
    pub fn n(&self) -> usize { unsafe { rbx_n(self.ptr) } }
    pub fn particles(&self) -> &[Particle] {
        let n = self.n();
        if n == 0 { return &[]; }
        unsafe { std::slice::from_raw_parts(rbx_particles(self.ptr), n) }
    }
    pub fn particles_mut(&mut self) -> &mut [Particle] {
        let n = self.n();
        if n == 0 { return &mut []; }
        unsafe { std::slice::from_raw_parts_mut(rbx_particles(self.ptr), n) }
    }
    pub fn p(&self, k: usize) -> &Particle { &self.particles()[k] }
    pub fn pm(&mut self, k: usize) -> &mut Particle { &mut self.particles_mut()[k] }
    /// sim.add(m=, r=, x=, y=, z=, vx=, vy=, vz=)
    pub fn add(&mut self, m: f64, r: f64, x: [f64; 3], v: [f64; 3]) {
        unsafe { rbx_add(self.ptr, m, r, x[0], x[1], x[2], v[0], v[1], v[2]) }
        self.drain_messages();
    }
    /// sim.remove(index)
    pub fn remove(&mut self, k: usize) {
        unsafe { rbx_remove(self.ptr, k) };
        self.drain_messages();
    }
    /// sim.integrate(tmax) (exact_finish_time = 1); returns REBOUND's status code
    pub fn integrate(&mut self, tmax: f64) -> i32 {
        let s = unsafe { rbx_integrate(self.ptr, tmax) };
        self.drain_messages();
        s
    }
    pub fn move_to_com(&mut self) { unsafe { rbx_move_to_com(self.ptr) } }
    pub fn energy(&self) -> f64 { unsafe { rbx_energy(self.ptr) } }
    pub fn angular_momentum(&self) -> [f64; 3] {
        let mut o = [0.0; 3];
        unsafe { rbx_angular_momentum(self.ptr, o.as_mut_ptr()) };
        o
    }
    pub fn set_resolve(&mut self, f: Option<ResolveFn>) { unsafe { rbx_set_resolve(self.ptr, f) } }
    /// Messages REBOUND queued (save_messages = 1, as the Python package does); warnings/info are dropped like
    /// Python's warnings would be in the brain (no -W error), errors are returned.
    pub fn drain_messages(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        let mut buf = vec![0 as c_char; 1024];
        while unsafe { rbx_pop_message(self.ptr, buf.as_mut_ptr()) } != 0 {
            let s = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned();
            out.push(s);
        }
        out
    }
    /// pickle: Simulation.__reduce__ bytes
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b: *mut c_char = std::ptr::null_mut();
        let mut n: usize = 0;
        unsafe {
            rbx_to_bytes(self.ptr, &mut b, &mut n);
            let v = std::slice::from_raw_parts(b as *const u8, n).to_vec();
            rbx_free_buf(b);
            v
        }
    }
    /// unpickle: Simulation(bytes) (function pointers reset: set_resolve again, like sim.py load_world does)
    pub fn from_bytes(data: &[u8]) -> Result<Sim, String> {
        let mut v = data.to_vec();
        let mut w: c_int = 0;
        let ptr = unsafe { rbx_from_bytes(v.as_mut_ptr() as *mut c_char, v.len(), &mut w) };
        if ptr.is_null() { return Err(format!("REBOUND could not read the simulation (warnings {w:#x})")); }
        let mut s = Sim { ptr };
        s.drain_messages();
        Ok(s)
    }
    /// sim.copy()
    pub fn copy(&self) -> Sim { Sim::from_bytes(&self.to_bytes()).expect("copy") }
}
impl Drop for Sim {
    fn drop(&mut self) { unsafe { rbx_free(self.ptr) } }
}
