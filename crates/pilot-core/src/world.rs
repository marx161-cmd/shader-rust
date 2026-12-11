//! The world a pilot flies: what driver.py reads from its ephemeris module E.
use crate::pose::Q;
use crate::rails;

pub trait World: Send + Sync {
    /// float(E.CYCLE_TU) * float(E.TU_S)
    fn cycle_s(&self) -> f64;
    fn tu_s(&self) -> f64;
    fn cam_d_max(&self) -> f64;
    /// E.CAM_R_MAX when the world has it (and a HOLE): the camera ceiling around the hole at the origin.
    fn cam_r_max(&self) -> Option<f64>;
    fn hole(&self) -> usize;
    fn visible_bodies(&self) -> Vec<usize>;
    fn body_radius(&self, i: usize) -> f64;
    /// (x, y, z, radius) at world time t (tu).
    fn body_calc(&self, i: usize, t: f64) -> [f64; 4];
    fn home_quat(&self) -> Q;
}

/// the phone's orrery_ephemeris.py: a verbatim copy of the hole world's rails, without CAM_R_MAX.
pub struct OrreryWorld;

/// binary_hole_music_res.mp/bh_ephemeris.py: the same rails + CAM_R_MAX = 76 Rs (the pilot camera ceiling).
pub struct BhWorld;

macro_rules! rails_world {
    ($t:ty, $rmax:expr) => {
        impl World for $t {
            fn cycle_s(&self) -> f64 { rails::CYCLE_TU * rails::TU_S }
            fn tu_s(&self) -> f64 { rails::TU_S }
            fn cam_d_max(&self) -> f64 { rails::CAM_D_MAX }
            fn cam_r_max(&self) -> Option<f64> { $rmax }
            fn hole(&self) -> usize { rails::HOLE }
            fn visible_bodies(&self) -> Vec<usize> { rails::visible_bodies() }
            fn body_radius(&self, i: usize) -> f64 { rails::body_radius(i) }
            fn body_calc(&self, i: usize, t: f64) -> [f64; 4] { rails::body_calc(i, t) }
            fn home_quat(&self) -> Q { rails::home_quat() }
        }
    };
}

rails_world!(OrreryWorld, None);
rails_world!(BhWorld, Some(rails::CAM_R_MAX));
