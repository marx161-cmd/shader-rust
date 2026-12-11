//! REBOUND access the way sim.py writes it (w["sim"].t, .N, .particles[k], add, remove, integrate, energy).
use crate::rb::Rb;
use crate::value::{V, V3};

impl Rb {
    /// w["sim"].t
    pub fn sim_t(&self, w: &V) -> f64 { w.gk("sim").sim_rc().borrow().t() }
    /// w["sim"].N
    pub fn sim_n(&self, w: &V) -> usize { w.gk("sim").sim_rc().borrow().n() }
    /// w["sim"].G
    pub fn sim_g(&self, w: &V) -> f64 { w.gk("sim").sim_rc().borrow().G() }
    /// w["sim"].particles[k] (a live view)
    pub fn part(&self, w: &V, k: usize) -> V { w.gk("sim").particle(k) }
    /// sim.add(m=, r=, x=, y=, z=, vx=, vy=, vz=)
    pub fn sim_add(&self, w: &V, m: f64, r: f64, x: V3, v: V3) { w.gk("sim").sim_rc().borrow_mut().add(m, r, x, v) }
    /// sim.remove(k)
    pub fn sim_remove(&self, w: &V, k: usize) { w.gk("sim").sim_rc().borrow_mut().remove(k) }
    /// sim.energy()
    pub fn sim_energy(&self, w: &V) -> f64 { w.gk("sim").sim_rc().borrow().energy() }
    /// sim.angular_momentum()
    pub fn sim_ang_mom(&self, w: &V) -> V3 { w.gk("sim").sim_rc().borrow().angular_momentum() }
    /// sim.move_to_com()
    pub fn sim_move_to_com(&self, w: &V) { w.gk("sim").sim_rc().borrow_mut().move_to_com() }
    /// w["ids"].index(nm)
    pub fn id_index(&self, w: &V, nm: &V) -> usize { w.gk("ids").index_of(nm) }
}
