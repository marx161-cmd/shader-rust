//! gravskin.py -- skin 6 "gravity": the masses + slot names the image pass needs.
#![allow(unused_imports, unused_variables, unused_mut, unreachable_code)]
use crate::rb::{Api, Rb};
use crate::value::{V, V3};
use crate::consts::*;
use crate::np;
use crate::pyfmt;
use crate::{dict, list, tup};

impl Rb {
    /// `def render_uniforms(api, B):`  (reference line 19)
    /// B = sim.bodies(w): [(name, xyz, radius, mass, heat, index)], the star first, then the moons (slots 0..3 =
    /// B[1:5], the same order as u_m0..u_m3). G = 1, so mass = GM. Cheap: three uniforms.
    pub fn gravskin_render_uniforms(&mut self, api: &mut dyn Api, B: &V) -> V {
        let star_gm = if B.truthy() { B.at(0).at(3).f() } else { 0.0 };
        let mut gm = [0.0f64; 4];
        let mut ids = [-1.0f64; 4];
        let name_id = GS__NAME_ID();
        for (j, b) in B.slice(Some(1), Some(5)).iter_vec().iter().enumerate() {
            gm[j] = b.at(3).f();
            ids[j] = name_id.get_or(b.at(0), 3.0).f();
        }
        api.render_uniform("u_gStarGM", &V::F(star_gm));
        api.render_uniform("u_gGM", &tup![gm[0], gm[1], gm[2], gm[3]]);
        api.render_uniform("u_gId", &tup![ids[0], ids[1], ids[2], ids[3]]);
        V::None
    }
}
