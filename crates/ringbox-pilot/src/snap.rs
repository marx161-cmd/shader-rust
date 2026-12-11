//! The world as the pilot sees it, once per frame: the star + the moons (massive), shipP's flight state.
use crate::model::{Ship, V3};
use ringbox_core::consts as C;
use ringbox_core::{Rb, V};

#[derive(Clone, Debug)]
pub struct Body {
    pub name: String,
    pub star: bool,
    pub x: V3,
    pub v: V3,
    pub m: f64,
    pub r: f64,
}

pub type ShipSt = Ship;

/// a farming-team ship (ship0 / ship1, the HUD's A / B) as the pilot sees it
#[derive(Clone, Debug, Default)]
pub struct TeamShip {
    pub name: String,
    pub x: V3,
    pub v: V3,
    /// its laser fires this frame; beam = the point the beam hits (on the moon), None = no beam
    pub laser: bool,
    pub beam: Option<V3>,
}

/// a nuke in flight: position, velocity, the body it is aimed at, sim time since launch
#[derive(Clone, Debug, Default)]
pub struct Nuke {
    pub x: V3,
    pub v: V3,
    pub target: String,
    pub age: f64,
}

/// 2026-11-21 TWO JOBS (look interest rank 1 = the farming TEAM AT WORK whenever it is not racing): the team's job
/// state as the world holds it (read only; ringbox-core / sim.py logic unchanged)
#[derive(Clone, Debug, Default)]
pub struct Team {
    /// w["race"] set (lining up or racing): the team is NOT at work
    pub racing: bool,
    /// w["team"]["target"] (a moon being fixed / trimmed / fed / demolished / held for the star), alive
    pub target: Option<String>,
    /// w["team"]["mode"] ("fix", "feed", "demolish", "star", ...), "" = none
    pub mode: String,
    /// a ring feed / farming / star herding runs (w["feed"], w["farm"], w["herd"])
    pub feed: bool,
    pub farm: bool,
    pub herd: bool,
    pub ships: Vec<TeamShip>,
    pub nukes: Vec<Nuke>,
}

impl Team {
    /// the team is at work: not racing, and a job (a moon target, a feed / farm / herd), a laser firing or a nuke in flight
    pub fn at_work(&self) -> bool {
        !self.racing && (self.target.is_some() || self.feed || self.farm || self.herd || !self.nukes.is_empty()
                         || self.ships.iter().any(|s| s.laser))
    }
}

#[derive(Clone, Debug, Default)]
pub struct Snap {
    /// host monotonic clock (s): the time base of the hits and the plans
    pub t: f64,
    /// sim units per real second (SIM_RATE x SIM_SPEED)
    pub su_per_s: f64,
    /// star first, then the moons
    pub bodies: Vec<Body>,
    /// None = no shipP (wrecked, waiting for the rebuild) or no world
    pub ship: Option<Ship>,
    /// the MANUAL cockpit is on: the pilot is off, the user flies
    pub manual: bool,
    pub star_mode: i64,
    /// the farming team's job state (look interest rank 1)
    pub team: Team,
}

/// the snapshot from the Rust world (the phone brain; the desktop's RINGBOX_RUST=1 world via ringbox-py).
pub fn from_rb(rb: &mut Rb, t: f64) -> Snap {
    let su = C::SIM_RATE * rb.SIM_SPEED;
    let manual = rb.CAM_MODE == "cockpit";
    let w = rb.s.g("w");
    let mut out = Snap { t, su_per_s: su, bodies: vec![], ship: None, manual, star_mode: 0, team: Team::default() };
    if !w.truthy() || w.g("sim").is_none() {
        return out;
    }
    out.star_mode = w.get_or("star_mode", 0).i();
    for b in rb.bodies(&w).iter_vec() {
        let k = b.at(5).i() as usize;
        let p = rb.part(&w, k);
        let nm = b.at(0).pystr();
        out.bodies.push(Body { star: nm == "star", name: nm, x: b.at(1).v3(), v: p.vxyz(), m: b.at(3).f(), r: b.at(2).f() });
    }
    out.team = team_rb(rb, &w);
    if w.gk("ids").contains_str(C::PLAYER) {
        let p = rb._pp(&w, &V::s(C::PLAYER));
        let pl = rb._PLAYER.clone();
        out.ship = Some(Ship {
            x: p.xyz(), v: p.vxyz(), fw: pl.gk("fw").v3(), rt: pl.gk("rt").v3(), up: pl.gk("up").v3(), om: pl.gk("om").v3(),
            boost_t: pl.gk("boost_t").f(), boost_until: pl.gk("boost_until").f(), now: rb.s.get_or("itime", 0.0).f(),
        });
    }
    out
}

/// the farming team's job state from the Rust world (= autopilot.py snap_py's "team" for the Python world)
fn team_rb(rb: &mut Rb, w: &V) -> Team {
    let ids = w.gk("ids");
    let tm = w.g("team");
    let tgt = tm.og("target");
    let mut t = Team {
        racing: w.g("race").truthy(),
        target: if tgt.is_some() && ids.contains(&tgt) { Some(tgt.pystr()) } else { None },
        mode: { let m = tm.og("mode"); if m.is_some() { m.pystr() } else { String::new() } },
        feed: w.g("feed").truthy(), farm: w.g("farm").truthy(), herd: w.g("herd").truthy(),
        ships: vec![], nukes: vec![],
    };
    let ships = w.g("ships");
    for sn in C::SHIPS {
        if !ids.contains_str(sn) { continue; }
        let p = rb._pp(w, &V::s(sn));
        let sh = ships.og(*sn);
        let bm = sh.og("beam");
        t.ships.push(TeamShip { name: sn.to_string(), x: p.xyz(), v: p.vxyz(), laser: sh.og("laser").truthy(),
                                beam: if bm.is_some() { Some(bm.v3()) } else { None } });
    }
    let nukes = w.g("nukes");
    if nukes.truthy() {
        let now = rb.sim_t(w);
        for (nm, nk) in nukes.items() {
            if !ids.contains(&nm) { continue; }
            let p = rb._pp(w, &nm);
            t.nukes.push(Nuke { x: p.xyz(), v: p.vxyz(), target: nk.og("target").pystr(), age: now - nk.get_or("t0", now).f() });
        }
    }
    t
}

/// the virtual pad as sim.py's inputs["xb_auto"] (the Xbox pad's keys)
pub fn pad_v(p: &crate::Pad) -> V {
    let btn = V::new_dict();
    btn.set("lb", V::I(p.lb as i64));
    btn.set("rb", V::I(p.rb as i64));
    let d = V::new_dict();
    d.set("ls", V::list(vec![V::F(p.ls[0]), V::F(p.ls[1])]));
    d.set("rs", V::list(vec![V::F(p.rs[0]), V::F(p.rs[1])]));
    d.set("rt", V::F(p.rt));
    d.set("lt", V::F(p.lt));
    d.set("btn", btn);
    d
}
