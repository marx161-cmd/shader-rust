//! The ship as the pad flies it: sim.py player_step (mode "off") line for line in plain f64, + the vector helpers.
use ringbox_core::consts as C;

pub type V3 = [f64; 3];

#[inline] pub fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
#[inline] pub fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
#[inline] pub fn sc(a: V3, s: f64) -> V3 { [a[0] * s, a[1] * s, a[2] * s] }
#[inline] pub fn dot(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
#[inline] pub fn cross(a: V3, b: V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
#[inline] pub fn norm(a: V3) -> f64 { dot(a, a).sqrt() }
#[inline] pub fn unit(a: V3) -> V3 { let n = norm(a); if n > 1e-12 { sc(a, 1.0 / n) } else { [0.0, 0.0, 0.0] } }
#[inline] pub fn axpy(y: V3, a: f64, x: V3) -> V3 { [y[0] + a * x[0], y[1] + a * x[1], y[2] + a * x[2]] }
/// angle between two directions (rad)
pub fn angle(a: V3, b: V3) -> f64 { norm(cross(a, b)).atan2(dot(a, b)) }

/// sim.py _rot (Rodrigues, right-handed)
pub fn rot(v: V3, axis: V3, ang: f64) -> V3 {
    let (c, s) = (ang.cos(), ang.sin());
    add(add(sc(v, c), sc(cross(axis, v), s)), sc(axis, dot(axis, v) * (1.0 - c)))
}

/// planning grid: 1/60 s real time steps over the horizon
pub const DT: f64 = 1.0 / 60.0;
pub const H_S: f64 = 6.0;
pub const N: usize = 360;

pub const A: f64 = C::PLAYER_A;
pub const A_VERT: f64 = C::PLAYER_A_VERT;
pub const BOOST_X: f64 = 3.0;          // C::PLAYER_BOOST[0]
pub const BOOST_S: f64 = 1.2;          // [1]
pub const BOOST_COOL: f64 = 3.0;       // [2]
pub const ROT_ACC: f64 = C::PLAYER_ROT_ACC;
pub const ROT_MAX: f64 = C::PLAYER_ROT_MAX;
pub const XB_DZ: f64 = C::XB_DZ;
pub const SHIP_R: f64 = C::SHIP_R;

/// the virtual pad: the keys sim.py's player_step reads from inputs["xb"] (ls, rs, rt, lt, btn lb / rb)
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pad {
    pub ls: [f64; 2],
    pub rs: [f64; 2],
    pub rt: f64,
    pub lt: f64,
    pub lb: bool,
    pub rb: bool,
}

#[inline] fn xbdz(v: f64) -> f64 { if v.abs() < XB_DZ { 0.0 } else { v } }

/// shipP's flight state (times = the sim's itime, real s)
#[derive(Clone, Debug)]
pub struct Ship {
    pub x: V3,
    pub v: V3,
    pub fw: V3,
    pub rt: V3,
    pub up: V3,
    pub om: V3,
    pub boost_t: f64,
    pub boost_until: f64,
    pub now: f64,
}

/// one frame of player_step (mode off) + the gravity kick: returns the thrust acceleration applied (sim units / su^2).
/// dt = real s, h = sim units, g = gravity at the ship (sim units / su^2).
#[allow(unused_assignments)]   // the last `up` rotation is overwritten by cross(rt, fw): sim.py does exactly that
pub fn pad_step(s: &mut Ship, p: &Pad, dt: f64, h: f64, g: V3) -> V3 {
    let acc = [xbdz(p.ls[1]) * ROT_ACC, -xbdz(p.rs[0]) * ROT_ACC, xbdz(p.ls[0]) * ROT_ACC];
    let mut om = [0.0; 3];
    for k in 0..3 {
        om[k] = (s.om[k] + acc[k] * dt).clamp(-ROT_MAX, ROT_MAX);
    }
    s.om = om;
    let (mut fw, mut rt, mut up) = (s.fw, s.rt, s.up);
    if om[0] != 0.0 { let a = om[0] * dt; fw = rot(fw, rt, a); up = rot(up, rt, a); }
    if om[1] != 0.0 { let a = om[1] * dt; fw = rot(fw, up, a); rt = rot(rt, up, a); }
    if om[2] != 0.0 { let a = om[2] * dt; rt = rot(rt, fw, a); up = rot(up, fw, a); }
    fw = sc(fw, 1.0 / norm(fw).max(1e-9));
    rt = sub(rt, sc(fw, dot(rt, fw)));
    rt = sc(rt, 1.0 / norm(rt).max(1e-9));
    up = cross(rt, fw);
    s.fw = fw; s.rt = rt; s.up = up;
    if p.lb && s.now - s.boost_t > BOOST_COOL {
        s.boost_t = s.now;
        s.boost_until = s.now + BOOST_S;
    }
    let boost = s.now < s.boost_until;
    let mut thr = p.rt - p.lt;
    if boost {
        thr = thr.max(1.0) * BOOST_X;
    }
    let vert = -xbdz(p.rs[1]);
    let a = add(sc(fw, thr * A), sc(up, vert * A_VERT));
    s.v = axpy(s.v, h, a);
    s.v = axpy(s.v, h, g);
    s.x = axpy(s.x, h, s.v);
    s.now += dt;
    a
}

/// the thrust acceleration pad p gives ship s (pad_step's, without moving anything): the COMBO's delta-v account
pub fn pad_thrust(s: &Ship, p: &Pad) -> V3 {
    let boost = s.now < s.boost_until || (p.lb && s.now - s.boost_t > BOOST_COOL);
    let mut thr = p.rt - p.lt;
    if boost { thr = thr.max(1.0) * BOOST_X; }
    let vert = -xbdz(p.rs[1]);
    add(sc(s.fw, thr * A), sc(s.up, vert * A_VERT))
}

// ---------------------------------------------------------------------------------------------------- the TRACKER
/// position / velocity gains in sim time (natural frequency 4 / su, damping 0.8)
pub const KP: f64 = 16.0;
pub const KD: f64 = 6.4;
/// 2026-11-21 CALM NOSE (user: "flying like a blackout drunk dude"): the nose turns with at most NOSE_ACC rad/s^2 (the
/// pad allows 2 per axis) and NOSE_RATE rad/s (allows 4); it brakes on NOSE_BRAKE so it stops on target without
/// overshoot. The stick never asks for more than NOSE_ACC (a bang-bang 2 rad/s^2 was the whip).
pub const NOSE_ACC: f64 = 0.5;
pub const NOSE_BRAKE: f64 = 0.3;
pub const NOSE_RATE: f64 = 1.0;
const NOSE_K: f64 = 2.0;
/// the rate loop's time constant: the stick asks for (want - have) / NOSE_TAU, so the turn eases in and out
const NOSE_TAU: f64 = 0.25;                 // rad/s of turn rate per rad of error (before the braking curve)
/// roll: the horizon stays level (up toward world +z) unless the sideways thrust demand needs the vertical thrusters
const ROLL_THRUST_LO: f64 = 0.4;
const ROLL_THRUST_HI: f64 = 0.9;
/// roll is what a viewer feels most: slower than the nose
const ROLL_RATE: f64 = 0.5;
/// 2026-11-21 NOSE FIX (user: "he should look to where stuff is interesting"; on the phone the nose stayed fixed while he
/// lapped the sun): the nose FOLLOWS a smoothly moving aim (the sun sweeping round a tight periapsis, up to ~2 rad/s)
/// by feed-forward of the aim schedule's own turn rate + turn acceleration; the error loop keeps the v6 calm limits
/// (NOSE_RATE / NOSE_ACC / NOSE_BRAKE) on top. A smooth schedule = a smooth turn: no jitter, just no lag. Caps: the
/// total turn rate NOSE_RATE_FF (pad: 4), the extra stick for the schedule's acceleration NOSE_ACC_FF (pad: 2).
pub const NOSE_RATE_FF: f64 = 3.0;
pub const NOSE_ACC_FF: f64 = 1.5;
/// an aim almost straight behind (error > NOSE_BEHIND rad): keep turning about the axis the nose already turns on --
/// the axis to an antipodal target flips sign frame to frame and the nose stalled there ("pointed one way" in a lap)
const NOSE_BEHIND: f64 = 2.5;

/// what the tracker aims the nose at
#[derive(Clone, Copy, Debug)]
pub enum Aim {
    /// along +/- the demanded thrust (the side nearer the nose)
    Thrust,
    /// look at this world point
    At(V3),
    /// look along this direction (the plan's blended nose schedule)
    Dir(V3),
}

fn rate_for(angle: f64) -> f64 {
    let a = angle.abs();
    (NOSE_K * a).min((2.0 * NOSE_BRAKE * a).sqrt()).min(NOSE_RATE).copysign(angle)
}

fn stick(need: f64) -> f64 { stick_lim(need, NOSE_ACC / ROT_ACC) }

fn stick_lim(need: f64, lim: f64) -> f64 {
    let lim = lim.min(1.0);
    let s = need.clamp(-lim, lim);
    if s.abs() < 0.5 * XB_DZ { 0.0 } else if s.abs() < XB_DZ { XB_DZ.copysign(s) } else { s }
}

fn trig(v: f64) -> f64 { v.clamp(0.0, 1.0) }

/// the plan -> pad law: thrust demand = feed-forward + PD on the reference; the nose turns CALMLY to the aim
/// (acceleration-limited, braked); roll keeps the horizon level, or (strong sideways demand) puts the vertical
/// thrusters onto it; RT/LT for the part along the nose, right stick y for the part along up.
pub fn track(s: &Ship, x_ref: V3, v_ref: V3, a_ff: V3, aim: Aim, dt: f64) -> Pad {
    track_ff(s, x_ref, v_ref, a_ff, aim, [0.0; 3], [0.0; 3], dt)
}

/// the aim schedule's turn rate (world rad/s) and turn acceleration (world rad/s^2) at step i of a per-step aim list
pub fn aim_rates(aim: &[V3], i: usize) -> (V3, V3) {
    let n = aim.len();
    if n < 2 { return ([0.0; 3], [0.0; 3]); }
    let w = |j: usize| { let j = j.min(n - 2); sc(cross(unit(aim[j]), unit(aim[j + 1])), 1.0 / DT) };
    let (w0, w1) = (w(i), w(i + 1));
    (w0, sc(sub(w1, w0), 1.0 / DT))
}

/// track + the aim's own turn (w_ff rad/s, al_ff rad/s^2, world frame): the nose turns WITH a moving aim instead of
/// chasing it
pub fn track_ff(s: &Ship, x_ref: V3, v_ref: V3, a_ff: V3, aim: Aim, w_ff: V3, al_ff: V3, dt: f64) -> Pad {
    let a_cmd = add(a_ff, add(sc(sub(x_ref, s.x), KP), sc(sub(v_ref, s.v), KD)));
    let an = norm(a_cmd);
    let target = match aim {
        Aim::At(p) => { let d = unit(sub(p, s.x)); if norm(d) > 0.5 { d } else { s.fw } }
        Aim::Dir(d) => { let d = unit(d); if norm(d) > 0.5 { d } else { s.fw } }
        Aim::Thrust => {
            if an > 0.15 { let u = sc(a_cmd, 1.0 / an); if dot(u, s.fw) >= 0.0 { u } else { sc(u, -1.0) } } else { s.fw }
        }
    };
    let ax = cross(s.fw, target);
    let sn = norm(ax);
    let th = sn.atan2(dot(s.fw, target));
    let mut axis = if sn > 1e-9 { sc(ax, 1.0 / sn) } else if dot(s.fw, target) < 0.0 { s.up } else { [0.0; 3] };
    if th > NOSE_BEHIND {
        let cur = add(sc(s.rt, s.om[0]), sc(s.up, s.om[1]));          // the turn the nose is on now (no roll)
        if norm(cur) > 0.05 { axis = unit(cur); }
    }
    // feed-forward: the aim's turn without its roll part (about the nose), + the calm error loop
    let wf = sub(w_ff, sc(s.fw, dot(w_ff, s.fw)));
    let mut w = add(wf, sc(axis, rate_for(th)));
    if norm(w) > NOSE_RATE_FF { w = sc(w, NOSE_RATE_FF / norm(w)); }
    let af = sub(al_ff, sc(s.fw, dot(al_ff, s.fw)));
    let afn = norm(af);
    let af = if afn > NOSE_ACC_FF { sc(af, NOSE_ACC_FF / afn) } else { af };
    // roll target: the level horizon, blended toward +/- the sideways thrust demand when it is large
    let ap = sub(a_cmd, sc(s.fw, dot(a_cmd, s.fw)));
    let apn = norm(ap);
    let z = [0.0, 0.0, 1.0];
    let mut lev = sub(z, sc(s.fw, dot(z, s.fw)));
    if norm(lev) < 1e-3 { lev = s.up; }
    let lev = unit(lev);
    let k = ((apn - ROLL_THRUST_LO) / (ROLL_THRUST_HI - ROLL_THRUST_LO)).clamp(0.0, 1.0);
    let k = k * k * (3.0 - 2.0 * k);
    let thr_up = if apn > 1e-6 { let u = sc(ap, 1.0 / apn); if dot(u, s.up) >= 0.0 { u } else { sc(u, -1.0) } } else { lev };
    let want_up = unit(add(sc(lev, 1.0 - k), sc(thr_up, k)));
    let phi = dot(want_up, s.rt).atan2(dot(want_up, s.up));
    let wr = rate_for(phi).clamp(-ROLL_RATE, ROLL_RATE);
    let want = [dot(w, s.rt), dot(w, s.up), dot(w, s.fw) + wr];
    let tau = NOSE_TAU.max(dt);
    let need = [(want[0] - s.om[0]) / (ROT_ACC * tau) + dot(af, s.rt) / ROT_ACC,
                (want[1] - s.om[1]) / (ROT_ACC * tau) + dot(af, s.up) / ROT_ACC,
                (want[2] - s.om[2]) / (ROT_ACC * tau)];
    let lim = (NOSE_ACC + norm(af)) / ROT_ACC;
    let (sp, sy, sr) = (stick_lim(need[0], lim), stick_lim(need[1], lim), stick(need[2]));
    let along = dot(a_cmd, s.fw) / A;
    let vert = dot(a_cmd, s.up) / A_VERT;
    let boost_ok = s.now - s.boost_t > BOOST_COOL && s.now >= s.boost_until;
    let lb = boost_ok && along > 1.7 && dot(unit(a_cmd), s.fw) > 0.95;
    let v = (-vert).clamp(-1.0, 1.0);
    let rs1 = if v.abs() < XB_DZ { 0.0 } else { v };
    Pad { ls: [sr, sp], rs: [-sy, rs1], rt: trig(along), lt: trig(-along), lb, rb: false }
}
