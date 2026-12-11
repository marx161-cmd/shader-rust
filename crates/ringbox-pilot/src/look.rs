//! 2026-11-21 TWO JOBS (user's design, AUTOPILOT_TODO "NOSE INTEREST RANKING"): shipP has two jobs that work together
//! -- FLY amazing manoeuvres AND LOOK at cool stuff -- combined MULTIPLICATIVELY:
//!   plan score = (fly rewards) x LOOK FACTOR - (fly costs)
//! The look factor is LOOK_LO (0.5, looking at nothing) .. LOOK_HI (2, perfectly framed on top-ranked action), the mean
//! over the planned flight of LO + (HI - LO) x best, best = max over the look TARGETS of value x framing x watch fatigue.
//! Interest ranking (value, highest first):
//!   1. the farming TEAM AT WORK whenever it is not racing (its ships, the laser beams' hit points, nukes in flight, the
//!      moon it works on) -- VAL_TEAM
//!   2. HORSESHOE SWAPS (the pair A / B inside its swap window, PAIR_GATE_DEG, the sim's pass gate) and RESONANCE
//!      ALIGNMENTS (the star + two moons in one row) -- both predicted along the window from the bodies' tracks
//!   3. everything else: each moon, the ring -- VAL_MOON / VAL_RING
//!   4. the SUN: never a look target (sun passes stay fly events: see events.rs star_pass_needs_look). SUN_GLARE
//!      (default 0 = off) would also mark a view with the sun at its centre down; tested 2026-11-22 at 0.7: it killed
//!      the moon-in-front-of-the-sun transits (fly events, star-backed pairs 83 -> 33 landed) -- the nose is on the
//!      moon there, not on the sun
//! FRAMING = near the view centre (Gaussian in the angle off the nose, FRAME_SIG) x close enough to matter (apparent
//! radius rho, rho^2 / (rho^2 + FRAME_RHO0^2)); a two-body target (swap, alignment) = the mean of both members (both in
//! view), the team = its best-framed member. Predicted events count from LOOK_LEAD_S before their start to their end.
//! WATCHING FATIGUE: per target identity W (s) grows while the nose is on it (x its centre term x min(1, 2 x its size
//! term): a distant glance at a tiny target does not tire it), falls at
//! (WATCH_FULL - WATCH_ONSET) / WATCH_RECOVER per s elsewhere; its value sinks from its rank value to NEUTRAL (the value
//! that gives factor 1, never below) between WATCH_ONSET and WATCH_FULL s. The executor keeps W across replans.
use crate::model::*;
use crate::predict::Track;
use crate::snap::Snap;
use ringbox_core::consts as C;

pub const LOOK_LO: f64 = 0.5;
pub const LOOK_HI: f64 = 2.0;
/// the value that gives look factor 1 (a fully watched target sinks to this, never below)
pub const V_NEUTRAL: f64 = (1.0 - LOOK_LO) / (LOOK_HI - LOOK_LO);
pub const VAL_TEAM: f64 = 1.0;
pub const VAL_SWAP: f64 = 0.8;
pub const VAL_ALIGN: f64 = 0.8;
pub const VAL_MOON: f64 = 0.45;
pub const VAL_RING: f64 = 0.35;
/// framing: Gaussian width (rad) of the angle off the nose; apparent radius (rad) at which "close enough" is half
pub const FRAME_SIG: f64 = 0.4;
pub const FRAME_RHO0: f64 = 0.035;
/// a predicted event counts from this long before its start
pub const LOOK_LEAD_S: f64 = 1.0;
pub const WATCH_ONSET_S: f64 = 20.0;
pub const WATCH_FULL_S: f64 = 30.0;
pub const WATCH_RECOVER_S: f64 = 15.0;
/// effective radii (su) of the team's small action: a ship (hull + its laser glow / plume), a beam's hit, a nuke
pub const TEAM_SHIP_R: f64 = 0.05;
pub const TEAM_BEAM_R: f64 = 0.04;
pub const TEAM_NUKE_R: f64 = 0.04;
/// a nuke's blast stays a target this long after its predicted detonation
pub const NUKE_FLASH_S: f64 = 1.0;
/// a team ship this close (su) to its moon flies WITH it over the window (station keeping); farther = ballistic
pub const TEAM_HOLD_D: f64 = 1.0;
/// resonance alignment: two moons and the star within this of one line (deg)
pub const ALIGN_DEG: f64 = 6.0;
/// the ring as a target: the nose ray meets the ring plane inside the band, closer than RING_LOOK_MAX; "close" = D0
pub const RING_LOOK_D0: f64 = 0.8;
pub const RING_LOOK_MAX: f64 = 4.0;
/// the sun at the view centre: the view's value x (1 - SUN_GLARE x exp(-angle^2 / SUN_GLARE_SIG^2)); 0 = off
pub const SUN_GLARE: f64 = 0.0;
pub const SUN_GLARE_SIG: f64 = 0.15;
/// the look factor is sampled every STRIDE steps (the nose turns slowly)
pub const STRIDE: usize = 3;

/// RINGBOX_PILOT_LOOK=0: the look job OFF = the fatigue + nose build f371d65 exactly (score = fly score, the nose pull
/// over every body by apparent size, the sun included, sun passes need the cone); the executor still MEASURES the look
/// (Stats "look") -- the headless before / after readout
/// RINGBOX_PILOT_LOOK_BEAM=0: the beam's guesses without the look estimate (diagnosis)
pub fn look_beam_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("RINGBOX_PILOT_LOOK_BEAM").map(|v| v.trim() != "0").unwrap_or(true))
}

pub fn look_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("RINGBOX_PILOT_LOOK").map(|v| v.trim() != "0").unwrap_or(true))
}

/// the interest rank of a target (1 = top)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rank { Team = 1, Event = 2, Rest = 3 }

#[derive(Clone, Debug)]
pub enum Pos {
    /// a body of the track
    Body(usize),
    /// own positions per step (0..=n)
    Own(Vec<V3>),
}

#[derive(Clone, Debug)]
pub struct Member { pub r: f64, pub pos: Pos }

#[derive(Clone, Debug)]
pub struct Tgt {
    /// the watching-fatigue identity ("team", "swap", "align:A-C", a moon's name, "ring")
    pub id: String,
    pub rank: Rank,
    pub val: f64,
    /// true = every member must be framed (mean), false = the best-framed member
    pub all: bool,
    pub ring: bool,
    pub mem: Vec<Member>,
    /// active per step (0..=n); empty = always
    pub on: Vec<bool>,
    /// watch time at the window's start (s)
    pub w0: f64,
}

pub struct Look {
    pub tg: Vec<Tgt>,
    pub n: usize,
}

#[inline] fn smooth(a: f64, b: f64, x: f64) -> f64 { let t = ((x - a) / (b - a)).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) }
/// the watching fatigue's share of the rank bonus left (1 fresh .. 0 fully watched)
#[inline] pub fn watch_g(w: f64) -> f64 { 1.0 - smooth(WATCH_ONSET_S, WATCH_FULL_S, w) }
/// a target's value after w s of watching: from its rank value down to NEUTRAL (never below; a value under NEUTRAL stays)
#[inline] pub fn watched_val(val: f64, w: f64) -> f64 { let lo = val.min(V_NEUTRAL); lo + (val - lo) * watch_g(w) }
/// one step of the watch memory: c = how centred the target is (0..1), dt s
#[inline] pub fn watch_step(w: f64, c: f64, dt: f64) -> f64 {
    let rec = (WATCH_FULL_S - WATCH_ONSET_S) / WATCH_RECOVER_S;
    (w + dt * (c - (1.0 - c) * rec)).clamp(0.0, WATCH_FULL_S)
}

impl Tgt {
    #[inline] pub fn on_at(&self, i: usize) -> bool { self.on.is_empty() || self.on[i.min(self.on.len() - 1)] }
    #[inline] fn p(&self, m: &Member, tr: &Track, i: usize) -> V3 {
        match &m.pos { Pos::Body(k) => tr.p(i, *k), Pos::Own(v) => v[i.min(v.len() - 1)] }
    }
}

/// centre term (0..1) of a point p seen from x along the nose fw
#[inline] fn centre(x: V3, fw: V3, p: V3) -> (f64, f64) {
    let d = sub(p, x);
    let dn = norm(d).max(1e-9);
    let c = dot(fw, d) / dn;
    ((-2.0 * (1.0 - c) / (FRAME_SIG * FRAME_SIG)).exp(), dn)
}
#[inline] fn size(r: f64, dn: f64) -> f64 { let rho = r / dn.max(r); rho * rho / (rho * rho + FRAME_RHO0 * FRAME_RHO0) }

/// the ring framing: the nose ray meets the ring plane (z of the star) inside the band, near enough -> (q, watch credit)
fn ring_q(x: V3, fw: V3, st: V3) -> (f64, f64) {
    let rz = x[2] - st[2];
    if fw[2].abs() < 1e-6 || fw[2] * rz >= 0.0 { return (0.0, 0.0); }
    let t = -rz / fw[2];
    if t > RING_LOOK_MAX { return (0.0, 0.0); }
    let p = axpy(x, t, fw);
    let r = (p[0] - st[0]).hypot(p[1] - st[1]);
    let band = smooth(C::R_IN - 0.05, C::R_IN + 0.05, r) * (1.0 - smooth(C::R_OUT - 0.05, C::R_OUT + 0.05, r));
    let z = 1.0 / (1.0 + t / RING_LOOK_D0);
    (band * z, band * (2.0 * z).min(1.0))
}

/// framing of target tg at step i from x along fw -> (framing q 0..1, watch credit 0..1 = centre x min(1, 2 size))
pub fn frame(tg: &Tgt, tr: &Track, i: usize, x: V3, fw: V3) -> (f64, f64) {
    if tg.ring { return ring_q(x, fw, tr.p(i, tr.star)); }
    let (mut qs, mut cs, mut qb, mut cb) = (0.0, 0.0, 0.0f64, 0.0f64);
    for m in &tg.mem {
        let (c, dn) = centre(x, fw, tg.p(m, tr, i));
        let z = size(m.r, dn);
        let (q, w) = (c * z, c * (2.0 * z).min(1.0));
        qs += q; cs += w;
        if q > qb { qb = q; cb = w; }
    }
    let k = tg.mem.len().max(1) as f64;
    if tg.all { (qs / k, cs / k) } else { (qb, cb) }
}

/// the angle-free "how interesting from here" of a target at step i (value x apparent size; the nose pull) + its
/// direction from x
fn pull_one(tg: &Tgt, tr: &Track, i: usize, x: V3) -> (f64, V3) {
    let mut d = [0.0; 3];
    let mut s = 0.0;
    for m in &tg.mem {
        let to = sub(tg.p(m, tr, i), x);
        let dn = norm(to).max(1e-9);
        let z = size(m.r, dn);
        s += z;
        d = axpy(d, z.max(1e-6), sc(to, 1.0 / dn));
    }
    let k = tg.mem.len().max(1) as f64;
    (watched_val(tg.val, tg.w0) * if tg.all { s / k } else { s }, unit(d))
}

/// the nose's interest pull at step i from x: the targets' directions weighted (value x size / max)^4 -- the SUN is no
/// target (0 vector when there is nothing)
pub fn pull(lk: &Look, tr: &Track, i: usize, x: V3) -> V3 {
    let mut vs: [(f64, V3); 16] = [(0.0, [0.0; 3]); 16];
    let mut n = 0;
    let mut vmax: f64 = 1e-12;
    for tg in &lk.tg {
        if tg.ring || !tg.on_at(i) || n == vs.len() { continue; }
        let (v, d) = pull_one(tg, tr, i, x);
        vmax = vmax.max(v);
        vs[n] = (v, d);
        n += 1;
    }
    let mut q = [0.0; 3];
    for (v, d) in vs.iter().take(n) { q = axpy(q, (v / vmax).powi(4), *d); }
    unit(q)
}

/// the look along a flight (steps 0..=end): the mean factor + readouts
#[derive(Clone, Debug, Default)]
pub struct LookRes {
    /// the look factor (LOOK_LO .. LOOK_HI)
    pub l: f64,
    /// share of the sampled steps whose best target is rank 1 / rank 2 and framed >= 0.25 (in view, near enough)
    pub r1: f64,
    pub r2: f64,
}

/// the sun's glare on a view at step i from x along fw: 1 = none, 1 - SUN_GLARE = the sun dead centre
#[inline] pub fn glare(tr: &Track, i: usize, x: V3, fw: V3) -> f64 {
    if SUN_GLARE <= 0.0 { return 1.0; }
    let (c, _) = centre_sig(x, fw, tr.p(i, tr.star), SUN_GLARE_SIG);
    1.0 - SUN_GLARE * c
}

#[inline] fn centre_sig(x: V3, fw: V3, p: V3, sig: f64) -> (f64, f64) {
    let d = sub(p, x);
    let dn = norm(d).max(1e-9);
    ((-2.0 * (1.0 - dot(fw, d) / dn) / (sig * sig)).exp(), dn)
}

/// the look factor one would get at step i from x looking along fw (fresh-start watch values): the beam's estimate for
/// a waypoint
pub fn point_factor(lk: &Look, tr: &Track, i: usize, x: V3, fw: V3) -> f64 {
    let mut best: f64 = 0.0;
    for tg in &lk.tg {
        if !tg.on_at(i) { continue; }
        best = best.max(frame(tg, tr, i, x, fw).0 * watched_val(tg.val, tg.w0));
    }
    LOOK_LO + (LOOK_HI - LOOK_LO) * (best * glare(tr, i, x, fw)).min(1.0)
}

pub fn factor(lk: &Look, tr: &Track, xs: &[V3], fws: &[V3], end: usize) -> LookRes {
    let end = end.min(xs.len() - 1).min(fws.len() - 1).min(lk.n);
    let dt = STRIDE as f64 * DT;
    let mut w: [f64; 32] = [0.0; 32];
    for (k, tg) in lk.tg.iter().enumerate().take(32) { w[k] = tg.w0; }
    let (mut tot, mut n, mut n1, mut n2) = (0.0, 0usize, 0usize, 0usize);
    let mut i = 0;
    while i <= end {
        let (x, fw) = (xs[i], fws[i]);
        let (mut best, mut br) = (0.0f64, Rank::Rest);
        for (k, tg) in lk.tg.iter().enumerate().take(32) {
            if !tg.on_at(i) { w[k] = watch_step(w[k], 0.0, dt); continue; }
            let (q, c) = frame(tg, tr, i, x, fw);
            let v = q * watched_val(tg.val, w[k]);
            if v > best { best = v; br = if q >= 0.25 { tg.rank } else { Rank::Rest }; }
            w[k] = watch_step(w[k], c, dt);
        }
        tot += LOOK_LO + (LOOK_HI - LOOK_LO) * (best * glare(tr, i, x, fw)).min(1.0);
        if br == Rank::Team { n1 += 1; } else if br == Rank::Event { n2 += 1; }
        n += 1;
        i += STRIDE;
    }
    if n == 0 { return LookRes { l: 1.0, r1: 0.0, r2: 0.0 }; }
    LookRes { l: tot / n as f64, r1: n1 as f64 / n as f64, r2: n2 as f64 / n as f64 }
}

/// a body of the track by name
fn idx(tr: &Track, nm: &str) -> Option<usize> { tr.names.iter().position(|x| x == nm) }

/// a massless point coasting in the bodies' field from (x, v) over the track (pad_step's integrator)
fn coast(tr: &Track, x0: V3, v0: V3) -> Vec<V3> {
    let (mut x, mut v) = (x0, v0);
    let mut out = Vec::with_capacity(tr.n + 1);
    out.push(x);
    for i in 0..tr.n { v = axpy(v, tr.h, tr.grav(i, x)); x = axpy(x, tr.h, v); out.push(x); }
    out
}

/// a point riding with body k (held offset from it over the window)
fn ride(tr: &Track, k: usize, p0: V3) -> Vec<V3> {
    let off = sub(p0, tr.p(0, k));
    (0..=tr.n).map(|i| add(tr.p(i, k), off)).collect()
}

/// the moon nearest to p (not the star)
fn nearest_moon(tr: &Track, p: V3) -> Option<(usize, f64)> {
    (0..tr.nb).filter(|k| *k != tr.star).map(|k| (k, norm(sub(p, tr.p(0, k))) - tr.r[k]))
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
}

/// on-flags with the LOOK_LEAD_S lead: active at i when the event is on at any step in [i, i + lead]
fn lead(on: &[bool]) -> Vec<bool> {
    let l = (LOOK_LEAD_S / DT).round() as usize;
    let n = on.len();
    let mut out = vec![false; n];
    let mut next_on = usize::MAX;
    for i in (0..n).rev() {
        if on[i] { next_on = i; }
        out[i] = next_on != usize::MAX && next_on - i <= l;
    }
    out
}

/// the look targets for a window: the team (when at work), the swap, the alignments, the moons, the ring.
/// watch = the executor's memory (identity, s watched); missing = fresh
pub fn build(s: &Snap, tr: &Track, watch: &[(String, f64)]) -> Look {
    let n = tr.n;
    let w0 = |id: &str| watch.iter().find(|w| w.0 == id).map(|w| w.1).unwrap_or(0.0);
    let mut tg = vec![];
    // 1. the TEAM at work
    let team = &s.team;
    if team.at_work() {
        let mut mem = vec![];
        let worked = team.target.as_deref().and_then(|nm| idx(tr, nm)).filter(|k| *k != tr.star);
        if let Some(k) = worked { mem.push(Member { r: tr.r[k], pos: Pos::Body(k) }); }
        for sh in &team.ships {
            let anchor = worked.map(|k| (k, norm(sub(sh.x, tr.p(0, k))) - tr.r[k])).or_else(|| nearest_moon(tr, sh.x));
            let pos = match anchor { Some((k, d)) if d < TEAM_HOLD_D => ride(tr, k, sh.x), _ => coast(tr, sh.x, sh.v) };
            mem.push(Member { r: TEAM_SHIP_R, pos: Pos::Own(pos) });
            if let (true, Some(b)) = (sh.laser, sh.beam) {
                let pos = match nearest_moon(tr, b) { Some((k, d)) if d < 0.2 => ride(tr, k, b), _ => vec![b; n + 1] };
                mem.push(Member { r: TEAM_BEAM_R, pos: Pos::Own(pos) });
            }
        }
        for nk in &team.nukes {
            // ballistic to its fuse (FUSE above the target / its closest approach inside FUSE_NEAR / NUKE_LIFE), the
            // blast held NUKE_FLASH_S
            let path = coast(tr, nk.x, nk.v);
            let tk = idx(tr, &nk.target);
            let mut det = n;
            let mut prev = f64::INFINITY;
            for (i, p) in path.iter().enumerate() {
                if nk.age + i as f64 * tr.h > C::NUKE_LIFE { det = i; break; }
                if let Some(k) = tk {
                    let surf = norm(sub(*p, tr.p(i, k))) - tr.r[k];
                    if surf <= C::FUSE || (surf > prev && prev < C::FUSE_NEAR) { det = i; break; }
                    prev = surf;
                }
            }
            let flash = det + (NUKE_FLASH_S / DT).round() as usize;
            let pos: Vec<V3> = (0..=n).map(|i| path[i.min(det)]).collect();
            let mut on = vec![false; n + 1];
            for o in on.iter_mut().take(flash.min(n) + 1) { *o = true; }
            // a nuke member is only "on" while it flies / flashes: a separate target with the team's identity
            tg.push(Tgt { id: "team".into(), rank: Rank::Team, val: VAL_TEAM, all: false, ring: false,
                          mem: vec![Member { r: TEAM_NUKE_R, pos: Pos::Own(pos) }], on, w0: w0("team") });
        }
        if !mem.is_empty() {
            tg.push(Tgt { id: "team".into(), rank: Rank::Team, val: VAL_TEAM, all: false, ring: false, mem, on: vec![], w0: w0("team") });
        }
    }
    // 2a. the HORSESHOE SWAP: the pair inside its swap window (the sim's pass gate), from LOOK_LEAD_S before
    if let (Some(a), Some(b)) = (idx(tr, C::PAIR[0]), idx(tr, C::PAIR[1])) {
        let gate = C::PAIR_GATE_DEG.to_radians();
        let on: Vec<bool> = (0..=n).map(|i| {
            let st = tr.p(i, tr.star);
            angle(sub(tr.p(i, a), st), sub(tr.p(i, b), st)) < gate
        }).collect();
        if on.iter().any(|x| *x) {
            tg.push(Tgt { id: "swap".into(), rank: Rank::Event, val: VAL_SWAP, all: true, ring: false,
                          mem: vec![Member { r: tr.r[a], pos: Pos::Body(a) }, Member { r: tr.r[b], pos: Pos::Body(b) }],
                          on: lead(&on), w0: w0("swap") });
        }
    }
    // 2b. RESONANCE ALIGNMENTS: two moons and the star in one row (either side of the star)
    let tol = ALIGN_DEG.to_radians();
    let moons: Vec<usize> = (0..tr.nb).filter(|k| *k != tr.star).collect();
    for (ia, &a) in moons.iter().enumerate() {
        for &b in moons.iter().skip(ia + 1) {
            let on: Vec<bool> = (0..=n).map(|i| {
                let st = tr.p(i, tr.star);
                let th = angle(sub(tr.p(i, a), st), sub(tr.p(i, b), st));
                th.min(std::f64::consts::PI - th) < tol
            }).collect();
            if on.iter().any(|x| *x) {
                tg.push(Tgt { id: format!("align:{}-{}", tr.names[a], tr.names[b]), rank: Rank::Event, val: VAL_ALIGN, all: true,
                              ring: false, mem: vec![Member { r: tr.r[a], pos: Pos::Body(a) }, Member { r: tr.r[b], pos: Pos::Body(b) }],
                              on: lead(&on), w0: w0(&format!("align:{}-{}", tr.names[a], tr.names[b])) });
            }
        }
    }
    // 3. the moons and the ring (never the star)
    for &k in &moons {
        tg.push(Tgt { id: tr.names[k].clone(), rank: Rank::Rest, val: VAL_MOON, all: false, ring: false,
                      mem: vec![Member { r: tr.r[k], pos: Pos::Body(k) }], on: vec![], w0: w0(&tr.names[k]) });
    }
    tg.push(Tgt { id: "ring".into(), rank: Rank::Rest, val: VAL_RING, all: false, ring: true, mem: vec![], on: vec![], w0: w0("ring") });
    Look { tg, n }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watch_fatigue_shape() {
        // fresh: full value; 25 s watched: half way to neutral; 30 s: neutral, never below
        assert!((watched_val(1.0, 0.0) - 1.0).abs() < 1e-12);
        assert!((watched_val(1.0, 30.0) - V_NEUTRAL).abs() < 1e-12);
        assert!((watched_val(0.2, 30.0) - 0.2).abs() < 1e-12);
        let mid = watched_val(1.0, 25.0);
        assert!(mid > V_NEUTRAL && mid < 1.0);
        // watching 30 s straight: full; 15 s elsewhere: back at the onset (the bonus is back)
        let mut w = 0.0;
        for _ in 0..300 { w = watch_step(w, 1.0, 0.1); }
        assert!((w - WATCH_FULL_S).abs() < 1e-9);
        for _ in 0..150 { w = watch_step(w, 0.0, 0.1); }
        assert!((w - WATCH_ONSET_S).abs() < 1e-6, "{w}");
        assert!((watch_g(w) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn lead_window() {
        let mut on = vec![false; 200];
        for o in on.iter_mut().take(150).skip(100) { *o = true; }
        let l = lead(&on);
        assert!(!l[39] && l[40] && l[149] && !l[150]);
    }
}
