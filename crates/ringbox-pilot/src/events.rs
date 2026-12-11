//! Events seen FROM THE SHIP along a flown trajectory (scope.md 2026-11-21 design) + PILOT's dumb reward.
//!   CLOSE  closest approach to a moon / the star (near-miss distance in the weight)
//!   RING   ring-plane crossing in the band; GAP = inside a moon's gap
//!   C1..C4 / MID  two bodies touching / overlapping as seen from the ship (PILOT's pair passes; the star included)
use crate::model::*;
use crate::predict::Track;
use ringbox_core::consts as C;

pub const CONE: f64 = 28.0 * std::f64::consts::PI / 180.0;
pub const MIN_RHO: f64 = 1.0 * std::f64::consts::PI / 180.0;
pub const HIT_WIN: f64 = 0.020;
pub const WRECK_COST: f64 = 3.0;
/// 2026-11-21 the planner books contact closer than this (su, surface to ship) as the wreck: the predicted world drifts
/// from the real one by up to ~3e-2 in 0.5 s (examples/replay_label.rs), and a planned 7 mm graze of moon B wrecked shipP
/// headless once the nose looked at its targets (visible grazes score more often). A cost like the wreck, not a limit.
pub const WRECK_MARGIN: f64 = 0.02;
pub const FUEL_TIE: f64 = 1e-4;
/// 2026-11-21 TWO JOBS (user: "the SUN never" as a look target; "sun passes stay as fly-score events"): a CLOSE pass on
/// the STAR counts seen or not -- it is a trajectory event (the slingshot), like the fatigue's passes; the nose is free
/// to frame the action meanwhile. Moons still need the cockpit cone. RINGBOX_PILOT_SUN_SEEN=1 = the old rule (the star
/// in the cone too) -- with the look job that would drag the nose onto the sun for every sun pass.
pub fn star_pass_needs_look() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("RINGBOX_PILOT_SUN_SEEN").map(|v| v.trim() == "1").unwrap_or(false) || !crate::look::look_on())
}
const W_RING: f64 = 0.8;
const W_GAP: f64 = 1.2;
const STAR_BEHIND: f64 = 1.2;
const GAP_HILL: f64 = 3.0;
const GAP_CLEAR: f64 = 0.15;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind { Close, Ring, Gap, C1, C2, Mid, C3, C4 }

impl Kind {
    pub fn name(&self) -> &'static str {
        match self { Kind::Close => "close", Kind::Ring => "ring", Kind::Gap => "gap", Kind::C1 => "c1", Kind::C2 => "c2",
                     Kind::Mid => "mid", Kind::C3 => "c3", Kind::C4 => "c4" }
    }
    fn moment_w(&self) -> f64 {
        match self { Kind::C1 | Kind::C4 | Kind::Mid => 1.0, Kind::C2 | Kind::C3 => 0.6, _ => 0.0 }
    }
}

#[derive(Clone, Debug)]
pub struct Ev {
    /// s from the window start
    pub t: f64,
    pub kind: Kind,
    pub w: f64,
    /// body (CLOSE), front body (pairs), the gap's moon (GAP); usize::MAX = none
    pub a: usize,
    pub b: usize,
    /// CLOSE: surface distance (world units); pairs: separation angle at the moment (rad); ring: radius
    pub d: f64,
}

/// near-miss weight of a closest approach at surface distance d from a body of radius r (2 at contact, 1 at 0.5 r + 0.02)
pub fn close_w(d: f64, r: f64) -> f64 { (2.0 / (1.0 + d.max(0.0) / (0.5 * r + 0.02))).min(2.0) }
pub fn close_range(r: f64) -> f64 { 4.0 * r + 0.15 }

fn refine(a: f64, b: f64, c: f64) -> f64 {
    let den = a - 2.0 * b + c;
    if den.abs() < 1e-15 { 0.0 } else { (0.5 * (a - c) / den).clamp(-0.5, 0.5) }
}

/// the moons whose gap a ring crossing at step i, point p, radius r falls in
fn gap_of(tr: &Track, i: usize, p: V3, r: f64) -> Option<usize> {
    let st = tr.p(i, tr.star);
    for k in 0..tr.nb {
        if k == tr.star { continue; }
        let q = sub(tr.p(i, k), st);
        let rk = q[0].hypot(q[1]);
        if rk < C::R_IN || rk > C::R_OUT { continue; }
        let hill = (rk * (tr.m[k] / (3.0 * tr.m[tr.star].max(1e-9))).cbrt()).max(0.02);
        if (r - rk).abs() < GAP_HILL * hill && norm(sub(p, tr.p(i, k))) >= GAP_CLEAR {
            return Some(k);
        }
    }
    None
}

/// every event along xs (step i = time i DT) up to step `end` (a wreck ends the flight); fws = the nose per step.
pub fn events(tr: &Track, xs: &[V3], fws: &[V3], end: usize) -> Vec<Ev> {
    let mut out = vec![];
    let end = end.min(xs.len() - 1).min(tr.n);
    if end < 2 { return out; }
    // CLOSE
    let mut d = vec![0.0; end + 1];
    for k in 0..tr.nb {
        let r = tr.r[k];
        for i in 0..=end { d[i] = norm(sub(xs[i], tr.p(i, k))) - r; }
        for i in 1..end {
            if d[i] <= d[i - 1] && d[i] < d[i + 1] && d[i] < close_range(r) {
                let to = sub(tr.p(i, k), xs[i]);
                let rho = (r / norm(to).max(r)).min(1.0).asin();
                if (k != tr.star || star_pass_needs_look()) && angle(fws[i], to) > CONE + rho { continue; }
                let f = refine(d[i - 1], d[i], d[i + 1]);
                out.push(Ev { t: (i as f64 + f) * DT, kind: Kind::Close, w: close_w(d[i], r), a: k, b: usize::MAX, d: d[i] });
            }
        }
    }
    // RING plane crossings
    for i in 0..end {
        let (z0, z1) = (xs[i][2] - tr.p(i, tr.star)[2], xs[i + 1][2] - tr.p(i + 1, tr.star)[2]);
        if (z0 > 0.0) == (z1 > 0.0) || z0 == z1 { continue; }
        let f = z0 / (z0 - z1);
        let p = add(xs[i], sc(sub(xs[i + 1], xs[i]), f));
        let q = sub(p, tr.p(i, tr.star));
        let r = q[0].hypot(q[1]);
        if r < C::R_IN || r > C::R_OUT { continue; }
        let (kind, w, a) = match gap_of(tr, i, p, r) { Some(k) => (Kind::Gap, W_GAP, k), None => (Kind::Ring, W_RING, usize::MAX) };
        out.push(Ev { t: (i as f64 + f) * DT, kind, w, a, b: usize::MAX, d: r });
    }
    // PAIRS as seen from the ship
    let n = end + 1;
    let (mut th, mut fs, mut gs) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let mut front = vec![0usize; n];
    let mut big = vec![0.0; n];
    for k in 0..tr.nb {
        for l in k + 1..tr.nb {
            for i in 0..n {
                let (a, b) = (sub(tr.p(i, k), xs[i]), sub(tr.p(i, l), xs[i]));
                let (da, db) = (norm(a).max(1e-9), norm(b).max(1e-9));
                let ra = (tr.r[k] / da.max(tr.r[k])).min(1.0).asin();
                let rb = (tr.r[l] / db.max(tr.r[l])).min(1.0).asin();
                th[i] = angle(a, b);
                fs[i] = th[i] - (ra + rb);
                gs[i] = th[i] - (ra - rb).abs();
                front[i] = if da <= db { k } else { l };
                big[i] = ra.max(rb);
            }
            let push = |i: usize, f: f64, kind: Kind, out: &mut Vec<Ev>| {
                if big[i] < MIN_RHO { return; }
                let fb = front[i];
                let back = if fb == k { l } else { k };
                if angle(fws[i], sub(tr.p(i, fb), xs[i])) > CONE { return; }
                let w = kind.moment_w() * if back == tr.star { STAR_BEHIND } else { 1.0 };
                out.push(Ev { t: (i as f64 + f) * DT, kind, w, a: fb, b: back, d: th[i] });
            };
            for i in 0..n - 1 {
                if (fs[i] > 0.0) != (fs[i + 1] > 0.0) {
                    let f = fs[i] / (fs[i] - fs[i + 1]);
                    push(i, f, if fs[i] > 0.0 { Kind::C1 } else { Kind::C4 }, &mut out);
                }
                if (gs[i] > 0.0) != (gs[i + 1] > 0.0) {
                    let f = gs[i] / (gs[i] - gs[i + 1]);
                    push(i, f, if gs[i] > 0.0 { Kind::C2 } else { Kind::C3 }, &mut out);
                }
                if i >= 1 && th[i] <= th[i - 1] && th[i] < th[i + 1] && fs[i] < 0.0 {
                    push(i, refine(th[i - 1], th[i], th[i + 1]), Kind::Mid, &mut out);
                }
            }
        }
    }
    out.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap());
    out
}

/// first step at which the ship touches a body (REBOUND's contact: centre distance < r + SHIP_R)
pub fn wreck_at(tr: &Track, xs: &[V3]) -> Option<usize> {
    for (i, x) in xs.iter().enumerate().take(tr.n + 1) {
        for k in 0..tr.nb {
            if norm(sub(*x, tr.p(i, k))) < tr.r[k] + SHIP_R { return Some(i); }
        }
    }
    None
}

/// PILOT's dumb reward: each hit (t s from the window start, weight) earns its weight x the ONE heaviest event within
/// +-20 ms. -> (landed, [(hit index, event index)])
pub fn landed(evs: &[Ev], hits: &[(f64, f64)]) -> (f64, Vec<(usize, usize)>) {
    let mut tot = 0.0;
    let mut pairs = vec![];
    for (hi, (t, w)) in hits.iter().enumerate() {
        let mut best: Option<(usize, f64)> = None;
        for (ei, e) in evs.iter().enumerate() {
            if (e.t - t).abs() <= HIT_WIN && best.map(|b| e.w > b.1).unwrap_or(true) {
                best = Some((ei, e.w));
            }
        }
        if let Some((ei, ew)) = best {
            tot += w * ew;
            pairs.push((hi, ei));
        }
    }
    (tot, pairs)
}

// ---------------------------------------------------------------------------------------------- the COMBO
/// 2026-11-21 COMBO (user: "trajectory is the hit, beat alignment was kind of the afterthought; it's meant to look cool.
/// If it's beat aligned that's a bonus"): a CLOSE pass on the star (any, in the cockpit cone -- no music hit needed)
/// opens a combo; the next moon CLOSE pass completes it and earns
///   COMBO_K x COMBO_SCALE x (sun close_w / 2) x q(dv) x (moon close_w / 2) x COMBO_BEAT_BONUS ^ (halves on a hit)
/// close_w / 2 = the near-miss closeness 0..1 (1 = grazing); q = exp(-(dv / COMBO_DV)^2), dv = the THRUST delta-v spent
/// between the two passes (sim units / su): a near-pure coast off the slingshot = full value, a burn fades it (penalise,
/// don't ban). A half "on a hit" = the existing +-20 ms rule (a hit paired with that event in `landed`). Closed with no
/// bonus by the next star pass (which opens the next combo), leaving the moons' region (farther from the star than every
/// moon's orbit + its CLOSE range), or the COMBO_CAP_S sanity cap. Moons only, no chains: the moon pass closes it.
/// The base reward (hits x events, the wreck / escape cost, the stage) is untouched.
pub const COMBO_K: f64 = 1.0;
/// a landed hit is worth ~0.13 (headless means: Crawling 1.88 / 14, Latin 4.0 / 31, sensationell 5.06 / 40); a clean
/// combo (both passes at close_w 1.5 = 0.75, q 0.85) x 0.75 = 0.36 ~ 2.8 hits, a perfect one 0.75 ~ 6 hits, both halves on
/// a hit x 2.25 -- still well under the WRECK_COST 3.0
pub const COMBO_SCALE: f64 = 0.75;
/// x this per half (sun pass, moon swing) that also lands on a music hit
pub const COMBO_BEAT_BONUS: f64 = 1.5;
/// the link's delta-v scale: ~ a 15 deg course change at 1 su/su (q = 0.37 there, 0.85 at 0.1, 0.02 at 0.5)
pub const COMBO_DV: f64 = 0.25;
/// true = only a moon's CLOSE pass completes a combo; false = any non-star event (ring, gap, pairs; its weight / 2)
pub const COMBO_MOONS_ONLY: bool = true;
/// sanity cap only (not a design window): a combo still open this long after its star pass is dropped
pub const COMBO_CAP_S: f64 = 10.0;

#[inline] pub fn combo_q(dv: f64) -> f64 { (-(dv / COMBO_DV).powi(2)).exp() }
/// the value of a completed combo: closeness weights as events give them (close_w, 0..2), link dv, halves on a hit
#[inline] pub fn combo_value(w_sun: f64, w_moon: f64, dv: f64, beats: u32) -> f64 {
    COMBO_K * COMBO_SCALE * (0.5 * w_sun).min(1.0) * combo_q(dv) * (0.5 * w_moon).min(1.0) * COMBO_BEAT_BONUS.powi(beats as i32)
}

/// an open combo: the star pass at t (s from the window / span start, may be negative = before it), its closeness
/// weight (close_w), whether it landed on a hit, and dv_at = the cumulative thrust at the pass on the caller's cdv scale
#[derive(Clone, Copy, Debug)]
pub struct Open { pub t: f64, pub w: f64, pub beat: bool, pub dv_at: f64 }

/// a completed combo (times as in Open; beats = halves on a hit, 0..2)
#[derive(Clone, Copy, Debug)]
pub struct Link { pub t_star: f64, pub t_moon: f64, pub w_sun: f64, pub w_moon: f64, pub dv: f64, pub q: f64, pub beats: u32, pub bonus: f64, pub moon: usize }

#[derive(Clone, Debug, Default)]
pub struct Combo {
    pub bonus: f64,
    pub links: Vec<Link>,
    /// the combo still open at `end` (carried to the next window / span)
    pub open: Option<Open>,
    /// every star pass (time, closeness weight): each opened a combo
    pub opened: Vec<(f64, f64)>,
}

/// the moons' region round the star at step i: every moon's distance + its CLOSE range
pub fn moon_region(tr: &Track, i: usize) -> f64 {
    let st = tr.p(i, tr.star);
    let mut r: f64 = 0.0;
    for k in 0..tr.nb { if k != tr.star { r = r.max(norm(sub(tr.p(i, k), st)) + close_range(tr.r[k])); } }
    r
}

fn combo_target(e: &Ev, star: usize) -> bool {
    if COMBO_MOONS_ONLY { e.kind == Kind::Close && e.a != star } else { !(e.kind == Kind::Close && e.a == star) }
}

/// the combo bonus along a flight: xs per step (steps 0..=end), cdv[i] = cumulative thrust delta-v at step i, evs +
/// hits + pairs = events::events / landed of the same flight (pairs only decide the beat bonus), open = a combo carried
/// in from before step 0
pub fn combo(tr: &Track, xs: &[V3], cdv: &[f64], evs: &[Ev], _hits: &[(f64, f64)], pairs: &[(usize, usize)], end: usize,
             open: Option<Open>) -> Combo {
    let mut out = Combo::default();
    let end = end.min(xs.len() - 1).min(cdv.len() - 1);
    let mut on_hit = vec![false; evs.len()];
    for (_, e) in pairs { on_hit[*e] = true; }
    let region = moon_region(tr, 0);
    let dv = |t: f64| { let i = ((t / DT).floor().max(0.0) as usize).min(end); cdv[i] };
    let mut cur = open;
    let mut scan = 0usize;                     // steps < scan already checked for the region exit / the cap
    let check = |cur: &mut Option<Open>, scan: &mut usize, upto: usize| {
        if let Some(o) = *cur {
            for i in *scan..=upto.min(end) {
                let t = i as f64 * DT;
                if t > o.t && (norm(sub(xs[i], tr.p(i, tr.star))) > region || t - o.t > COMBO_CAP_S) { *cur = None; break; }
            }
        }
        *scan = (*scan).max(upto.min(end) + 1);
    };
    for (ei, e) in evs.iter().enumerate() {
        let ie = ((e.t / DT).floor().max(0.0) as usize).min(end);
        check(&mut cur, &mut scan, ie);
        if e.kind == Kind::Close && e.a == tr.star {
            cur = Some(Open { t: e.t, w: e.w, beat: on_hit[ei], dv_at: dv(e.t) });
            out.opened.push((e.t, e.w));
        } else if combo_target(e, tr.star) {
            if let Some(o) = cur.take() {
                let d = (dv(e.t) - o.dv_at).max(0.0);
                let beats = o.beat as u32 + on_hit[ei] as u32;
                let b = combo_value(o.w, e.w, d, beats);
                out.bonus += b;
                out.links.push(Link { t_star: o.t, t_moon: e.t, w_sun: o.w, w_moon: e.w, dv: d, q: combo_q(d), beats, bonus: b, moon: e.a });
            }
        }
    }
    check(&mut cur, &mut scan, end);
    out.open = cur;
    out
}

// ---------------------------------------------------------------------------------------------- FATIGUE
/// 2026-11-21 FATIGUE (user: "fatigue is good"; the Pixel lapped the sun 13 times in 78 s, 0 hits, every replan KEEP):
/// PILOT's rule A'' (pilot/score.py fatigue_mult) on CLOSE passes. Every PASS of a body (moon or star) tires that body:
///   F_b(t) = sum over its earlier passes h of min(1, close_w_h) x exp(-(t - t_h) / FATIGUE_COOL_S)
///   m = 2 x FATIGUE_DECAY^F - 1            (1 fresh, 0 at F ~ 0.76, toward -1 when tired)
/// A pass is WORTH m (the weight of every event the body takes part in -- its CLOSE pass, a moon seen against it -- in
/// the dumb reward and in a combo half x max(m, 0); fatigue_events) and, once m < 0, COSTS
/// FATIGUE_W x min(1, close_w) x (-m). The first dive on a body is fully juicy; lapping it again and again gets less and
/// less, then costs (penalise, don't ban: smooth, never a limit). A PASS = a local minimum of the surface distance
/// inside the CLOSE range, seen or not (looking away never dodges the cost), or -- a near-circular lap with no minimum --
/// every full turn (2 pi) round the body inside its CLOSE range. The pass memory lives in the executor and travels with
/// every replan (like the combo memory), FATIGUE_KEEP_S long.
pub const FATIGUE_DECAY: f64 = 0.4;
pub const FATIGUE_COOL_S: f64 = 30.0;
pub const FATIGUE_W: f64 = 2.0;
pub const FATIGUE_KEEP_S: f64 = 90.0;
const PASS_SWEEP_LAP: f64 = 2.0 * std::f64::consts::PI;
/// after a counted pass (inside the range), the next minimum needs this much turn round the body first: one approach is
/// never two passes (the full-turn rule and the minimum firing on the same approach)
const PASS_SWEEP_MIN: f64 = std::f64::consts::PI;
/// a minimum is a pass once the distance has risen PASS_RISE_K x (centre distance) above it (at least PASS_RISE_MIN su),
/// and the next one needs a fall by as much first: the wobble of a near-circular orbit is no pass (the full-turn rule
/// counts that lap instead)
const PASS_RISE_K: f64 = 0.08;
const PASS_RISE_MIN: f64 = 0.015;

/// a pass: time (s; window-relative in the planner, absolute in the executor), body index, its closeness weight close_w
#[derive(Clone, Copy, Debug)]
pub struct Pass { pub t: f64, pub body: usize, pub w: f64 }

/// the per-body pass detector (one rule for the planner's flights and the executor's real frames). Starts RISING (a
/// flight that begins just after a minimum does not count that minimum again: the memory has it)
#[derive(Clone, Debug, Default)]
pub struct PassDet { n: usize, falling: bool, lo: f64, t_lo: f64, hi: f64, rel1: V3, sweep: f64, inside: bool, counted: bool }

impl PassDet {
    /// one sample: time t, ship - body (rel), body radius r -> Some((pass time, close_w)) when a pass completes
    pub fn step(&mut self, t: f64, rel: V3, r: f64) -> Option<(f64, f64)> {
        let d = norm(rel) - r;
        let range = close_range(r);
        let mut out = None;
        if self.n == 0 { self.falling = false; self.hi = d; self.lo = d; self.t_lo = t; }
        let rise = |x: f64| (PASS_RISE_K * (x + r)).max(PASS_RISE_MIN);
        if self.falling {
            if d < self.lo { self.lo = d; self.t_lo = t; }
            if d > self.lo + rise(self.lo) {
                if self.lo < range && (!self.counted || self.sweep >= PASS_SWEEP_MIN) {
                    out = Some((self.t_lo, close_w(self.lo, r)));
                    self.sweep = 0.0;
                    self.counted = true;
                }
                self.falling = false;
                self.hi = d;
            }
        } else {
            self.hi = self.hi.max(d);
            if d < self.hi - rise(d) { self.falling = true; self.lo = d; self.t_lo = t; }
        }
        if d < range {
            if self.inside { self.sweep += angle(self.rel1, rel); }
            self.inside = true;
            if self.sweep >= PASS_SWEEP_LAP {
                if out.is_none() { out = Some((t, close_w(d, r))); }
                self.sweep = 0.0;
                self.counted = true;
            }
        } else {
            self.inside = false;
            self.sweep = 0.0;
            self.counted = false;
        }
        self.rel1 = rel;
        self.n += 1;
        out
    }
}

/// every pass along a flight xs (steps 0..=end, step i = i DT s)
pub fn passes(tr: &Track, xs: &[V3], end: usize) -> Vec<Pass> {
    let end = end.min(xs.len() - 1).min(tr.n);
    let mut out = vec![];
    for k in 0..tr.nb {
        let mut det = PassDet::default();
        for i in 0..=end {
            if let Some((t, w)) = det.step(i as f64 * DT, sub(xs[i], tr.p(i, k)), tr.r[k]) { out.push(Pass { t, body: k, w }); }
        }
    }
    out.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap());
    out
}

/// body b's fatigue at time t from the passes before it (t_h < t - 0.05: a pass never tires itself)
pub fn fatigue_at(t: f64, b: usize, mem: &[Pass], own: &[Pass]) -> f64 {
    mem.iter().chain(own.iter()).filter(|p| p.body == b && p.t < t - 0.05)
        .map(|p| p.w.min(1.0) * (-(t - p.t) / FATIGUE_COOL_S).exp()).sum()
}

#[inline] pub fn fatigue_mult(f: f64) -> f64 { 2.0 * FATIGUE_DECAY.powf(f) - 1.0 }

/// the fatigue COST of a flight's passes (mem = the passes before the window, times relative to it) -> (cost, max F)
pub fn fatigue_cost(own: &[Pass], mem: &[Pass]) -> (f64, f64) {
    let (mut c, mut fmax) = (0.0, 0.0f64);
    for p in own {
        let f = fatigue_at(p.t, p.body, mem, own);
        fmax = fmax.max(f);
        c += FATIGUE_W * p.w.min(1.0) * (-fatigue_mult(f)).max(0.0);
    }
    (c, fmax)
}

/// the fatigue's WORTH side (PILOT's rule A'' shape: every event a tired body takes part in): an event's weight x
/// max(0, 2 DECAY^(F_a + F_b) - 1) over its bodies (CLOSE: the body; pairs: front + back -- a moon seen against the
/// tired star; GAP: its moon; RING: none). A fully tired body's events drop out (weight 0); only PASSES tire a body.
pub fn fatigue_events(evs: &mut Vec<Ev>, own: &[Pass], mem: &[Pass]) {
    if own.is_empty() && mem.is_empty() { return; }
    for e in evs.iter_mut() {
        let mut f = 0.0;
        for b in [e.a, e.b] { if b != usize::MAX { f += fatigue_at(e.t, b, mem, own); } }
        if f > 0.0 { e.w *= fatigue_mult(f).max(0.0); }
    }
    evs.retain(|e| e.w > 1e-9);
}

#[cfg(test)]
mod fatigue_tests {
    use super::*;

    #[test]
    fn fresh_then_tired_then_costly() {
        assert!((fatigue_mult(0.0) - 1.0).abs() < 1e-12);
        let mem: Vec<Pass> = vec![];
        // the first pass: no cost, full worth
        let one = [Pass { t: 1.0, body: 0, w: 1.0 }];
        assert_eq!(fatigue_cost(&one, &mem).0, 0.0);
        // a lap every 6 s: the worth falls pass by pass, then the passes cost
        let lap: Vec<Pass> = (0..8).map(|k| Pass { t: 10.0 * k as f64, body: 0, w: 1.0 }).collect();
        let ms: Vec<f64> = lap.iter().map(|p| fatigue_mult(fatigue_at(p.t, 0, &mem, &lap))).collect();
        for k in 1..ms.len() { assert!(ms[k] < ms[k - 1], "{ms:?}"); }
        assert!(ms[1] > 0.0 && ms[7] < 0.0, "{ms:?}");
        assert!(fatigue_cost(&lap, &mem).0 > 0.0);
        // another body is untouched; the memory tires like the flight's own passes; time cools it off
        assert_eq!(fatigue_at(50.0, 1, &mem, &lap), 0.0);
        let m2 = [Pass { t: -1.0, body: 0, w: 1.0 }];
        assert!(fatigue_mult(fatigue_at(1.0, 0, &m2, &[])) < 0.75);
        assert!(fatigue_mult(fatigue_at(200.0, 0, &m2, &[])) > 0.99);
    }

    #[test]
    fn detector_minimum_and_circular_lap() {
        let r = 0.22;
        // a straight flyby past the body: one pass at the minimum
        let mut d = PassDet::default();
        let mut got = vec![];
        for i in 0..200 { let x = -2.0 + 0.02 * i as f64; if let Some(p) = d.step(i as f64 * DT, [x, 0.5, 0.0], r) { got.push(p); } }
        assert_eq!(got.len(), 1);
        assert!((got[0].0 - 100.0 * DT).abs() < 1e-9);
        // an exactly circular lap inside the CLOSE range: one pass per full turn
        let mut d = PassDet::default();
        let mut n = 0;
        for i in 0..=3600 { let a = i as f64 * 0.01; if d.step(i as f64 * DT, [0.6 * a.cos(), 0.6 * a.sin(), 0.0], r).is_some() { n += 1; } }
        assert_eq!(n, (36.0 / (2.0 * std::f64::consts::PI)).floor() as usize);
        // an eccentric orbit wholly inside the CLOSE range (r 0.35 .. 0.85): one pass per orbit, never two per approach
        let mut d = PassDet::default();
        let mut ts = vec![];
        for i in 0..=6000 {
            let th = i as f64 * 0.01;
            let rr = 0.6 / (1.0 + 0.4 * th.cos());
            if let Some(p) = d.step(i as f64 * DT, [rr * th.cos(), rr * th.sin(), 0.0], r) { ts.push(p.0); }
        }
        assert_eq!(ts.len(), (60.0 / (2.0 * std::f64::consts::PI)).floor() as usize, "{ts:?}");
        for k in 1..ts.len() { assert!(ts[k] - ts[k - 1] > 6.0 * DT * 50.0, "{ts:?}"); }
    }
}

#[cfg(test)]
mod combo_tests {
    use super::*;

    /// star at the origin (index 0), one moon (index 1) at x = 1.5; n steps, static bodies
    fn track(n: usize) -> Track {
        let mut pos = vec![];
        for _ in 0..=n { pos.push([0.0; 3]); pos.push([1.5, 0.0, 0.0]); }
        Track { n, nb: 2, h: 0.01, vel: vec![[0.0; 3]; pos.len()], pos, r: vec![0.22, 0.08], m: vec![1.0, 1e-4], star: 0,
                names: vec!["star".into(), "A".into()] }
    }
    fn ev(t: f64, a: usize, w: f64) -> Ev { Ev { t, kind: Kind::Close, w, a, b: usize::MAX, d: 0.05 } }
    fn close(a: f64, b: f64) -> bool { (a - b).abs() < 1e-12 }

    #[test]
    fn trajectory_first_with_beat_bonus() {
        let n = 300;
        let tr = track(n);
        let xs = vec![[0.5, 0.0, 0.0]; n + 1];                         // inside the moons' region the whole time
        let flat = vec![0.0; n + 1];
        let evs = vec![ev(1.0, 0, 1.6), ev(3.0, 1, 1.0)];
        let base = COMBO_K * COMBO_SCALE * 0.8 * 0.5;
        // no music at all: the trajectory alone scores
        let c = combo(&tr, &xs, &flat, &evs, &[], &[], n, None);
        assert_eq!(c.links.len(), 1);
        assert!(close(c.bonus, base), "{}", c.bonus);
        // sun pass on a hit: x 1.5; both halves: x 2.25
        let h1 = vec![(1.0, 0.8)];
        assert!(close(combo(&tr, &xs, &flat, &evs, &h1, &landed(&evs, &h1).1, n, None).bonus, base * COMBO_BEAT_BONUS));
        let h2 = vec![(1.0, 0.8), (3.0, 0.5)];
        assert!(close(combo(&tr, &xs, &flat, &evs, &h2, &landed(&evs, &h2).1, n, None).bonus, base * COMBO_BEAT_BONUS.powi(2)));
        // a burn of COMBO_DV between the passes: q = 1/e
        let ramp: Vec<f64> = (0..=n).map(|i| if i as f64 * DT > 2.0 { COMBO_DV } else { 0.0 }).collect();
        assert!(close(combo(&tr, &xs, &ramp, &evs, &[], &[], n, None).links[0].q, (-1.0f64).exp()));
        // another star pass in between: that one opens the combo (the first is dropped)
        let evs2 = vec![ev(1.0, 0, 1.6), ev(2.0, 0, 1.0), ev(3.0, 1, 1.0)];
        let c = combo(&tr, &xs, &flat, &evs2, &[], &[], n, None);
        assert!(c.links.len() == 1 && close(c.links[0].t_star, 2.0));
        // leaving the moons' region before the moon pass closes it
        let mut far = xs.clone();
        for i in 130..170 { far[i] = [3.0, 0.0, 0.0]; }
        assert!(combo(&tr, &far, &flat, &evs, &[], &[], n, None).links.is_empty());
        // no chains: a second moon pass earns nothing
        let evs3 = vec![ev(1.0, 0, 1.6), ev(3.0, 1, 1.0), ev(4.0, 1, 1.0)];
        assert_eq!(combo(&tr, &xs, &flat, &evs3, &[], &[], n, None).links.len(), 1);
        // the MEMORY: a star pass before the window (on a hit, 0.1 delta-v already spent) + a moon pass
        let evm = vec![ev(3.0, 1, 1.0)];
        let c = combo(&tr, &xs, &flat, &evm, &[], &[], n, Some(Open { t: -0.5, w: 2.0, beat: true, dv_at: -0.1 }));
        assert!(close(c.bonus, combo_value(2.0, 1.0, 0.1, 1)), "{}", c.bonus);
        // the sanity cap
        assert!(combo(&tr, &xs, &flat, &evm, &[], &[], n, Some(Open { t: -(COMBO_CAP_S - 1.0), w: 2.0, beat: false, dv_at: 0.0 })).links.is_empty());
    }
}
