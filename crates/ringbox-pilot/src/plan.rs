//! One planning window (PILOT stage 1 on a ship): candidates per hit -> BEAM over event sequences (reachability mask
//! = the minimum-norm thrust spline through the waypoints stays under the drive) -> EXACT scorer (the ship flown by the
//! tracker on the pad model, events seen from it, the dumb reward + the wreck cost) -> sep-CMA polish -> the plan.
use crate::events::{self, Ev};
use crate::look::{self, Look};
use crate::model::*;
use crate::predict::{ballistic, predict, Basis, Track};
use crate::snap::Snap;
use ringbox_core::consts as C;
use std::time::Instant;

pub const K: usize = 10;
pub const A_MASK: f64 = 1.5;
pub const T_LOOK0: f64 = 1.2;
/// 2026-11-21 COMMITMENT (PILOT's inertia lesson; penalise, don't ban): a plan that departs from the one flying pays
/// SWITCH_W x its deviation over the overlap (nose angle / pi + path distance / SWITCH_D, halved, mean)
pub const SWITCH_W: f64 = 0.4;
pub const SWITCH_D: f64 = 0.3;
fn commit_tail() -> bool { std::env::var("RINGBOX_PILOT_COMMIT_TAIL").map(|v| v.trim() != "0").unwrap_or(true) }
/// the nose's pull toward the most interesting body nearby (apparent size^4 weighted) vs 1 at a planned look
pub const INTEREST_W: f64 = 0.35;
pub const LOOK_AFTER: f64 = 0.25;
/// 2026-11-21 NOSE POLICY (user: "it's space, he doesn't need to look where he flies. He should look to where stuff is
/// interesting, and only start facing where he needs to fly if (a) there's something interesting there or (b) he needs
/// the big thrusters to make his move"): the nose = the interest look (planned looks + the size-weighted pull) EXCEPT
/// while a BIG burn is planned: the drive the plan asks for (its thrust spline, the max over the next BURN_LEAD_S --
/// the calm nose needs ~1.5 s to swing) blends the nose onto +/- the burn axis (the side nearer the interest look:
/// RT or LT, never more than 90 deg away) from BURN_LO to BURN_HI su/su^2. Below BURN_LO the tracker flies the
/// correction with the nose where it is: RT/LT for the part along the nose, the vertical thrusters (0.9) + a roll for
/// the rest (shipP has no sideways thrusters). BURN_HI = the vertical thrusters' limit: above it only the main drive
/// (1.5, along the nose) can deliver. (a) needs no rule of its own: a flight direction with something interesting in it
/// IS the interest look.
pub const BURN_LO: f64 = 0.6;
pub const BURN_HI: f64 = 0.9;
pub const BURN_LEAD_S: f64 = 1.5;
fn dbg() -> bool { std::env::var("RINGBOX_PILOT_DEBUG").map(|v| v == "1").unwrap_or(false) }
/// 2026-11-21 THE STAGE (fix for the parked dancer; penalise, don't ban): the action = the star, the moons' orbits and
/// the ring. STAGE radius round the star = max(R_OUT, every moon's distance + its CLOSE range) + STAGE_FREE. Outside it
/// every step costs STAGE_W x the excess (su), mean over the window, and the window's END costs HOME_W x the mean
/// excess of the COAST from there over EXT_S more real s (the window is only 6 s: a fast pass looks fine inside it and
/// still leaves; a ship falling back already pays less, one parked far out keeps paying). Inside the stage on a coast
/// that stays inside, both are exactly 0: the dancer's own scoring is untouched. A cost only, never a limit.
pub const STAGE_FREE: f64 = 1.5;
pub const STAGE_W: f64 = 0.15;
pub const HOME_W: f64 = 0.15;
pub const EXT_S: f64 = 12.0;
const EXT_N: usize = 48;
/// HOME candidates: end the window falling toward the star at these radial speeds (su / su), tangential motion kept
const HOME_VR: [f64; 4] = [0.0, 0.3, 0.6, 1.0];

#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub beam: usize,
    pub top_exact: usize,
    pub cma_gens: usize,
    pub cma_lam: usize,
}
impl Budget {
    pub const DESKTOP: Budget = Budget { beam: 12, top_exact: 8, cma_gens: 10, cma_lam: 12 };
    pub const PHONE: Budget = Budget { beam: 8, top_exact: 5, cma_gens: 6, cma_lam: 8 };
}

/// a waypoint: be at p at step i (the intended event: kind, body), looking at `look`
#[derive(Clone, Debug)]
pub struct Wp {
    pub i: usize,
    pub p: V3,
    pub look: Option<usize>,
    pub guess: f64,
    pub kind: &'static str,
    pub body: usize,
    pub body2: usize,
}

/// a waypoint carried to the next window (absolute time, body NAMES: the next snapshot may order them differently)
#[derive(Clone, Debug)]
pub struct Seed {
    pub t_abs: f64,
    pub p: V3,
    pub look: Option<String>,
    pub guess: f64,
    pub kind: &'static str,
    pub body: String,
    pub body2: String,
}

pub struct Req {
    pub id: u64,
    pub snap: Snap,
    /// hits (s from snap.t, weight), inside (0, H)
    pub hits: Vec<(f64, f64)>,
    pub src: &'static str,
    pub seeds: Vec<Seed>,
    pub budget: Budget,
    /// the plan the executor is flying now (a candidate: a new plan must beat it)
    pub keep: Option<Plan>,
    /// COMBO memory: a star pass already flown whose combo is still open (abs time, its closeness weight, on a hit,
    /// the thrust delta-v spent since it) -- a moon swing in this window still completes it
    pub combo: Option<ComboMem>,
    /// FATIGUE memory: the passes already flown (abs time, body name, close_w), FATIGUE_KEEP_S back
    pub passes: Vec<(f64, String, f64)>,
    /// TWO JOBS watching-fatigue memory: (look target identity, s watched) -- look.rs
    pub watch: Vec<(String, f64)>,
}

#[derive(Clone, Copy, Debug)]
pub struct ComboMem { pub t_abs: f64, pub w: f64, pub beat: bool, pub dv: f64 }

/// a combo in the adopted plan (abs times): the star pass, the moon pass, the link's delta-v, q, the bonus
#[derive(Clone, Copy, Debug)]
pub struct PlannedCombo { pub t_star: f64, pub t_moon: f64, pub dv: f64, pub q: f64, pub beats: u32, pub bonus: f64, pub from_mem: bool }

/// the flown plan the executor tracks
#[derive(Clone, Debug)]
pub struct Plan {
    pub t0: f64,
    pub xs: Vec<V3>,
    pub vs: Vec<V3>,
    pub af: Vec<V3>,
    /// the nose direction per step (the blended look schedule)
    pub aim: Vec<V3>,
    pub score: f64,
    /// steps of this plan that were PLANNED (a kept plan's coasting tail is not a commitment)
    pub n_commit: usize,
}

pub struct Rep {
    pub id: u64,
    pub plan: Option<Plan>,
    pub seeds: Vec<Seed>,
    pub label: serde_json::Value,
    pub summary: String,
    /// the combos the adopted plan (new or KEEP) flies into
    pub combos: Vec<PlannedCombo>,
}

pub struct Flight {
    pub xs: Vec<V3>,
    pub vs: Vec<V3>,
    pub fws: Vec<V3>,
    pub af: Vec<V3>,
    pub aim: Vec<V3>,
    pub wreck: Option<usize>,
    pub evs: Vec<Ev>,
    pub landed: f64,
    pub pairs: Vec<(usize, usize)>,
    pub score: f64,
    pub min_d: f64,
    /// the ship ends the window UNBOUND (it is leaving the system = lost, booked like a wreck)
    pub escape: bool,
    /// search guide only (CMA): sum of hit w x event w x exp(-(dt / SOFT_S)^2) -- never part of the decision
    pub soft: f64,
    /// the STAGE cost booked in score (mean excess + the end's projected excess, weighted)
    pub stage: f64,
    /// distance from the star at the window's end (su)
    pub r_end: f64,
    /// the COMBO bonus (booked in score) and its links
    pub combo: events::Combo,
    /// FATIGUE: the cost booked in score, the highest body fatigue met, this flight's passes
    pub fatigue: f64,
    pub fat_max: f64,
    pub passes: Vec<events::Pass>,
    /// share of steps whose nose was pulled onto a big burn (the nose policy's readout)
    pub burn_share: f64,
    /// TWO JOBS: the look along this flight (factor, rank-1 / rank-2 framed shares)
    pub look: look::LookRes,
}

pub const SOFT_S: f64 = 0.08;
pub const SOFT_K: f64 = 0.3;

pub struct Ctx<'a> {
    pub tr: &'a Track,
    pub bs: &'a Basis,
    pub xb: Vec<V3>,
    pub vb: Vec<V3>,
    pub ship0: Ship,
    pub hits: Vec<(f64, f64)>,
    /// the stage radius round the star for this window (see STAGE_FREE)
    pub stage_r: f64,
    /// the COMBO carried in from before the window (t < 0, dv_at = -(delta-v spent since the star pass))
    pub combo: Option<events::Open>,
    /// the FATIGUE memory (passes before the window, t < 0)
    pub fat_mem: Vec<events::Pass>,
    /// TWO JOBS: the look targets of this window (team, swap, alignments, moons, ring)
    pub lk: &'a Look,
}

/// the stage radius from the predicted window: the ring's outer edge or the farthest moon's reach, + STAGE_FREE
pub fn stage_radius(tr: &Track) -> f64 {
    let mut r = C::R_OUT;
    for i in [0, tr.n] {
        let st = tr.p(i, tr.star);
        for k in 0..tr.nb {
            if k != tr.star { r = r.max(norm(sub(tr.p(i, k), st)) + events::close_range(tr.r[k])); }
        }
    }
    r + STAGE_FREE
}

/// the mean stage excess of the COAST from (x, v) at step i over EXT_S real s (star + moons' mass as one body at the
/// star, leapfrog in the star's frame, EXT_N steps): where the ship is headed after the window
pub fn coast_excess(cx: &Ctx, i: usize, x: V3, v: V3) -> f64 {
    let tr = cx.tr;
    let mu: f64 = tr.m.iter().sum();
    let mut r = sub(x, tr.p(i, tr.star));
    let mut u = sub(v, tr.v(i, tr.star));
    let h = EXT_S * tr.h / DT / EXT_N as f64;
    let acc = |r: V3| { let d = norm(r).max(tr.r[tr.star]); sc(r, -mu / (d * d * d)) };
    let mut a = acc(r);
    let mut tot = 0.0;
    for _ in 0..EXT_N {
        u = axpy(u, 0.5 * h, a);
        r = axpy(r, h, u);
        a = acc(r);
        u = axpy(u, 0.5 * h, a);
        tot += (norm(r) - cx.stage_r).max(0.0);
    }
    tot / EXT_N as f64
}

/// how far x is outside the stage at step i (0 inside)
#[inline] pub fn stage_excess(cx: &Ctx, i: usize, x: V3) -> f64 {
    (norm(sub(x, cx.tr.p(i, cx.tr.star))) - cx.stage_r).max(0.0)
}

// ---------------------------------------------------------------------------------------------- reachability
fn gauss(g: &mut [f64], rhs: &mut [V3], m: usize) -> bool {
    for c in 0..m {
        let mut p = c;
        for r in c + 1..m { if g[r * m + c].abs() > g[p * m + c].abs() { p = r; } }
        if g[p * m + c].abs() < 1e-18 { return false; }
        if p != c {
            for j in 0..m { g.swap(c * m + j, p * m + j); }
            rhs.swap(c, p);
        }
        for r in 0..m {
            if r == c { continue; }
            let f = g[r * m + c] / g[c * m + c];
            if f == 0.0 { continue; }
            for j in c..m { g[r * m + j] -= f * g[c * m + j]; }
            rhs[r] = sub(rhs[r], sc(rhs[c], f));
        }
    }
    for c in 0..m { rhs[c] = sc(rhs[c], 1.0 / g[c * m + c]); }
    true
}

/// minimum-norm control points through the waypoints (displacement from the ballistic path) AND a net-zero velocity
/// change at the window's end (the ship stays as bound as its ballistic path: a feasibility condition of the search,
/// not a reward term), None when the spline needs more than A_MASK anywhere (the reachability mask)
pub fn solve(cx: &Ctx, wps: &[Wp]) -> Option<Vec<V3>> {
    if wps.is_empty() { return Some(vec![[0.0; 3]; cx.bs.k]); }
    solve_end(cx, wps, [0.0; 3], false)
}

/// solve with a chosen velocity change at the window's end; fit = scale an over-limit spline down to the limit
/// instead of refusing it (the SETTLE candidate: a partial correction still beats none)
pub fn solve_end(cx: &Ctx, wps: &[Wp], dv_end: V3, fit: bool) -> Option<Vec<V3>> {
    solve_dv(cx, wps, None, dv_end, fit)
}

/// solve_end + (i_dv) the same velocity change already reached at step i_dv (a burn up front, then coasting)
pub fn solve_dv(cx: &Ctx, wps: &[Wp], i_dv: Option<usize>, dv_end: V3, fit: bool) -> Option<Vec<V3>> {
    let (k, n) = (cx.bs.k, cx.bs.n);
    let mut rows: Vec<&[f64]> = wps.iter().map(|w| &cx.bs.gx[w.i * k..(w.i + 1) * k]).collect();
    let mut y: Vec<V3> = wps.iter().map(|w| sub(w.p, cx.xb[w.i])).collect();
    if let Some(i) = i_dv.filter(|i| *i < n) {
        rows.push(&cx.bs.gv[i * k..(i + 1) * k]);
        y.push(dv_end);
    }
    rows.push(&cx.bs.gv[n * k..(n + 1) * k]);
    y.push(dv_end);
    let m = rows.len();
    let mut g = vec![0.0; m * m];
    let mut tr = 0.0;
    for a in 0..m {
        for b in 0..m { g[a * m + b] = (0..k).map(|j| rows[a][j] * rows[b][j]).sum(); }
        tr += g[a * m + a];
    }
    for a in 0..m { g[a * m + a] += 1e-9 * tr / m as f64 + 1e-15; }
    if !gauss(&mut g, &mut y, m) { return None; }
    let mut c = vec![[0.0; 3]; k];
    for (a, r) in rows.iter().enumerate() {
        for j in 0..k { c[j] = axpy(c[j], r[j], y[a]); }
    }
    let mut i = 0;
    let mut peak: f64 = 0.0;
    while i <= n {
        peak = peak.max(norm(cx.bs.eval(&cx.bs.b, i, &c)));
        if peak > A_MASK && !fit { return None; }
        i += 3;
    }
    if peak > A_MASK { for x in c.iter_mut() { *x = sc(*x, A_MASK / peak); } }
    Some(c)
}

/// SETTLE (no events): end the window on the prograde circular orbit through the ballistic end point (around the star)
fn settle(cx: &Ctx, share: f64) -> Option<Vec<V3>> {
    let tr = cx.tr;
    let n = tr.n;
    let st = tr.p(n, tr.star);
    let r = sub(cx.xb[n], st);
    let rxy = r[0].hypot(r[1]).max(1e-6);
    let tang = [-r[1] / rxy, r[0] / rxy, 0.0];
    let vc = add(tr.v(n, tr.star), sc(tang, (tr.m[tr.star] / norm(r).max(1e-6)).sqrt()));
    solve_end(cx, &[], sc(sub(vc, cx.vb[n]), share), true)
}

/// HOME (the ship is off the stage, or its coast leaves it): falling toward the star at radial speed vr, the
/// tangential motion kept but capped at the circular speed there (prograde round z when there is none: a BOUND way
/// back that misses the star). The burn is a CONSTANT thrust along the change from t = 0 (equal knots up to the step
/// i_dv the change is due, None = the window's end), at most A_MASK: a min-norm spline starts weak (the first knot
/// lies mostly before t = 0) and the replan every 0.5 s only ever flies that weak start -- the ship never turned.
/// -> (knots, the burn: its direction and last step -- the nose points along it while it lasts)
fn home(cx: &Ctx, vr: f64, i_dv: Option<usize>) -> Option<(Vec<V3>, Burn)> {
    let tr = cx.tr;
    let n = cx.bs.n;
    let i = i_dv.unwrap_or(n).min(n);
    let rel = sub(cx.xb[i], tr.p(i, tr.star));
    let rh = unit(rel);
    let v = sub(cx.vb[i], tr.v(i, tr.star));
    let vt = sub(v, sc(rh, dot(v, rh)));
    let vc = (tr.m[tr.star] / norm(rel).max(1e-6)).sqrt();
    let t_dir = if norm(vt) > 1e-3 { unit(vt) } else { unit(cross([0.0, 0.0, 1.0], rh)) };
    let vt_new = sc(t_dir, norm(vt).min(vc));
    let dv = sub(add(sc(rh, -vr), vt_new), v);
    const_burn(cx, dv, i)
}

/// LEAVE (FATIGUE's way out of a lap): change the velocity relative to the star by `mag` along +/- its own direction
/// (prograde raises the far side of the orbit out of the lap, retrograde drops it), due by step i, constant burn from 0
fn leave(cx: &Ctx, mag: f64, i: usize) -> Option<(Vec<V3>, Burn)> {
    let tr = cx.tr;
    let i = i.min(cx.bs.n);
    let v = sub(cx.vb[i], tr.v(i, tr.star));
    if norm(v) < 1e-6 { return None; }
    const_burn(cx, sc(unit(v), mag), i)
}

/// a CONSTANT thrust from t = 0 delivering the velocity change dv by step i (at most A_MASK); the nose rides the burn
fn const_burn(cx: &Ctx, dv: V3, i: usize) -> Option<(Vec<V3>, Burn)> {
    let (k, n) = (cx.bs.k, cx.bs.n);
    let span = n as f64 / (k as f64 - 3.0);
    let jmax = ((i as f64 / span).floor() as usize + 1).min(k - 1);
    let g: f64 = (0..=jmax).map(|j| cx.bs.gv[i * k + j]).sum();
    if g <= 1e-9 || norm(dv) < 1e-6 { return None; }
    let a = (norm(dv) / g).min(A_MASK);
    let u = unit(dv);
    let i_end = (((jmax as f64) * span).round() as usize).min(n);
    let u = if dot(u, cx.ship0.fw) >= 0.0 { u } else { sc(u, -1.0) };     // RT or LT: the side nearer the nose
    Some(((0..k).map(|j| if j <= jmax { sc(unit(dv), a) } else { [0.0; 3] }).collect(), Burn { dir: u, i_end }))
}

/// a HOME burn's nose: along the burn while it lasts, then the usual interest look
#[derive(Clone, Copy, Debug)]
pub struct Burn { pub dir: V3, pub i_end: usize }

// ---------------------------------------------------------------------------------------------- candidates
fn cands(cx: &Ctx, i: usize) -> Vec<Vec<Wp>> {
    let tr = cx.tr;
    let mut out = vec![];
    let xb = cx.xb[i];
    let t_su = i as f64 * tr.h;
    let reach = 0.6 * A_MASK * t_su * t_su + 0.02;       // a single waypoint's bound (min-norm spline < the full burn)
    let z = [0.0, 0.0, 1.0];
    let st = tr.p(i, tr.star);
    // CLOSE flybys
    for k in 0..tr.nb {
        let (c, r) = (tr.p(i, k), tr.r[k]);
        if norm(sub(c, xb)) - r - close_range_max(r) > reach { continue; }
        let mut u = unit(sub(cx.vb[i], tr.v(i, k)));
        if norm(u) < 0.5 { u = z; }
        let mut e1 = unit(cross(u, z));
        if norm(e1) < 0.5 { e1 = [1.0, 0.0, 0.0]; }
        let e2 = cross(u, e1);
        let side = unit(sub(sub(xb, c), sc(u, dot(sub(xb, c), u))));
        let mut dirs = vec![e1, sc(e1, -1.0), e2, sc(e2, -1.0)];
        if norm(side) > 0.5 { dirs.push(side); }
        for ds in [0.5 * r + 0.02, 1.5 * r + 0.05] {
            for d in &dirs {
                let p = add(c, sc(*d, r + ds));
                if norm(sub(p, xb)) > reach { continue; }
                let m = events::fatigue_mult(events::fatigue_at(i as f64 * DT, k, &cx.fat_mem, &[])).max(0.0);
                let lk = if k == tr.star && look::look_on() { None } else { Some(k) };     // the sun is never a look target
                out.push(vec![Wp { i, p, look: lk, guess: events::close_w(ds, r) * m, kind: "close", body: k, body2: usize::MAX }]);
            }
        }
    }
    // ALIGN seats (front k, back l: on the l -> k line, beyond k)
    for k in 0..tr.nb {
        // TWO JOBS: a seat with the STAR in front needs the nose on the sun -- never a look target
        if k == tr.star && look::look_on() { continue; }
        for l in 0..tr.nb {
            if k == l { continue; }
            let (ck, cl) = (tr.p(i, k), tr.p(i, l));
            let u = unit(sub(ck, cl));
            for s in [(8.0 * tr.r[k]).max(0.2), (20.0 * tr.r[k]).max(0.5)] {
                let p = add(ck, sc(u, s + tr.r[k]));
                if norm(sub(p, xb)) > reach { continue; }
                let g = if l == tr.star { 1.2 } else { 1.0 };
                out.push(vec![Wp { i, p, look: Some(k), guess: g, kind: "mid", body: k, body2: l }]);
            }
        }
    }
    // RING plane points (+ gap radii)
    let q = sub(xb, st);
    let rxy = q[0].hypot(q[1]).max(1e-6);
    let dir = [q[0] / rxy, q[1] / rxy, 0.0];
    let mut radii = vec![(rxy.clamp(C::R_IN + 0.05, C::R_OUT - 0.05), 0.8, "ring", usize::MAX)];
    for k in 0..tr.nb {
        if k == tr.star { continue; }
        let qk = sub(tr.p(i, k), st);
        let rk = qk[0].hypot(qk[1]);
        if (C::R_IN..=C::R_OUT).contains(&rk) { radii.push((rk, 1.2, "gap", k)); }
    }
    for (r, g, kind, body) in radii {
        let p = add(st, sc(dir, r));
        if norm(sub(p, xb)) > reach { continue; }
        if body != usize::MAX && norm(sub(p, tr.p(i, body))) < 0.15 { continue; }
        // a crossing, not a touch: a lead-in point RING_LEAD s earlier, RING_DZ off the plane on the ship's side
        let side = if xb[2] - st[2] >= 0.0 { 1.0 } else { -1.0 };
        let il = i.saturating_sub((RING_LEAD / DT).round() as usize).max(1);
        let pl = add(sub(p, sc(sub(cx.xb[i], cx.xb[il]), 1.0)), [0.0, 0.0, side * RING_DZ]);
        out.push(vec![Wp { i: il, p: pl, look: None, guess: 0.0, kind: "lead", body: usize::MAX, body2: usize::MAX },
                      Wp { i, p, look: None, guess: g, kind, body, body2: usize::MAX }]);
    }
    // TWO JOBS: every candidate's guess x the look factor it would have at its waypoint (looking at its body, else along
    // the interest pull): the beam prefers the moves that frame the action (the exact score decides)
    if look::look_on() && look::look_beam_on() {
        for cd in out.iter_mut() {
            for w in cd.iter_mut() {
                if w.guess <= 0.0 { continue; }
                let fw = match w.look { Some(k) => unit(sub(tr.p(w.i, k), w.p)), None => look::pull(cx.lk, tr, w.i, w.p) };
                if norm(fw) > 0.5 { w.guess *= look::point_factor(cx.lk, tr, w.i, w.p, fw); } else { w.guess *= look::LOOK_LO; }
            }
        }
    }
    out
}

fn close_range_max(r: f64) -> f64 { 1.5 * r + 0.05 }

/// a waypoint that completes a combo (events::combo_target's rule on the planned waypoint)
fn combo_wp(w: &Wp, star: usize) -> bool {
    if events::COMBO_MOONS_ONLY { w.kind == "close" && w.body != star } else { w.kind != "lead" && !(w.kind == "close" && w.body == star) }
}

/// the thrust delta-v the min-norm spline asks for between steps i0 and i1 (the beam's link estimate)
fn spline_dv(cx: &Ctx, c: &[V3], i0: usize, i1: usize) -> f64 {
    let mut t = 0.0;
    let mut i = i0;
    while i < i1.min(cx.bs.n) { t += norm(cx.bs.eval(&cx.bs.b, i, c)) * 3.0 * cx.tr.h; i += 3; }
    t
}
const RING_LEAD: f64 = 0.25;
const RING_DZ: f64 = 0.04;

// ---------------------------------------------------------------------------------------------- exact flight
/// the nose schedule at step i from the reference point x: every planned look (Gaussian in time, width t_look) plus a
/// soft pull toward the most interesting body nearby -- a smooth direction, never a snap between targets
fn nose_dir(cx: &Ctx, i: usize, x: V3, wps: &[Wp], sig: f64) -> V3 { nose_look(cx, i, x, wps, sig, false).0 }

/// a candidate's NOSE variant: bn = the big-burn nose; near = the NEAR look schedule (TWO JOBS): the pull goes to the
/// nearest big body by apparent size (the pre-TWO-JOBS pull, the sun left out) instead of the ranked look targets --
/// a flyby keeps its moon in view; the exact score (fly x look) chooses between them
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv { pub bn: bool, pub near: bool }

/// nose_dir + how strongly a PLANNED look holds the nose at step i (0..1: the looks' Gaussian weights summed)
fn nose_look(cx: &Ctx, i: usize, x: V3, wps: &[Wp], sig: f64, near: bool) -> (V3, f64) {
    let tr = cx.tr;
    let mut d = [0.0; 3];
    let mut gs = 0.0;
    for w in wps {
        let Some(k) = w.look else { continue };
        let g = (-((i as f64 - w.i as f64) / sig).powi(2)).exp();
        if g > 1e-4 { d = axpy(d, g, unit(sub(tr.p(i, k), x))); gs += g; }
    }
    let lo = look::look_on();
    if lo && !near {
        // TWO JOBS: the pull goes to the ranked look targets (team > swap / alignment > moons), never the sun
        return (unit(axpy(d, INTEREST_W, look::pull(cx.lk, tr, i, x))), gs.min(1.0));
    }
    // the size pull (TWO JOBS' NEAR variant: without the sun)
    let skip = |b: usize| lo && b == tr.star;
    let mut rmax: f64 = 1e-9;
    let rho: Vec<f64> = (0..tr.nb).map(|b| { let r = if skip(b) { 0.0 } else { tr.r[b] / norm(sub(tr.p(i, b), x)).max(tr.r[b]) }; rmax = rmax.max(r); r }).collect();
    let mut q = [0.0; 3];
    for b in 0..tr.nb { if !skip(b) { q = axpy(q, (rho[b] / rmax).powi(4), unit(sub(tr.p(i, b), x))); } }
    (unit(axpy(d, INTEREST_W, unit(q))), gs.min(1.0))
}

/// A/B switches (diagnosis; default on): RINGBOX_PILOT_NOSE_FF=0 = the tracker without the aim feed-forward (v6),
/// RINGBOX_PILOT_BURN_NOSE=0 = no big-burn nose rule
pub fn nose_ff_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("RINGBOX_PILOT_NOSE_FF").map(|v| v.trim() != "0").unwrap_or(true))
}
fn burn_nose_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("RINGBOX_PILOT_BURN_NOSE").map(|v| v.trim() != "0").unwrap_or(true))
}

pub fn fly(cx: &Ctx, c: &[V3], wps: &[Wp], t_look: f64) -> Flight { fly_b(cx, c, wps, t_look, None, Nv::default()) }

/// the largest planned thrust of knots c over the window (su/su^2)
fn peak_thrust(cx: &Ctx, c: &[V3]) -> f64 { (0..=cx.bs.n).step_by(3).map(|i| norm(cx.bs.eval(&cx.bs.b, i, c))).fold(0.0, f64::max) }

/// bn = the BIG-BURN nose (the nose swings onto the burn axis for a big burn); false = the nose stays on the interest
/// look and the tracker flies what it can. Both are candidates: the exact score (switch cost included) chooses.
pub fn fly_b(cx: &Ctx, c: &[V3], wps: &[Wp], t_look: f64, burn: Option<Burn>, nv: Nv) -> Flight {
    let bn = nv.bn;
    let sig = (t_look / DT).max(1.0);
    let n = cx.tr.n;
    let ar: Vec<V3> = (0..=n).map(|i| cx.bs.eval(&cx.bs.b, i, c)).collect();
    let big = burn_blend(&ar);
    let mut f = fly_ref(cx, &|i| {
        let xr = add(cx.xb[i], cx.bs.eval(&cx.bs.gx, i, c));
        let vr = add(cx.vb[i], cx.bs.eval(&cx.bs.gv, i, c));
        let nd = match burn {
            Some(b) if i <= b.i_end => b.dir,
            _ => {
                // a PLANNED look (the event this plan is built for) outranks the burn axis: the burn blend fades
                // with the look's strength at this step
                let (look, held) = nose_look(cx, i, xr, wps, sig, nv.near);
                let (k, u) = big[i.min(n)];
                let k = if bn { k * (1.0 - held) } else { 0.0 };
                if k > 0.0 && norm(u) > 0.5 {
                    let u = if dot(u, look) >= 0.0 { u } else { sc(u, -1.0) };
                    unit(add(sc(look, 1.0 - k), sc(u, k)))
                } else { look }
            }
        };
        (xr, vr, ar[i.min(n)], nd)
    });
    f.burn_share = if bn { big.iter().take(n).filter(|b| b.0 > 0.5).count() as f64 / n.max(1) as f64 } else { 0.0 };
    f
}

/// per step: (the big-burn blend 0..1, the burn axis: the planned thrust over the next BURN_LEAD_S weighted by how far
/// each step exceeds BURN_LO -- a smooth axis, not the single strongest step, which jumps)
fn burn_blend(ar: &[V3]) -> Vec<(f64, V3)> {
    let lead = (BURN_LEAD_S / DT).round() as usize;
    let mag: Vec<f64> = ar.iter().map(|a| norm(*a)).collect();
    (0..ar.len()).map(|i| {
        let (mut mx, mut ax) = (0.0f64, [0.0; 3]);
        for q in i..(i + lead + 1).min(ar.len()) {
            mx = mx.max(mag[q]);
            let e = mag[q] - BURN_LO;
            if e > 0.0 {
                let u = sc(ar[q], e / mag[q]);
                ax = if dot(u, ax) >= 0.0 { add(ax, u) } else { sub(ax, u) };     // +/- : RT and LT are one axis
            }
        }
        let k = ((mx - BURN_LO) / (BURN_HI - BURN_LO)).clamp(0.0, 1.0);
        (k * k * (3.0 - 2.0 * k), unit(ax))
    }).collect()
}

/// the running plan kept: its reference + nose from `off` steps in, then coasting on (nose: the interest pull)
fn fly_keep(cx: &Ctx, k: &Plan, off: f64) -> Flight {
    let m = k.af.len();
    let tail = (k.xs[m.min(k.xs.len() - 1)], k.vs[m.min(k.vs.len() - 1)]);
    let mut post: Option<(Vec<V3>, Vec<V3>, usize)> = None;
    let i_end = (m as f64 - off).floor().max(0.0) as usize;
    if i_end < cx.tr.n {
        let (mut x, mut v) = tail;
        let (mut xs, mut vs) = (vec![x], vec![v]);
        for i in i_end..cx.tr.n { v = axpy(v, cx.tr.h, cx.tr.grav(i, x)); x = axpy(x, cx.tr.h, v); xs.push(x); vs.push(v); }
        post = Some((xs, vs, i_end));
    }
    fly_ref(cx, &|i| {
        let f = i as f64 + off;
        let j = f.floor() as usize;
        if j + 1 < m {
            let u = f - j as f64;
            let l = |a: V3, b: V3| add(sc(a, 1.0 - u), sc(b, u));
            (l(k.xs[j], k.xs[j + 1]), l(k.vs[j], k.vs[j + 1]), k.af[j], k.aim[j])
        } else {
            let (xs, vs, i0) = post.as_ref().unwrap();
            let q = (i - i0).min(xs.len() - 1);
            (xs[q], vs[q], [0.0; 3], nose_dir(cx, i, xs[q], &[], 1.0))
        }
    })
}

/// how far flight f departs from the kept flight kf: mean over the window of (nose angle / pi + path distance /
/// SWITCH_D capped at 1) / 2 -- 0 = the same flight, 1 = everything different
/// counted over the kept plan's still-COMMITTED steps only (n_commit), normalised by the whole window
pub fn deviation(f: &Flight, kf: &Flight, n_commit: usize) -> f64 {
    let n = f.fws.len().min(kf.fws.len()).min(f.xs.len()).min(kf.xs.len());
    if n == 0 { return 1.0; }
    let mut t = 0.0;
    for i in 0..n.min(n_commit) {
        t += angle(f.fws[i], kf.fws[i]) / std::f64::consts::PI + (norm(sub(f.xs[i], kf.xs[i])) / SWITCH_D).min(1.0);
    }
    0.5 * t / n as f64
}

fn fly_ref(cx: &Ctx, rf: &dyn Fn(usize) -> (V3, V3, V3, V3)) -> Flight {
    let tr = cx.tr;
    let n = tr.n;
    let mut s = cx.ship0.clone();
    let (mut xs, mut vs, mut fws, mut af, mut aimv) =
        (vec![s.x], vec![s.v], vec![s.fw], Vec::with_capacity(n), Vec::with_capacity(n));
    let mut wreck = None;
    let mut thrust = 0.0;
    // the reference + nose schedule up front: the tracker follows the schedule's own turn (feed-forward)
    let refs: Vec<(V3, V3, V3, V3)> = (0..=n).map(|i| rf(i)).collect();
    let aims: Vec<V3> = refs.iter().map(|r| r.3).collect();
    for i in 0..n {
        let (xr, vr, ar, nd) = refs[i];
        let (wf, alf) = if nose_ff_on() { aim_rates(&aims, i) } else { ([0.0; 3], [0.0; 3]) };
        let pad = track_ff(&s, xr, vr, ar, Aim::Dir(nd), wf, alf, DT);
        let g = tr.grav(i, s.x);
        let a = pad_step(&mut s, &pad, DT, tr.h, g);
        thrust += norm(a);
        af.push(a);
        aimv.push(nd);
        xs.push(s.x);
        vs.push(s.v);
        fws.push(s.fw);
        if wreck.is_none() {
            for k in 0..tr.nb {
                if norm(sub(s.x, tr.p(i + 1, k))) < tr.r[k] + SHIP_R + events::WRECK_MARGIN { wreck = Some(i + 1); break; }
            }
            if wreck.is_some() { break; }
        }
    }
    let end = wreck.unwrap_or(xs.len() - 1);
    let mut evs = events::events(tr, &xs, &fws, end);
    // FATIGUE: this flight's passes against the memory; a tired body's events are worth less, its passes cost
    let passes = events::passes(tr, &xs, end);
    events::fatigue_events(&mut evs, &passes, &cx.fat_mem);
    let (fatigue, fat_max) = events::fatigue_cost(&passes, &cx.fat_mem);
    let hits: Vec<(f64, f64)> = cx.hits.iter().copied().filter(|h| wreck.map(|w| h.0 <= w as f64 * DT).unwrap_or(true)).collect();
    let (landed, pairs) = events::landed(&evs, &hits);
    let mut min_d = f64::INFINITY;
    for (i, x) in xs.iter().enumerate() {
        for k in 0..tr.nb { min_d = min_d.min(norm(sub(*x, tr.p(i, k))) - tr.r[k]); }
    }
    // leaving the system: unbound against the star + moons at the window's end (the core removes a ship past 2 R_EXIT)
    let escape = wreck.is_none() && {
        let (x, v) = (*xs.last().unwrap(), *vs.last().unwrap());
        let i = xs.len() - 1;
        let vrel = sub(v, tr.v(i, tr.star));
        let mut e = 0.5 * dot(vrel, vrel);
        for k in 0..tr.nb { e -= tr.m[k] / norm(sub(x, tr.p(i, k))).max(1e-6); }
        e > 0.0
    };

    // THE STAGE: mean excess over the window (a wreck holds its last point) + the end's excess projected along the
    // coast on from there (one that stays inside the stage = 0: nothing pulls toward the star there)
    let mut ex = 0.0;
    for (i, x) in xs.iter().enumerate() { ex += stage_excess(cx, i, *x); }
    let i_last = xs.len() - 1;
    let (x_last, v_last) = (xs[i_last], vs[i_last]);
    let e_last = stage_excess(cx, i_last, x_last);
    ex += (n + 1 - xs.len()) as f64 * e_last;
    let r_end = norm(sub(x_last, tr.p(i_last, tr.star)));
    let ahead = coast_excess(cx, i_last, x_last, v_last);
    let stage = STAGE_W * ex / (n + 1) as f64 + HOME_W * ahead;
    // TWO JOBS: the LOOK along this flight with the nose it flies (the factor multiplies the rewards only)
    let lr = look::factor(cx.lk, tr, &xs, &fws, end);
    let lf = if look::look_on() { lr.l } else { 1.0 };
    let mut soft = 0.0;
    for (t, w) in &hits {
        let mut b: f64 = 0.0;
        for e in &evs { b = b.max(e.w * (-((e.t - t) / SOFT_S).powi(2)).exp()); }
        soft += w * b;
    }
    // THE COMBO: cumulative thrust delta-v per step (the tracker's real thrust, the pad model's), then the rule
    let mut cdv = Vec::with_capacity(af.len() + 1);
    cdv.push(0.0);
    for a in &af { let l = *cdv.last().unwrap(); cdv.push(l + norm(*a) * tr.h); }
    let combo = events::combo(tr, &xs, &cdv, &evs, &hits, &pairs, end, cx.combo);
    let lost = wreck.is_some() || escape;
    // TWO JOBS, multiplicative: the fly REWARDS (hits landed + the combo; both >= 0) x the look factor, then every COST
    // in full (wreck / escape, fuel tie, stage, fatigue): a multiplier never shrinks a cost, and a flight with nothing
    // to multiply (parking with a good view) earns 0
    let reward = landed + combo.bonus;
    let score = reward * lf - if lost { events::WRECK_COST } else { 0.0 } - events::FUEL_TIE * thrust / n as f64 - stage - fatigue;
    let soft = soft * lf;
    Flight { xs, vs, fws, af, aim: aimv, wreck, evs, landed, pairs, score, min_d, escape, soft, stage, r_end, combo, fatigue, fat_max, passes,
             burn_share: 0.0, look: lr }
}

// ---------------------------------------------------------------------------------------------- sep-CMA
struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f64 {
        self.0 ^= self.0 >> 12; self.0 ^= self.0 << 25; self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn n(&mut self) -> f64 { (-2.0 * self.u().ln()).sqrt() * (2.0 * std::f64::consts::PI * self.u()).cos() }
}

fn unpack(x: &[f64], k: usize) -> (Vec<V3>, f64) {
    ((0..k).map(|j| [x[3 * j], x[3 * j + 1], x[3 * j + 2]]).collect(), x[3 * k].exp().clamp(0.2, 2.0))
}

/// sep-CMA-ES (diagonal covariance) on the knot values + ln t_look, maximising the exact score; returns the best seen
fn cma(cx: &Ctx, c0: &[V3], wps: &[Wp], tl0: f64, gens: usize, lam: usize, seed: u64, best0: f64, keep: Option<(&Flight, usize)>, bn: Nv) -> (Vec<V3>, f64, f64, usize) {
    let k = c0.len();
    let d = 3 * k + 1;
    let mut m: Vec<f64> = c0.iter().flat_map(|c| c.iter().copied()).collect();
    m.push(tl0.ln());
    let mut sigma = 0.25;
    let mut diag: Vec<f64> = vec![1.0; d];
    let mu = lam / 2;
    let mut w: Vec<f64> = (0..mu).map(|i| ((mu as f64 + 0.5).ln() - ((i + 1) as f64).ln())).collect();
    let sw: f64 = w.iter().sum();
    for x in w.iter_mut() { *x /= sw; }
    let mueff = 1.0 / w.iter().map(|x| x * x).sum::<f64>();
    let df = d as f64;
    let cs = (mueff + 2.0) / (df + mueff + 5.0);
    let ds = 1.0 + 2.0 * (((mueff - 1.0) / (df + 1.0)).sqrt() - 1.0).max(0.0) + cs;
    let cc = (4.0 + mueff / df) / (df + 4.0 + 2.0 * mueff / df);
    let c1 = (2.0 / ((df + 1.3).powi(2) + mueff)) * (df + 2.0) / 3.0;
    let cmu = ((2.0 * (mueff - 2.0 + 1.0 / mueff) / ((df + 2.0).powi(2) + mueff)) * (df + 2.0) / 3.0).min(1.0 - c1);
    let chi = df.sqrt() * (1.0 - 1.0 / (4.0 * df) + 1.0 / (21.0 * df * df));
    let (mut ps, mut pc) = (vec![0.0; d], vec![0.0; d]);
    let mut rng = Rng(seed | 1);
    let (mut best, mut best_f) = (m.clone(), best0);
    let mut evals = 0;
    for _ in 0..gens {
        let mut pop: Vec<(f64, Vec<f64>, Vec<f64>)> = Vec::with_capacity(lam);
        for _ in 0..lam {
            let y: Vec<f64> = (0..d).map(|j| diag[j].sqrt() * rng.n()).collect();
            let x: Vec<f64> = (0..d).map(|j| m[j] + sigma * y[j]).collect();
            let (c, tl) = unpack(&x, k);
            let fl = fly_b(cx, &c, wps, tl, None, bn);
            evals += 1;
            let sc_ = fl.score - keep.map(|(k, nc)| SWITCH_W * deviation(&fl, k, nc)).unwrap_or(0.0);
            if sc_ > best_f { best_f = sc_; best = x.clone(); }
            pop.push((sc_ + SOFT_K * fl.soft, x, y));
        }
        pop.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let mut yw = vec![0.0; d];
        for (i, wi) in w.iter().enumerate() { for j in 0..d { yw[j] += wi * pop[i].2[j]; } }
        for j in 0..d { m[j] += sigma * yw[j]; }
        let a = (cs * (2.0 - cs) * mueff).sqrt();
        for j in 0..d { ps[j] = (1.0 - cs) * ps[j] + a * yw[j] / diag[j].sqrt(); }
        let psn = ps.iter().map(|x| x * x).sum::<f64>().sqrt();
        sigma *= ((cs / ds) * (psn / chi - 1.0)).exp();
        let hs = if psn / (1.0 - (1.0 - cs).powi(2)).sqrt() < (1.4 + 2.0 / (df + 1.0)) * chi { 1.0 } else { 0.0 };
        let b = hs * (cc * (2.0 - cc) * mueff).sqrt();
        for j in 0..d {
            pc[j] = (1.0 - cc) * pc[j] + b * yw[j];
            let rank: f64 = w.iter().enumerate().map(|(i, wi)| wi * pop[i].2[j] * pop[i].2[j]).sum();
            diag[j] = ((1.0 - c1 - cmu) * diag[j] + c1 * pc[j] * pc[j] + cmu * rank).max(1e-12);
        }
    }
    let (c, tl) = unpack(&best, k);
    (c, tl, best_f, evals)
}

// ---------------------------------------------------------------------------------------------- the window
fn planned_combos(c: &events::Combo, t0: f64) -> Vec<PlannedCombo> {
    c.links.iter().map(|l| PlannedCombo { t_star: t0 + l.t_star, t_moon: t0 + l.t_moon, dv: l.dv, q: l.q, beats: l.beats, bonus: l.bonus, from_mem: l.t_star < 0.0 }).collect()
}

fn combo_j(c: &events::Combo) -> serde_json::Value {
    // links: [t star, t moon, sun close_w, moon close_w, link dv, q, halves on a hit, bonus]; open: [t, sun close_w, on a hit]
    serde_json::json!({"bonus": r5(c.bonus), "links": c.links.iter().map(|l| serde_json::json!([r5(l.t_star), r5(l.t_moon), r5(l.w_sun), r5(l.w_moon), r5(l.dv), r5(l.q), l.beats, r5(l.bonus)])).collect::<Vec<_>>(),
                       "open": c.open.map(|o| serde_json::json!([r5(o.t), r5(o.w), o.beat]))})
}

fn r5(x: f64) -> f64 { (x * 1e5).round() / 1e5 }
/// the team's job state in a label (the snapshot's rank-1 look input; examples/combo_labels reads it back)
fn team_j(t: &crate::snap::Team) -> serde_json::Value {
    serde_json::json!({"racing": t.racing, "target": t.target, "mode": t.mode, "feed": t.feed, "farm": t.farm, "herd": t.herd,
        "ships": t.ships.iter().map(|s| serde_json::json!([s.name, jv(s.x), jv(s.v), s.laser, s.beam.map(jv)])).collect::<Vec<_>>(),
        "nukes": t.nukes.iter().map(|n| serde_json::json!([jv(n.x), jv(n.v), n.target, r5(n.age)])).collect::<Vec<_>>()})
}
/// the look readout of a flight: [factor, rank-1 framed share, rank-2 framed share]
fn look_j(l: &look::LookRes) -> serde_json::Value { serde_json::json!([r5(l.l), r5(l.r1), r5(l.r2)]) }
fn jv(v: V3) -> serde_json::Value { serde_json::json!([r5(v[0]), r5(v[1]), r5(v[2])]) }

pub fn plan(req: &Req) -> Rep {
    let t_start = Instant::now();
    let s = &req.snap;
    let Some(ship) = s.ship.clone() else {
        return Rep { id: req.id, plan: None, seeds: vec![], label: serde_json::Value::Null, summary: "no ship".into(), combos: vec![] };
    };
    let tr = predict(s, N);
    let bs = Basis::new(K, N, tr.h);
    let (xb, vb) = ballistic(&tr, ship.x, ship.v);
    let stage_r = stage_radius(&tr);
    let mem = req.combo.filter(|m| s.t - m.t_abs <= events::COMBO_CAP_S)
        .map(|m| events::Open { t: m.t_abs - s.t, w: m.w, beat: m.beat, dv_at: -m.dv });
    let fat_mem: Vec<events::Pass> = req.passes.iter()
        .filter_map(|(t, nm, w)| tr.names.iter().position(|x| x == nm).map(|b| events::Pass { t: t - s.t, body: b, w: *w }))
        .filter(|p| p.t <= 0.0 && p.t > -events::FATIGUE_KEEP_S).collect();
    let lk = look::build(s, &tr, &req.watch);
    let cx = Ctx { tr: &tr, bs: &bs, xb, vb, ship0: ship.clone(), hits: req.hits.clone(), stage_r, combo: mem, fat_mem, lk: &lk };
    // FATIGUE on the ballistic path: does coasting on run into a tired body?
    let bal_fat = events::fatigue_cost(&events::passes(&tr, &cx.xb, N), &cx.fat_mem).0;
    let t_pred = t_start.elapsed().as_secs_f64();
    // BEAM over the hits in time order: skip, or one candidate waypoint (mask = solve)
    // COMBO in the beam (a guide, like the guesses): open = (star pass step, its guessed close_w, delta-v before it, on
    // a hit -- beam waypoints sit on hits, so a planned star / moon flyby counts as a half on a hit)
    struct Node { wps: Vec<Wp>, gain: f64, cost: f64, c: Vec<V3>, open: Option<(usize, f64, f64, bool)> }
    let mut nodes = vec![Node { wps: vec![], gain: 0.0, cost: 0.0, c: vec![[0.0; 3]; K], open: mem.map(|m| (0, m.w, -m.dv_at, m.beat)) }];
    let mut n_cand = 0usize;
    let mut n_solve = 0usize;
    // COMBO reachability evidence: star-pass nodes, moon extensions tried after one, those that passed the mask
    let (mut n_star_nodes, mut n_combo_try, mut n_combo_ok) = (0usize, 0usize, 0usize);
    for (t, w) in &req.hits {
        let i = (t / DT).round() as usize;
        if i < 3 || i > N { continue; }
        let cs = cands(&cx, i);
        n_cand += cs.len();
        let mut next: Vec<Node> = Vec::with_capacity(nodes.len() * (cs.len() + 1));
        for nd in &nodes {
            for cd in &cs {
                if nd.wps.last().map(|l| cd[0].i <= l.i + 3).unwrap_or(false) { continue; }
                let mut wps = nd.wps.clone();
                wps.extend(cd.iter().cloned());
                let g = cd.iter().map(|x| x.guess).sum::<f64>();
                n_solve += 1;
                let tries = nd.open.is_some() && combo_wp(cd.last().unwrap(), tr.star);
                if tries { n_combo_try += 1; }
                if let Some(c) = solve(&cx, &wps) {
                    let cost = c.iter().map(|x| dot(*x, *x)).sum();
                    let last = cd.last().unwrap();
                    let (mut gain, mut open) = (nd.gain + w * g, nd.open);
                    if tries { n_combo_ok += 1; }
                    if last.kind == "close" && last.body == tr.star {
                        n_star_nodes += 1;
                        open = Some((last.i, last.guess, 0.0, true));
                    } else if let Some((i0, w0, dv0, b0)) = open.filter(|_| combo_wp(last, tr.star)) {
                        gain += events::combo_value(w0, last.guess, dv0 + spline_dv(&cx, &c, i0, last.i), b0 as u32 + 1);
                        open = None;
                    }
                    next.push(Node { wps, gain, cost, c, open });
                }
            }
        }
        next.extend(nodes.drain(..));
        next.sort_by(|a, b| b.gain.partial_cmp(&a.gain).unwrap().then(a.cost.partial_cmp(&b.cost).unwrap()));
        next.truncate(req.budget.beam);
        nodes = next;
    }
    let t_beam = t_start.elapsed().as_secs_f64();
    // seeds = the running plan's remaining waypoints, re-solved in this window
    let idx = |nm: &str| tr.names.iter().position(|x| x == nm);
    let mut seed_wps = vec![];
    for sd in &req.seeds {
        let t = sd.t_abs - s.t;
        let i = (t / DT).round() as i64;
        if i < 3 || i > N as i64 { continue; }
        let body = idx(&sd.body).unwrap_or(usize::MAX);
        let look = sd.look.as_deref().and_then(idx);
        if sd.look.is_some() && look.is_none() { continue; }
        seed_wps.push(Wp { i: i as usize, p: sd.p, look, guess: sd.guess, kind: sd.kind, body, body2: idx(&sd.body2).unwrap_or(usize::MAX) });
    }
    let mut finals: Vec<(Vec<Wp>, Vec<V3>, &'static str, Option<Burn>)> =
        nodes.iter().take(req.budget.top_exact).map(|n| (n.wps.clone(), n.c.clone(), "beam", None)).collect();
    if !seed_wps.is_empty() {
        if let Some(c) = solve(&cx, &seed_wps) { finals.push((seed_wps.clone(), c, "seed", None)); }
    }
    finals.push((vec![], vec![[0.0; 3]; K], "coast", None));
    for share in [1.0, 0.5] {
        if let Some(c) = settle(&cx, share) { finals.push((vec![], c, "settle", None)); }
    }
    // HOME (only when the ballistic path leaves the stage, or its coast would): the way back when no event is reachable
    if (0..=N).step_by(30).any(|i| stage_excess(&cx, i, cx.xb[i]) > 0.0) || coast_excess(&cx, N, cx.xb[N], cx.vb[N]) > 0.0 {
        for vr in HOME_VR {
            for i_dv in [Some(N / 3), None] {
                if let Some((c, b)) = home(&cx, vr, i_dv) { finals.push((vec![], c, "home", Some(b))); }
            }
        }
    }
    // FATIGUE's ways out (only while it bites on the ballistic path, or a star pass left a combo open): moon flybys at
    // free times -- not tied to a hit: the combo pays them -- and constant burns along / against the orbit
    let fat_on = bal_fat > 0.0 || mem.is_some();
    let mut n_free = 0usize;
    if fat_on {
        let mut free: Vec<(f64, Vec<Wp>, Vec<V3>)> = vec![];
        for q in [N / 4, N / 2, 3 * N / 4, N] {
            for cd in cands(&cx, q) {
                if cd.len() != 1 || cd[0].kind != "close" || cd[0].body == tr.star || cd[0].guess <= 0.0 { continue; }
                n_solve += 1;
                if let Some(c) = solve(&cx, &cd) {
                    let cost: f64 = c.iter().map(|x| dot(*x, *x)).sum();
                    free.push((cd[0].guess - 1e-3 * cost, cd, c));
                }
            }
        }
        free.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        for (_, w, c) in free.into_iter().take((req.budget.top_exact / 2).max(1)) { finals.push((w, c, "free", None)); n_free += 1; }
        for (mag, i_dv) in [(0.3, N / 3), (0.6, N / 3), (-0.3, N / 3)] {
            if let Some((c, b)) = leave(&cx, mag, i_dv) { finals.push((vec![], c, "leave", Some(b))); n_free += 1; }
        }
    }
    // the plan flying now, flown on from here: every new candidate pays the switch cost against it
    let mut exact = 0;
    let mut n_commit = 0usize;
    let kept: Option<Flight> = req.keep.as_ref().and_then(|k| {
        let off = (s.t - k.t0) / DT;
        if off >= 0.0 && off < (k.af.len() - 1) as f64 {
            // RINGBOX_PILOT_COMMIT_TAIL=1 (default): a kept plan stays committed over its whole window (the calmest);
            // 0 = only its originally PLANNED steps commit (re-plans more freely)
            n_commit = if commit_tail() { usize::MAX } else { (k.n_commit as f64 - off).max(0.0) as usize };
            Some(fly_keep(&cx, k, off))
        } else { None }
    });
    if kept.is_some() { exact += 1; }
    let sw = |f: &Flight| kept.as_ref().map(|k| SWITCH_W * deviation(f, k, n_commit)).unwrap_or(0.0);
    let mut best: Option<(Flight, Vec<Wp>, Vec<V3>, f64, &'static str, f64, Nv)> = None;
    let (mut n_exact_star, mut n_exact_combo) = (0usize, 0usize);
    // NOSE POLICY: a candidate that plans a BIG burn (no HOME / LEAVE: those ride their burn anyway) is flown twice --
    // nose on the interest look, and nose onto the burn axis for the burn
    // TWO JOBS: + the NEAR look schedule (Nv.near) for every candidate without a HOME / LEAVE burn
    let mut runs: Vec<(Vec<Wp>, Vec<V3>, &'static str, Option<Burn>, Nv)> = vec![];
    for (wps, c, from, burn) in finals {
        let two = burn_nose_on() && burn.is_none() && peak_thrust(&cx, &c) > BURN_LO;
        if two { runs.push((wps.clone(), c.clone(), from, None, Nv { bn: true, near: false })); }
        if look::look_on() && burn.is_none() { runs.push((wps.clone(), c.clone(), from, None, Nv { bn: false, near: true })); }
        runs.push((wps, c, from, burn, Nv::default()));
    }
    let (mut n_bn, mut n_near) = (0usize, 0usize);
    for (wps, c, from, burn, bn) in runs {
        if bn.bn { n_bn += 1; }
        if bn.near { n_near += 1; }
        let f = fly_b(&cx, &c, &wps, T_LOOK0, burn, bn);
        exact += 1;
        if !f.combo.opened.is_empty() { n_exact_star += 1; }
        if !f.combo.links.is_empty() { n_exact_combo += 1; }
        let adj = f.score - sw(&f);
        if dbg() {
            if let Some(b) = burn {
                let want = c[0];
                let del: V3 = f.af.iter().take(b.i_end).fold([0.0; 3], |acc, x| axpy(acc, tr.h, *x));
                let ang: Vec<String> = (0..=b.i_end.min(f.fws.len() - 1)).step_by(30).map(|i| format!("{:.0}", angle(f.fws[i], b.dir).to_degrees())).collect();
                eprintln!("    burn |a| {:.2} steps {} want dv {:.2} delivered {:.2} along {:.2} | nose-burn deg {}", norm(want), b.i_end,
                          norm(want) * b.i_end as f64 * tr.h, norm(del), dot(del, unit(want)), ang.join(" "));
            }
            eprintln!("  final {from:7} score {:.4} landed {:.3} stage {:.4} r_end {:.2} wreck {:?} escape {} sw {:.4}", f.score, f.landed, f.stage,
                      f.r_end, f.wreck, f.escape, sw(&f));
        }
        if best.as_ref().map(|b| adj > b.5).unwrap_or(true) { best = Some((f, wps, c, T_LOOK0, from, adj, bn)); }
    }
    let (bf, bw, bc, _, from, badj, bnose) = best.unwrap();
    let beam_score = bf.score;
    let t_exact = t_start.elapsed().as_secs_f64();
    // CMA polish of the winner (only when it has something to polish), on score - switch cost
    let (mut fl, mut c, mut tl, mut evals, mut adj) = (bf, bc.clone(), T_LOOK0, 0, badj);
    if !bw.is_empty() && req.budget.cma_gens > 0 {
        let (c2, tl2, f2, ev) = cma(&cx, &bc, &bw, T_LOOK0, req.budget.cma_gens, req.budget.cma_lam,
                                    req.id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5, badj, kept.as_ref().map(|k| (k, n_commit)), bnose);
        evals = ev;
        if f2 > badj {
            fl = fly_b(&cx, &c2, &bw, tl2, None, bnose);
            c = c2;
            tl = tl2;
            adj = f2;
        }
    }
    let switch_cost = sw(&fl);
    if kept.as_ref().map(|kf| kf.score >= adj).unwrap_or(false) {
        {
            let kf = kept.as_ref().unwrap();
            // KEEP wins: the running plan goes on unchanged
            let t_all = t_start.elapsed().as_secs_f64();
            let summary = format!("{} hits, KEEP the running plan: landed {:.3} combo {:.3} fatigue {:.3} stage {:.3} r_end {:.2} (best new {:.3} - switch {:.3}), {:.1} ms",
                                  req.hits.len(), kf.landed, kf.combo.bonus, kf.fatigue, kf.stage, kf.r_end, fl.score, switch_cost, t_all * 1e3);
            let label = serde_json::json!({"v": 1, "id": req.id, "t": s.t, "keep": true,
                "score": {"total": r5(kf.score), "landed": r5(kf.landed), "stage": r5(kf.stage), "r_end": r5(kf.r_end), "stage_r": r5(stage_r),
                          "best_new": r5(fl.score), "switch_cost": r5(switch_cost), "combo": combo_j(&kf.combo),
                          "fatigue": r5(kf.fatigue), "fat_max": r5(kf.fat_max), "passes": kf.passes.len(), "burn_share": r5(kf.burn_share),
                          "look": look_j(&kf.look), "best_new_look": look_j(&fl.look)},
                "work": {"cand": n_cand, "solve": n_solve, "exact": exact, "cma_evals": evals, "combo": [n_star_nodes, n_combo_try, n_combo_ok, n_exact_star, n_exact_combo],
                         "fatigue": [r5(bal_fat), cx.fat_mem.len(), n_free], "ms": [r5(t_pred * 1e3), r5((t_beam - t_pred) * 1e3), r5((t_exact - t_beam) * 1e3), r5((t_all - t_exact) * 1e3)]}});
            // the same flight, re-anchored at now: its horizon refreshes (the kept reference + its coasting tail)
            let kf = kept.unwrap();
            let combos = planned_combos(&kf.combo, s.t);
            let plan = Plan { t0: s.t, xs: kf.xs, vs: kf.vs, af: kf.af, aim: kf.aim, score: kf.score, n_commit };
            return Rep { id: req.id, plan: Some(plan), seeds: req.seeds.clone(), label, summary, combos };
        }
    }
    let t_all = t_start.elapsed().as_secs_f64();
    // label (stage-2 training row) + the plan
    let evs_j: Vec<serde_json::Value> = fl.evs.iter().map(|e| serde_json::json!([r5(e.t), e.kind.name(), r5(e.w),
        if e.a == usize::MAX { "".into() } else { tr.names[e.a].clone() }, if e.b == usize::MAX { "".into() } else { tr.names[e.b].clone() }, r5(e.d)])).collect();
    let landed_j: Vec<serde_json::Value> = fl.pairs.iter().map(|(h, e)| serde_json::json!([*h, *e])).collect();
    let nm = |k: usize| if k == usize::MAX { String::new() } else { tr.names[k].clone() };
    let label = serde_json::json!({
        "v": 1, "id": req.id, "t": s.t, "su_per_s": s.su_per_s, "star_mode": s.star_mode, "src": req.src,
        "bodies": s.bodies.iter().map(|b| serde_json::json!([b.name, jv(b.x), jv(b.v), b.m, b.r])).collect::<Vec<_>>(),
        "team": team_j(&s.team),
        "ship": {"x": jv(ship.x), "v": jv(ship.v), "fw": jv(ship.fw), "rt": jv(ship.rt), "up": jv(ship.up), "om": jv(ship.om),
                 "boost_left": r5((ship.boost_until - ship.now).max(0.0)), "boost_cool": r5((ship.boost_t + BOOST_COOL - ship.now).max(0.0))},
        "hits": req.hits.iter().map(|(t, w)| serde_json::json!([r5(*t), r5(*w)])).collect::<Vec<_>>(),
        "winner": {"from": from, "wps": bw.iter().map(|w| serde_json::json!([r5(w.i as f64 * DT), w.kind, nm(w.body), nm(w.body2), jv(w.p), w.look.map(nm)])).collect::<Vec<_>>(),
                   "c": c.iter().map(|x| jv(*x)).collect::<Vec<_>>(), "t_look": r5(tl), "k": K, "h_s": H_S, "burn_nose": bnose.bn, "near_nose": bnose.near},
        "score": {"total": r5(fl.score), "landed": r5(fl.landed), "beam": r5(beam_score), "switch_cost": r5(switch_cost), "kept_total": kept.as_ref().map(|k| r5(k.score)), "wreck": fl.wreck.map(|w| r5(w as f64 * DT)), "escape": fl.escape, "soft": r5(fl.soft),
                  "stage": r5(fl.stage), "r_end": r5(fl.r_end), "stage_r": r5(stage_r), "combo": combo_j(&fl.combo),
                  "combo_mem": mem.map(|m| serde_json::json!([r5(m.t), r5(m.w), m.beat, r5(-m.dv_at)])),
                  "min_d": r5(fl.min_d), "events": evs_j, "landed_pairs": landed_j,
                  "fatigue": r5(fl.fatigue), "fat_max": r5(fl.fat_max), "burn_share": r5(fl.burn_share), "look": look_j(&fl.look),
                  "targets": lk.tg.iter().map(|t| serde_json::json!([t.id, t.rank as u8, r5(t.w0), t.on.iter().filter(|x| **x).count()])).collect::<Vec<_>>(),
                  "passes": fl.passes.iter().map(|p| serde_json::json!([r5(p.t), nm(p.body), r5(p.w)])).collect::<Vec<_>>(),
                  "fat_mem": cx.fat_mem.iter().map(|p| serde_json::json!([r5(p.t), nm(p.body), r5(p.w)])).collect::<Vec<_>>()},
        "work": {"cand": n_cand, "solve": n_solve, "exact": exact, "cma_evals": evals, "combo": [n_star_nodes, n_combo_try, n_combo_ok, n_exact_star, n_exact_combo],
                 "fatigue": [r5(bal_fat), cx.fat_mem.len(), n_free], "burn_nose_runs": n_bn, "near_nose_runs": n_near,
                 "ms": [r5(t_pred * 1e3), r5((t_beam - t_pred) * 1e3), r5((t_exact - t_beam) * 1e3), r5((t_all - t_exact) * 1e3)]},
    });
    let summary = format!("{} hits, plan from {from}{}: {} wps, landed {:.3} combo {:.3} x look {:.2} fatigue {:.3} (beam {:.3}), stage {:.3} r_end {:.2}/{:.2}, wreck {} escape {}, min surface d {:.3}, {:.1} ms",
                          req.hits.len(), if bnose.bn { " (burn nose)" } else if bnose.near { " (near look)" } else { "" }, bw.len(), fl.landed, fl.combo.bonus, fl.look.l, fl.fatigue, beam_score, fl.stage, fl.r_end, stage_r, fl.wreck.is_some(), fl.escape, fl.min_d, t_all * 1e3);
    let seeds = bw.iter().map(|w| Seed {
        t_abs: s.t + w.i as f64 * DT, p: w.p, look: w.look.map(nm), guess: w.guess, kind: w.kind, body: nm(w.body), body2: nm(w.body2),
    }).collect();
    let n_full = fl.af.len();
    let combos = planned_combos(&fl.combo, s.t);
    let plan = Plan { t0: s.t, xs: fl.xs, vs: fl.vs, af: fl.af, aim: fl.aim, score: fl.score, n_commit: n_full };
    Rep { id: req.id, plan: Some(plan), seeds, label, summary, combos }
}
