//! The hole world's rails: binary_hole_music_res.mp/bh_ephemeris.py, of which the phone's orrery_ephemeris.py
//! (md5 56374fe6...) is a verbatim copy minus CAM_R_MAX -- the part the PILOT uses: bodyCalc, bodyRadius,
//! visible_bodies, home_quat, constants. GLSL math verbatim, f64 like Python (libm sin / cos / asin / sqrt).

pub const TAU: f64 = 6.283185307179586;
pub const DEG: f64 = std::f64::consts::PI / 180.0;
pub const TU_S: f64 = 60.0;
pub const RS_W: f64 = 0.019;
pub const SHADOW_RS: f64 = 2.6;
pub const CAM_D_MAX: f64 = 6.0;
pub const CYCLE_TU: f64 = 720.0;

const N_STAR: usize = 2;
const ST_R: [f64; 2] = [0.011, 0.050];
const ST_A: [f64; 2] = [0.36, 0.91];
const ST_E: [f64; 2] = [0.05, 0.04];
const ST_TURNS: [f64; 2] = [544.0, 34.0];
const ST_PERI: [f64; 2] = [-10.0, 0.0];
const ST_INC: [f64; 2] = [0.0, 8.0];
const ST_NODE: [f64; 2] = [0.0, -10.0];
const ST_PH: [f64; 2] = [0.0, 0.0];
const SYS_I: [f64; 2] = [12.0, 30.0];
const SYS_NODE: [f64; 2] = [0.0, 110.0];

const N_PL: usize = 10;
const PL_HOST: [usize; 10] = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1];
const PL_A: [f64; 10] = [0.038, 0.070, 0.106, 0.135, 0.200, 0.282, 0.165, 0.080, 0.112, 0.112];
const PL_E: [f64; 10] = [0.10, 0.04, 0.06, 0.04, 0.02, 0.02, 0.015, 0.02, 0.0, 0.0];
const PL_I: [f64; 10] = [4.0, -3.0, 6.0, 5.0, -5.0, -7.0, 3.0, -4.0, 1.5, 1.5];
const PL_O: [f64; 10] = [30.0, 200.0, 300.0, 40.0, 170.0, 330.0, 250.0, 80.0, 20.0, 20.0];
const PL_W: [f64; 10] = [80.0, 10.0, 250.0, 100.0, 200.0, 330.0, 40.0, 300.0, 0.0, 0.0];
const PL_WDOT: [f64; 10] = [9.0, 6.0, 4.0, 3.0, 2.0, 1.5, 3.0, 6.0, 0.0, 0.0];
const PL_PH: [f64; 10] = [0.10, 0.60, 0.30, 0.50, 0.85, 0.60, 0.20, 0.45, 0.0, 0.0];
const PL_TURNS: [f64; 10] = [15232.0, 7616.0, 3320.0, 2310.0, 1281.0, 765.0, 1081.0, 3203.0, 1934.0, 1934.0];
const BODY_SCALE: f64 = 0.55;
const PL_R0: [f64; 10] = [0.0048, 0.0072, 0.0060, 0.0052, 0.0128, 0.0104, 0.0130, 0.0062, 0.0045, 0.0040];
const PL_TILT: [f64; 10] = [5.0, 23.0, 25.0, 12.0, 27.0, 82.0, 3.0, 40.0, 10.0, 18.0];
const PL_AZ: [f64; 10] = [0.0, 60.0, 200.0, 60.0, 150.0, 240.0, 0.0, 20.0, 90.0, 200.0];
const PL_ON: [bool; 10] = [true, true, false, true, true, true, true, false, true, true];

const N_MOON: usize = 8;
const MO_HOST: [usize; 8] = [1, 4, 4, 4, 5, 6, 6, 6];
const MO_D0: [f64; 8] = [0.016, 0.028, 0.035, 0.042, 0.020, 0.029, 0.034, 0.040];
const MO_RAD0: [f64; 8] = [0.0018, 0.0022, 0.0019, 0.0026, 0.0019, 0.0024, 0.0021, 0.0027];
const MO_PH: [f64; 8] = [0.0, 0.0, 0.33, 0.66, 0.5, 0.0, 0.33, 0.66];
const MO_TURNS: [f64; 8] = [3808.0, 2856.0, 1904.0, 1428.0, 4080.0, 2912.0, 2184.0, 1456.0];
const MO_ON: [bool; 8] = [true, true, true, false, true, true, true, false];

const N_TRO: usize = 3;
const TR_HOST: [usize; 3] = [2, 6, 6];
const TR_SIGN: [f64; 3] = [1.0, 1.0, -1.0];
const TR_RAD0: [f64; 3] = [0.0030, 0.0036, 0.0032];
const TR_ON: [bool; 3] = [false, true, true];

const HS_K1: usize = 8;
const HS_K2: usize = 9;
const HS_A: f64 = 0.112;
const HS_AMP: f64 = 70.0;
const HS_P: f64 = 4.0;
const HS_RND: f64 = 0.985;
const HS_PH: f64 = 0.30;

const B_PL: usize = N_STAR;
const B_MO: usize = N_STAR + N_PL;
const B_TR: usize = N_STAR + N_PL + N_MOON;
pub const N_BODY: usize = N_STAR + N_PL + N_MOON + N_TRO;
pub const HOLE: usize = N_BODY;
pub const HOLE_R: f64 = SHADOW_RS * RS_W;
/// bh_ephemeris.py only (2026-11-17): the pilot camera ceiling, 76 Rs from the hole.
pub const CAM_R_MAX: f64 = 76.0 * RS_W;
const SEAT_D: f64 = 0.40;
const SEAT_ELEV_DEG: f64 = 1.5;

pub const NAMES: [&str; N_BODY + 3] = [
    "white_dwarf", "red_dwarf",
    "cinder", "tide", "ochre", "rust", "saturn", "glacier", "jove", "halo", "castor", "pollux",
    "moon_tide_1", "moon_saturn_1", "moon_saturn_2", "moon_saturn_3",
    "moon_glacier_1", "moon_jove_1", "moon_jove_2", "moon_jove_3",
    "trojan_ochre_l4", "trojan_jove_l4", "trojan_jove_l5",
    "hole", "cp_white_dwarf", "cp_red_dwarf",
];

pub type V3 = [f64; 3];

fn pl_r(k: usize) -> f64 { PL_R0[k] * BODY_SCALE }
fn mo_d(m: usize) -> f64 { MO_D0[m] * BODY_SCALE }
fn mo_rad(m: usize) -> f64 { MO_RAD0[m] * BODY_SCALE }
fn tr_rad(t: usize) -> f64 { TR_RAD0[t] * BODY_SCALE }

fn rot_xv(v: V3, a: f64) -> V3 {
    let (c, s) = (a.cos(), a.sin());
    [v[0], c * v[1] - s * v[2], s * v[1] + c * v[2]]
}

fn rot_yv(v: V3, a: f64) -> V3 {
    let (c, s) = (a.cos(), a.sin());
    [c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]]
}

fn kepler_e(m: f64, e: f64) -> f64 {
    let mut ee = m;
    for _ in 0..6 {
        ee -= (ee - e * ee.sin() - m) / (1.0 - e * ee.cos());
    }
    ee
}

fn ellipse(a: f64, e: f64, m: f64) -> V3 {
    let ee = kepler_e(m, e);
    [a * (ee.cos() - e), 0.0, a * (1.0 - e * e).sqrt() * ee.sin()]
}

fn frame_r(v: V3, node: f64, inc: f64, peri: f64) -> V3 {
    rot_yv(rot_xv(rot_yv(v, peri), inc), node)
}

fn sys_r(s: usize, v: V3) -> V3 {
    rot_yv(rot_xv(v, SYS_I[s] * DEG), SYS_NODE[s] * DEG)
}

pub fn star_pos(s: usize, t: f64) -> V3 {
    let n = TAU * ST_TURNS[s] / CYCLE_TU;
    frame_r(ellipse(ST_A[s], ST_E[s], n * t + TAU * ST_PH[s]), ST_NODE[s] * DEG, ST_INC[s] * DEG, ST_PERI[s] * DEG)
}

fn horseshoe(k: usize, t: f64) -> (f64, f64) {
    let n0 = TAU * PL_TURNS[HS_K1] / CYCLE_TU;
    let psi = TAU * (t / HS_P + HS_PH);
    let (s, c) = (psi.sin(), psi.cos());
    let amp = HS_AMP * DEG * (2.0 / std::f64::consts::PI);
    let phi = amp * (HS_RND * s).asin();
    let dphi = amp * HS_RND * c / (1.0 - HS_RND * HS_RND * s * s).sqrt() * (TAU / HS_P);
    let sgn = if k == HS_K1 { 1.0 } else { -1.0 };
    let r = HS_A - (2.0 / 3.0) * HS_A * sgn * dphi / n0;
    let lam = n0 * t + sgn * phi + if k == HS_K1 { 0.0 } else { std::f64::consts::PI };
    (r, lam)
}

fn planet_rel(k: usize, t: f64, lead: f64) -> V3 {
    let (mut a, mut e) = (PL_A[k], PL_E[k]);
    let n = TAU * PL_TURNS[k] / CYCLE_TU;
    let mut m = n * t + TAU * PL_PH[k];
    if k == HS_K1 || k == HS_K2 {
        let (aa, mm) = horseshoe(k, t);
        a = aa;
        m = mm;
        e = 0.0;
    }
    let v = ellipse(a, e, m + lead);
    sys_r(PL_HOST[k], frame_r(v, PL_O[k] * DEG, PL_I[k] * DEG, (PL_W[k] + PL_WDOT[k] * t) * DEG))
}

fn planet_pos(k: usize, t: f64) -> V3 {
    let s = star_pos(PL_HOST[k], t);
    let p = planet_rel(k, t, 0.0);
    [s[0] + p[0], s[1] + p[1], s[2] + p[2]]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn norm(a: V3) -> f64 { dot(a, a).sqrt() }
fn unit(a: V3) -> V3 {
    let n = norm(a);
    if n > 1e-12 { [a[0] / n, a[1] / n, a[2] / n] } else { [0.0, 0.0, 1.0] }
}

fn spin_axis(k: usize) -> V3 {
    let v = rot_xv([0.0, 1.0, 0.0], PL_TILT[k] * DEG);
    sys_r(PL_HOST[k], rot_yv(v, PL_AZ[k] * DEG))
}

fn axis_basis(ax: V3) -> (V3, V3) {
    let rf = if ax[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let u = cross(ax, rf);
    let nu = norm(u);
    let u = [u[0] / nu, u[1] / nu, u[2] / nu];
    (u, cross(ax, u))
}

fn moon_angle(m: usize, t: f64) -> f64 {
    TAU * MO_TURNS[m] / CYCLE_TU * t + TAU * MO_PH[m]
}

fn moon_pos(m: usize, t: f64) -> V3 {
    let h = MO_HOST[m];
    let (u, v) = axis_basis(spin_axis(h));
    let th = moon_angle(m, t);
    let p = planet_pos(h, t);
    let (c, s) = (th.cos(), th.sin());
    let d = mo_d(m);
    [p[0] + d * (c * u[0] + s * v[0]), p[1] + d * (c * u[1] + s * v[1]), p[2] + d * (c * u[2] + s * v[2])]
}

pub fn body_on(i: usize) -> bool {
    if i < B_PL {
        return true;
    }
    if i < B_MO {
        return PL_ON[i - B_PL];
    }
    if i < B_TR {
        let m = i - B_MO;
        return MO_ON[m] && PL_ON[MO_HOST[m]];
    }
    let tr = i - B_TR;
    TR_ON[tr] && PL_ON[TR_HOST[tr]]
}

fn body_calc_on(i: usize, t: f64) -> [f64; 4] {
    if i < B_PL {
        let p = star_pos(i, t);
        return [p[0], p[1], p[2], ST_R[i]];
    }
    if i < B_MO {
        let k = i - B_PL;
        let p = planet_pos(k, t);
        return [p[0], p[1], p[2], pl_r(k)];
    }
    if i < B_TR {
        let m = i - B_MO;
        let p = moon_pos(m, t);
        return [p[0], p[1], p[2], mo_rad(m)];
    }
    let tr = i - B_TR;
    let k = TR_HOST[tr];
    let s = star_pos(PL_HOST[k], t);
    let p = planet_rel(k, t, TR_SIGN[tr] * TAU / 6.0);
    [s[0] + p[0], s[1] + p[1], s[2] + p[2], tr_rad(tr)]
}

fn seat_pos(k: usize, t: f64) -> V3 {
    let p = star_pos(k, t);
    let u = unit(p);
    let e = SEAT_ELEV_DEG * DEG;
    [-SEAT_D * u[0] * e.cos(), SEAT_D * e.sin(), -SEAT_D * u[2] * e.cos()]
}

/// (x, y, z, radius) of body i at world time t (tu).
pub fn body_calc(i: usize, t: f64) -> [f64; 4] {
    if i == HOLE {
        return [0.0, 0.0, 0.0, HOLE_R];
    }
    if i > HOLE {
        let p = seat_pos(i - HOLE - 1, t);
        return [p[0], p[1], p[2], 0.0];
    }
    let b = body_calc_on(i, t);
    if !body_on(i) {
        return [b[0], b[1], b[2], 0.0];
    }
    b
}

pub fn body_radius(i: usize) -> f64 {
    if i == HOLE {
        return HOLE_R;
    }
    if i > HOLE || !body_on(i) {
        return 0.0;
    }
    body_calc_on(i, 0.0)[3]
}

pub fn visible_bodies() -> Vec<usize> {
    (0..N_BODY).filter(|&i| body_on(i)).collect()
}

pub fn home_quat() -> [f64; 4] {
    crate::pose::qmul(
        crate::pose::qaxis([0.0, 0.0, 1.0], 0.5 * std::f64::consts::PI),
        crate::pose::qaxis([1.0, 0.0, 0.0], 6.0 * DEG),
    )
}
