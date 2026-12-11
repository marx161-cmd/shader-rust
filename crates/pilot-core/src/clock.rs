//! pilot/driver.py's clocks and path evaluation: clock_ease, LagClock, ClockKnots (+ clock_slopes), KnotEval, Retimed.
//! Scalar versions of the numpy code, same operation order.
use crate::pose::{self, V3};

pub const RATE_LO: f64 = 0.25;
pub const RATE_HI: f64 = 20.0;
pub const SEESAW: f64 = 1.5;
pub const CLOCK_TAU: f64 = 0.15;
const EASE_TERMS: i32 = 8;
const RATE_EPS: f64 = 1e-9;
pub const DROP_LO: f64 = 0.85;
pub const DROP_HI: f64 = 1.15;
pub const KNOT_DT: f64 = 0.25;

fn sign(x: f64) -> f64 {
    if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else if x == 0.0 { 0.0 } else { f64::NAN }
}

/// numpy searchsorted on a sorted slice; right = side "right".
pub fn searchsorted(a: &[f64], x: f64, right: bool) -> usize {
    let (mut lo, mut hi) = (0usize, a.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        let go = if right { a[mid] <= x } else { a[mid] < x };
        if go { lo = mid + 1 } else { hi = mid }
    }
    lo
}

fn clipi(i: isize, lo: isize, hi: isize) -> usize {
    i.max(lo).min(hi).max(0) as usize
}

/// -> (W, r): world seconds covered after u real s and the rate at u (log-rate lag r_s -> r_t).
pub fn clock_ease(r_s: f64, r_t: f64, u: f64, seesaw: f64, ta: f64) -> (f64, f64) {
    let (ls, lt) = (r_s.ln(), r_t.ln());
    let d = lt - ls;
    let (ad, sg) = (d.abs(), sign(d));
    let dl = seesaw * ta;
    let x1 = (ad - dl).max(0.0) / seesaw;
    let uu = u.max(0.0);
    let u1 = uu.min(x1);
    let a = sg * seesaw * u1;
    let small = a.abs() < 1e-9;
    let a_s = if small { 1.0 } else { a };
    let w1 = r_s * u1 * if small { 1.0 + 0.5 * a } else { a_s.exp_m1() / a_s };
    let v = uu - u1;
    let c = -sg * ad.min(dl * 1.0);
    let (mut acc, mut cn) = (v * 1.0, 1.0);
    for n in 1..=EASE_TERMS {
        let nf = n as f64;
        cn = cn * c / nf;
        acc = acc + cn * ta * -(-nf * v / ta).exp_m1() / nf;
    }
    let w = w1 + r_t * acc;
    let r = if uu <= x1 { r_s * a.exp() } else { r_t * (c * (-v / ta).exp()).exp() };
    (w, r)
}

pub fn ease_step(r: f64, r_t: f64, dt: f64) -> (f64, f64) {
    clock_ease(r, r_t, dt, SEESAW, CLOCK_TAU)
}

/// lifted/warp.py _slopes (Fritsch-Butland).
pub fn slopes(bs: &[f64], ts: &[f64]) -> Vec<f64> {
    let n = bs.len();
    let h: Vec<f64> = (0..n - 1).map(|i| bs[i + 1] - bs[i]).collect();
    let delta: Vec<f64> = (0..n - 1).map(|i| (ts[i + 1] - ts[i]) / h[i]).collect();
    let mut d = vec![0.0; n];
    if n == 2 {
        d[0] = delta[0];
        d[1] = delta[0];
        return d;
    }
    for i in 1..n - 1 {
        if delta[i - 1] * delta[i] <= 0.0 {
            d[i] = 0.0;
        } else {
            let w1 = 2.0 * h[i] + h[i - 1];
            let w2 = h[i] + 2.0 * h[i - 1];
            d[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i]);
        }
    }
    d[0] = delta[0];
    d[n - 1] = delta[n - 2];
    d
}

fn seg_extrema(dl: f64, dr: f64, sec: f64) -> (f64, f64) {
    let (a, b) = (dl - sec, dr - sec);
    let (aa, bb) = (3.0 * (a + b), -(4.0 * a + 2.0 * b));
    let (mut lo, mut hi) = (a.min(b), a.max(b));
    let sv = -bb / (2.0 * aa);
    let inside = aa.abs() > 1e-15 && sv > 0.0 && sv < 1.0;
    let gv = if inside { aa * sv * sv + bb * sv + a } else { 0.0 };
    if inside {
        lo = lo.min(gv);
        hi = hi.max(gv);
    }
    (sec + lo, sec + hi)
}

fn first_leg_interval(d0: f64, sec: f64, lo: f64, hi: f64) -> (f64, f64) {
    let a = d0 - sec;
    let (mut b_lo, mut b_hi) = (f64::NEG_INFINITY, f64::INFINITY);
    let mut bad = false;
    for k in 0..129 {
        let s = if k == 128 { 1.0 } else { k as f64 * (1.0 / 128.0) };
        let p = 3.0 * s * s - 4.0 * s + 1.0;
        let r = 3.0 * s * s - 2.0 * s;
        let base = sec + a * p;
        let (up, dn) = (hi - base, lo - base);
        let (neg, pos) = (r < -1e-9, r > 1e-9);
        let l = if neg { up / r } else if pos { dn / r } else { f64::NEG_INFINITY };
        let h = if neg { dn / r } else if pos { up / r } else { f64::INFINITY };
        b_lo = np_max(b_lo, l);
        b_hi = np_min(b_hi, h);
        if !(neg || pos) && (base < lo - 1e-9 || base > hi + 1e-9) {
            bad = true;
        }
    }
    let m = 0.02 * (b_hi - b_lo).max(0.0);
    b_lo += m;
    b_hi -= m;
    if bad || sec < lo || sec > hi {
        b_lo = f64::INFINITY;
    }
    (b_lo, b_hi)
}

fn np_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}
fn np_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }
}

fn seg_bad(dl: f64, dr: f64, s: f64, lo: f64, hi: f64) -> bool {
    let (qlo, qhi) = seg_extrema(dl, dr, s);
    qlo < lo - RATE_EPS || qhi > hi + RATE_EPS
}

fn pull(dl: f64, dr: f64, s: f64, lo: f64, hi: f64) -> (f64, f64) {
    let (qlo, qhi) = seg_extrema(dl, dr, s);
    let (gmax, gmin) = (qhi - s, qlo - s);
    let mut lam: f64 = 1.0;
    if gmax > 1e-15 && qhi > hi {
        lam = lam.min((hi - s).max(0.0) / gmax);
    }
    if gmin < -1e-15 && qlo < lo {
        lam = lam.min((s - lo).max(0.0) / -gmin);
    }
    let lam = (lam * (1.0 - 1e-9)).max(0.0);
    (s + lam * (dl - s), s + lam * (dr - s))
}

fn fit_first(dl: f64, dr: f64, s: f64, lo: f64, hi: f64) -> Option<f64> {
    let (b_lo, b_hi) = first_leg_interval(dl, s, lo, hi);
    if !(b_lo <= b_hi) {
        return None;
    }
    let b = (dr - s).max(b_lo).min(b_hi);
    if seg_bad(dl, s + b, s, lo, hi) { None } else { Some(s + b) }
}

/// driver.clock_slopes -> (dl, dr) per segment.
pub fn clock_slopes(t: &[f64], w: &[f64], d0: Option<f64>) -> (Vec<f64>, Vec<f64>) {
    let (lo, hi) = (RATE_LO, RATE_HI);
    let n = t.len();
    let sec: Vec<f64> = (0..n - 1).map(|i| (w[i + 1] - w[i]) / (t[i + 1] - t[i]).max(1e-12)).collect();
    let mut d = if n > 2 { slopes(t, w) } else { vec![sec[0], sec[0]] };
    let fixed = d0.is_some();
    if let Some(v) = d0 {
        d[0] = v;
    }
    for _ in 0..8 {
        let bb: Vec<usize> = (0..n - 1).filter(|&i| seg_bad(d[i], d[i + 1], sec[i], lo, hi)).collect();
        if bb.is_empty() {
            return (d[..n - 1].to_vec(), d[1..].to_vec());
        }
        for i in bb {
            if !seg_bad(d[i], d[i + 1], sec[i], lo, hi) {
                continue;
            }
            if i == 0 && fixed {
                if let Some(e) = fit_first(d[0], d[1], sec[0], lo, hi) {
                    d[1] = e;
                    continue;
                }
            }
            let (a, b) = pull(d[i], d[i + 1], sec[i], lo, hi);
            d[i] = a;
            d[i + 1] = b;
        }
    }
    let mut dl = d[..n - 1].to_vec();
    let mut dr = d[1..].to_vec();
    let bads: Vec<usize> = (0..n - 1).filter(|&i| seg_bad(dl[i], dr[i], sec[i], lo, hi)).collect();
    for i in bads {
        let e = if i == 0 && fixed { fit_first(dl[0], dr[0], sec[0], lo, hi) } else { None };
        if let Some(e) = e {
            dr[0] = e;
        } else {
            let (a, b) = pull(dl[i], dr[i], sec[i], lo, hi);
            dl[i] = a;
            dr[i] = b;
        }
    }
    (dl, dr)
}

pub struct Piece {
    t: Vec<f64>,
    w: Vec<f64>,
    dl: Vec<f64>,
    dr: Vec<f64>,
}

pub struct ClockKnots {
    pieces: Vec<Piece>,
    starts: Vec<f64>,
}

impl ClockKnots {
    /// rows (K, ncol) with ncol 2 or 3.
    pub fn new(rows: &[Vec<f64>], rate0: Option<f64>, split: bool) -> ClockKnots {
        let k = rows.len();
        let t: Vec<f64> = rows.iter().map(|r| r[0]).collect();
        let w: Vec<f64> = rows.iter().map(|r| r[1]).collect();
        let cuts: Vec<usize> = if split {
            let mut c = vec![0];
            if rows[0].len() == 3 {
                for i in 1..k.saturating_sub(1) {
                    if rows[i][2] > 0.5 {
                        c.push(i);
                    }
                }
            } else {
                let sec: Vec<f64> = (0..k - 1).map(|i| (w[i + 1] - w[i]) / (t[i + 1] - t[i]).max(1e-12)).collect();
                for i in 1..k.saturating_sub(1) {
                    if sec[i - 1] > DROP_HI && DROP_LO <= sec[i] && sec[i] <= DROP_HI {
                        c.push(i);
                    }
                }
            }
            c.push(k - 1);
            c
        } else {
            vec![0, k - 1]
        };
        let mut pieces = Vec::new();
        for (j, win) in cuts.windows(2).enumerate() {
            let (c0, c1) = (win[0], win[1]);
            let pt = t[c0..=c1].to_vec();
            let pw = w[c0..=c1].to_vec();
            let (dl, dr) = clock_slopes(&pt, &pw, if j == 0 { rate0 } else { None });
            pieces.push(Piece { t: pt, w: pw, dl, dr });
        }
        let starts = pieces.iter().map(|p| p.t[0]).collect();
        ClockKnots { pieces, starts }
    }

    pub fn at(&self, x: f64) -> (f64, f64) {
        let np = self.pieces.len() as isize;
        let pi = clipi(searchsorted(&self.starts, x + 1e-12, true) as isize - 1, 0, np - 1);
        let p = &self.pieces[pi];
        let (bt, bw, dl, dr) = (&p.t, &p.w, &p.dl, &p.dr);
        let m = bt.len();
        let i = clipi(searchsorted(bt, x, true) as isize - 1, 0, m as isize - 2);
        let h = bt[i + 1] - bt[i];
        let s = ((x - bt[i]) / h).max(0.0).min(1.0);
        let (s2, s3) = (s * s, s * s * s);
        let tv = (2.0 * s3 - 3.0 * s2 + 1.0) * bw[i] + (s3 - 2.0 * s2 + s) * h * dl[i] + (-2.0 * s3 + 3.0 * s2) * bw[i + 1]
            + (s3 - s2) * h * dr[i];
        let rv = ((6.0 * s2 - 6.0 * s) * bw[i] + (-6.0 * s2 + 6.0 * s) * bw[i + 1]) / h + (3.0 * s2 - 4.0 * s + 1.0) * dl[i]
            + (3.0 * s2 - 2.0 * s) * dr[i];
        let nd = dl.len();
        if x < bt[0] {
            (bw[0] + (x - bt[0]) * dl[0], dl[0])
        } else if x > bt[m - 1] {
            (bw[m - 1] + (x - bt[m - 1]) * dr[nd - 1], dr[nd - 1])
        } else {
            (tv, rv)
        }
    }
}

pub struct LagClock {
    t: Vec<f64>,
    w: Vec<f64>,
    rs: Vec<f64>,
    rt: Vec<f64>,
    lin: Vec<bool>,
    k: Vec<f64>,
    sec: Vec<f64>,
    r_end: Vec<f64>,
}

impl LagClock {
    pub fn new(rows: &[Vec<f64>]) -> LagClock {
        let n = rows.len();
        let t: Vec<f64> = rows.iter().map(|r| r[0]).collect();
        let w: Vec<f64> = rows.iter().map(|r| r[1]).collect();
        let rs: Vec<f64> = rows.iter().map(|r| r[3]).collect();
        let rt: Vec<f64> = rows.iter().map(|r| r[4]).collect();
        let (mut lin, mut k, mut sec, mut r_end) = (vec![], vec![], vec![], vec![]);
        for i in 0..n - 1 {
            let tt = t[i + 1] - t[i];
            let dw = w[i + 1] - w[i];
            let l = rt[i] <= 0.0;
            let rtt = if l { 1.0 } else { rt[i] };
            let (wf, rf) = clock_ease(rs[i], rtt, tt, SEESAW, CLOCK_TAU);
            let kk = if l || wf <= 0.0 { 1.0 } else { dw / if wf > 0.0 { wf } else { 1.0 } };
            let s = dw / tt.max(1e-300);
            lin.push(l);
            k.push(kk);
            sec.push(s);
            r_end.push(if l { s } else { kk * rf });
        }
        LagClock { t, w, rs, rt, lin, k, sec, r_end }
    }

    pub fn at(&self, x: f64) -> (f64, f64) {
        let n = self.t.len() - 1;
        let i = clipi(searchsorted(&self.t, x, true) as isize - 1, 0, n as isize - 1);
        let u = x - self.t[i];
        let lin = self.lin[i];
        let (wu, ru) = clock_ease(self.rs[i], if lin { 1.0 } else { self.rt[i] }, u, SEESAW, CLOCK_TAU);
        let mut tau = self.w[i] + if lin { self.sec[i] * u } else { self.k[i] * wu };
        let mut rate = if lin { self.sec[i] } else { self.k[i] * ru };
        if x < self.t[0] {
            let r_lo = if self.lin[0] { self.sec[0] } else { self.rs[0] };
            tau = self.w[0] + (x - self.t[0]) * r_lo;
            rate = r_lo;
        }
        if x > self.t[n] {
            tau = self.w[n] + (x - self.t[n]) * self.r_end[n - 1];
            rate = self.r_end[n - 1];
        }
        (tau, rate)
    }
}

pub enum PathClock {
    Lag(LagClock),
    Knots(ClockKnots),
}

impl PathClock {
    pub fn at(&self, x: f64) -> (f64, f64) {
        match self {
            PathClock::Lag(c) => c.at(x),
            PathClock::Knots(c) => c.at(x),
        }
    }
}

/// a KnotPath as the planner sends it (dict of numpy arrays), plus the original value (the next request's `warm`).
pub struct KnotPath {
    pub t: Vec<f64>,
    pub tau: Vec<f64>,
    pub pos: Vec<V3>,
    pub look: Vec<V3>,
    pub roll: Vec<f64>,
    pub clock_knots: Option<(usize, usize, Vec<f64>)>,
    pub rate0: Option<f64>,
    pub value: pywire::Value,
}

fn arr2(v: &pywire::Value) -> Option<(usize, usize, Vec<f64>)> {
    let d = v.to_f64_vec()?;
    let (r, c) = match v {
        pywire::Value::Array(a) => match a.shape.len() {
            2 => (a.shape[0], a.shape[1]),
            1 => (a.shape[0], 1),
            _ => (d.len(), 1),
        },
        pywire::Value::List(l) | pywire::Value::Tuple(l) => {
            let c = if l.is_empty() { 0 } else { d.len() / l.len() };
            (l.len(), c)
        }
        _ => return None,
    };
    Some((r, c, d))
}

fn v3s(d: &[f64]) -> Vec<V3> {
    d.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
}

impl KnotPath {
    pub fn from_value(v: &pywire::Value) -> Result<KnotPath, String> {
        let get = |k: &str| v.get(k).ok_or_else(|| format!("path without {k}"));
        let f = |k: &str| -> Result<Vec<f64>, String> { get(k)?.to_f64_vec().ok_or_else(|| format!("path {k}: not numeric")) };
        let rate0 = match v.get("rate0") {
            None | Some(pywire::Value::None) => None,
            Some(x) => Some(x.as_f64().ok_or("rate0 not a number")?),
        };
        let clock_knots = match v.get("clock_knots") {
            None | Some(pywire::Value::None) => None,
            Some(x) => arr2(x),
        };
        Ok(KnotPath {
            t: f("t")?,
            tau: f("tau")?,
            pos: v3s(&f("pos")?),
            look: v3s(&f("look")?),
            roll: f("roll")?,
            clock_knots,
            rate0,
            value: v.clone(),
        })
    }

    pub fn clock(&self) -> PathClock {
        if let Some((r, c, d)) = &self.clock_knots {
            if *r >= 2 {
                let rows: Vec<Vec<f64>> = d.chunks(*c.max(&1)).map(|x| x.to_vec()).collect();
                if *c == 5 {
                    return PathClock::Lag(LagClock::new(&rows));
                }
                let cc = if *c == 2 || *c == 3 { *c } else { 2 };
                let rows: Vec<Vec<f64>> = d.chunks(cc).map(|x| x.to_vec()).collect();
                return PathClock::Knots(ClockKnots::new(&rows, self.rate0, true));
            }
        }
        if self.t.len() < 2 {
            let rows = vec![vec![self.t[0], self.tau[0]], vec![self.t[0] + 1.0, self.tau[0] + 1.0]];
            return PathClock::Knots(ClockKnots::new(&rows, self.rate0, false));
        }
        let rows: Vec<Vec<f64>> = self.t.iter().zip(&self.tau).map(|(a, b)| vec![*a, *b]).collect();
        PathClock::Knots(ClockKnots::new(&rows, self.rate0, false))
    }
}

/// numpy.gradient(f, x, axis=0), edge_order 1.
fn gradient(f: &[V3], x: &[f64]) -> Vec<V3> {
    let n = f.len();
    let dx: Vec<f64> = (0..n - 1).map(|i| x[i + 1] - x[i]).collect();
    let uniform = dx.iter().all(|d| *d == dx[0]);
    let mut out = vec![[0.0; 3]; n];
    for i in 1..n - 1 {
        for c in 0..3 {
            out[i][c] = if uniform {
                (f[i + 1][c] - f[i - 1][c]) / (2.0 * dx[0])
            } else {
                let (dx1, dx2) = (dx[i - 1], dx[i]);
                let a = -dx2 / (dx1 * (dx1 + dx2));
                let b = (dx2 - dx1) / (dx1 * dx2);
                let cc = dx1 / (dx2 * (dx1 + dx2));
                a * f[i - 1][c] + b * f[i][c] + cc * f[i + 1][c]
            };
        }
    }
    let (d0, dn) = if uniform { (dx[0], dx[0]) } else { (dx[0], dx[n - 2]) };
    for c in 0..3 {
        out[0][c] = (f[1][c] - f[0][c]) / d0;
        out[n - 1][c] = (f[n - 1][c] - f[n - 2][c]) / dn;
    }
    out
}

pub struct KnotEval {
    pub kp: KnotPath,
    t: Vec<f64>,
    pos: Vec<V3>,
    look: Vec<V3>,
    roll: Vec<f64>,
    pub tt: f64,
    clock: PathClock,
    dpos: Vec<V3>,
}

pub struct Sample {
    pub tau: f64,
    pub pos: V3,
    pub look: V3,
    pub roll: f64,
    pub rate: f64,
}

impl KnotEval {
    pub fn new(kp: KnotPath) -> KnotEval {
        let t = kp.t.clone();
        let pos = kp.pos.clone();
        let look: Vec<V3> = kp.look.iter().map(|l| {
            let n = (l[0] * l[0] + l[1] * l[1] + l[2] * l[2]).sqrt().max(1e-12);
            [l[0] / n, l[1] / n, l[2] / n]
        }).collect();
        let roll = kp.roll.clone();
        let tt = t[t.len() - 1];
        let clock = kp.clock();
        let dpos = if t.len() > 2 {
            gradient(&pos, &t)
        } else {
            let m = tt.max(1e-9);
            let p = &pos;
            let d = [(p[p.len() - 1][0] - p[0][0]) / m, (p[p.len() - 1][1] - p[0][1]) / m, (p[p.len() - 1][2] - p[0][2]) / m];
            vec![d; t.len()]
        };
        KnotEval { kp, t, pos, look, roll, tt, clock, dpos }
    }

    pub fn at(&self, x: f64) -> Sample {
        let x = x.max(0.0).min(self.tt);
        let n = self.t.len();
        let i = (searchsorted(&self.t, x, true) as isize - 1).max(0).min(n as isize - 2) as usize;
        let h = self.t[i + 1] - self.t[i];
        let s = (x - self.t[i]) / h;
        let (s2, s3) = (s * s, s * s * s);
        let (h00, h10, h01, h11) = (2.0 * s3 - 3.0 * s2 + 1.0, s3 - 2.0 * s2 + s, -2.0 * s3 + 3.0 * s2, s3 - s2);
        let mut pos = [0.0; 3];
        for c in 0..3 {
            pos[c] = h00 * self.pos[i][c] + h10 * h * self.dpos[i][c] + h01 * self.pos[i + 1][c] + h11 * h * self.dpos[i + 1][c];
        }
        let (tau, rate) = self.clock.at(x);
        let look = pose::slerp_dir(self.look[i], self.look[i + 1], s);
        let roll = self.roll[i] + (self.roll[i + 1] - self.roll[i]) * s;
        Sample { tau, pos, look, roll, rate }
    }
}

/// a flown path: KnotEval, or Retimed (PILOT_LATE=compress).
pub struct FlownPath {
    pub ev: KnotEval,
    pub retime: Option<(f64, f64, f64)>, // (d, C, k)
}

impl FlownPath {
    pub fn plain(ev: KnotEval) -> FlownPath {
        FlownPath { ev, retime: None }
    }
    pub fn retimed(ev: KnotEval, d: f64, c: f64) -> FlownPath {
        let k = c / (c - d).max(1e-6);
        FlownPath { ev, retime: Some((d, c, k)) }
    }
    pub fn k(&self) -> f64 {
        self.retime.map(|r| r.2).unwrap_or(1.0)
    }
    pub fn tt(&self) -> f64 {
        self.ev.tt
    }
    fn u(&self, x: f64) -> f64 {
        match self.retime {
            None => x,
            Some((d, c, k)) => {
                if x >= c { x } else { ((x - d) * k).max(0.0) }
            }
        }
    }
    pub fn at(&self, x: f64) -> Sample {
        let mut s = self.ev.at(self.u(x));
        if let Some((_, c, k)) = self.retime {
            if x < c {
                s.rate = s.rate * k;
            }
        }
        s
    }
    pub fn real_t(&self, u: f64) -> f64 {
        match self.retime {
            None => u,
            Some((d, c, k)) => if u >= c { u } else { d + u / k },
        }
    }
}

/// (velocity, look angular velocity) of one knot step a -> b.
pub fn knot_rates(p_a: V3, l_a: V3, p_b: V3, l_b: V3) -> (V3, V3) {
    let h = KNOT_DT;
    let v = [(p_b[0] - p_a[0]) / h, (p_b[1] - p_a[1]) / h, (p_b[2] - p_a[2]) / h];
    let na = crate::np::norm3(l_a).max(1e-12);
    let a = [l_a[0] / na, l_a[1] / na, l_a[2] / na];
    let nb = crate::np::norm3(l_b).max(1e-12);
    let b = [l_b[0] / nb, l_b[1] / nb, l_b[2] / nb];
    let ax = pose::cross(a, b);
    let sn = crate::np::norm3(ax);
    let th = sn.atan2(crate::np::dot3(a, b));
    let w = if sn > 1e-300 { [ax[0] * (th / sn), ax[1] * (th / sn), ax[2] * (th / sn)] } else { [0.0; 3] };
    (v, [w[0] / h, w[1] / h, w[2] / h])
}
