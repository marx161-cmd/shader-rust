//! Held-tone detector (shader-backdrop held_tone.py v2, 2026-10-20): a clear, long-held note -- a belted vocal
//! line, a sustained lead -- which beats, onsets and loudness never show. Fed the TONAL row, 60 times a second.
//! It TRACKS the most salient tonal peak in the singing range (bends and vibrato are the same note, short dips are
//! bridged), and the note must dominate every other peak that is not its own harmonic: one line, not a chord.
//! Outputs: `held` 0..1, `pitch` = the note as a band index (fractional; 0 = A0, 12 per octave), -1 if none.
use crate::beat::round_half_even;
use crate::level::smoothstep as ss;

pub const B_LO: usize = 29;
pub const B_HI: usize = 70;
pub const PROM_HALF: usize = 4;
pub const PROM0: f64 = 0.08;
pub const PROM1: f64 = 0.18;
/// the note within this far under the song's recent loudest tonal peak ...
pub const REL0: f64 = 0.25;
pub const REL1: f64 = 0.12;
/// ... and above this absolute floor (silence never counts)
pub const FLOOR0: f64 = 0.18;
pub const FLOOR1: f64 = 0.26;
pub const REF_TAU: f64 = 8.0;
pub const HARM_K: f64 = 0.5;
pub const DOM0: f64 = 0.04;
pub const DOM1: f64 = 0.10;
pub const TRACK_W: i64 = 3;
pub const SWITCH_S: f64 = 0.10;
pub const GAP_S: f64 = 0.12;
pub const HOLD0: f64 = 0.30;
pub const HOLD1: f64 = 0.80;
pub const RELEASE_S: f64 = 0.20;
pub const Q_TAU: f64 = 0.15;

const N: usize = B_HI - B_LO;

pub struct HeldTone {
    pub pitch: f64,
    since: f64,
    gap: f64,
    pub out: f64,
    t_prev: Option<f64>,
    lvl: f64,
    p: f64,
    d: f64,
    q: f64,
    lose: f64,
    refl: f64,
}

impl Default for HeldTone {
    fn default() -> Self {
        Self::new()
    }
}

fn median9(w: &[f64]) -> f64 {
    let mut v = [0.0; 2 * PROM_HALF + 1];
    v.copy_from_slice(w);
    v.sort_by(|a, b| a.total_cmp(b));
    v[PROM_HALF]
}

impl HeldTone {
    pub fn new() -> HeldTone {
        HeldTone { pitch: -1.0, since: 0.0, gap: 0.0, out: 0.0, t_prev: None, lvl: 0.0, p: 0.0, d: 0.0, q: 0.0, lose: 0.0, refl: 0.3 }
    }

    /// `tonal` = the tonal row (at least 86 bands), `now` in s. Returns (held 0..1, pitch or -1).
    pub fn update(&mut self, tonal: &[f32], now: f64) -> (f64, f64) {
        let dt = match self.t_prev {
            None => 0.0,
            Some(t) => (now - t).clamp(0.0, 0.1),
        };
        self.t_prev = Some(now);
        let lo = B_LO - PROM_HALF;
        const SEG: usize = N + 12 + 2 * PROM_HALF;
        let mut seg = [0.0f64; SEG];
        for (k, s) in seg.iter_mut().enumerate() {
            // the bands under the range belong to the bass row (zeros here): repeat the edge instead
            *s = if k < PROM_HALF { tonal[B_LO] as f64 } else { tonal[lo + k] as f64 };
        }
        let mut prom_all = [0.0f64; N + 12];
        for k in 0..N + 12 {
            prom_all[k] = seg[k + PROM_HALF] - median9(&seg[k..k + 2 * PROM_HALF + 1]);
        }
        let mut sal = [0.0f64; N];
        let mut vals = [0.0f64; N];
        let mut vmax = f64::MIN;
        for j in 0..N {
            sal[j] = prom_all[j] + HARM_K * prom_all[j + 12].max(0.0);
            vals[j] = tonal[B_LO + j] as f64;
            vmax = vmax.max(vals[j]);
        }
        let kr = if dt > 0.0 { 1.0 - (-dt / REF_TAU).exp() } else { 0.0 };
        self.refl = if vmax > self.refl { vmax } else { self.refl + (vmax - self.refl) * kr };
        let lv0 = (self.refl - REL0).max(FLOOR0);
        let ok = |j: usize| prom_all[j] >= PROM0 && vals[j] >= lv0;
        // how far j stands above every other peak (its own neighbours and octaves excluded)
        let dom = |j: usize| {
            let mut m = [true; N];
            let cut = |m: &mut [bool; N], c: i64, w: i64| {
                for i in (c - w).max(0)..(c + w + 1).min(N as i64) {
                    m[i as usize] = false;
                }
            };
            cut(&mut m, j as i64, 2);
            for o in [-12i64, 12, 19, 24] {
                let c = j as i64 + o;
                if (0..N as i64).contains(&c) {
                    cut(&mut m, c, 1);
                }
            }
            let other = (0..N).filter(|i| m[*i]).map(|i| sal[i]).fold(f64::MIN, f64::max);
            sal[j] - if other == f64::MIN { 0.0 } else { other }
        };
        if self.pitch >= 0.0 {
            // follow the note we have, if it is still there (it may glide)
            let c = round_half_even(self.pitch) as i64 - B_LO as i64;
            let (w0, w1) = ((c - TRACK_W).max(0), (c + TRACK_W + 1).min(N as i64));
            let mut best: Option<usize> = None;
            for j in w0..w1 {
                let j = j as usize;
                if ok(j) && best.is_none_or(|b| sal[j] > sal[b]) {
                    best = Some(j);
                }
            }
            match best {
                Some(j) => {
                    self.pitch += 0.5 * ((B_LO + j) as f64 - self.pitch);
                    self.since += dt;
                    self.gap = 0.0;
                    self.p = prom_all[j];
                    self.lvl = vals[j];
                    self.d = dom(j);
                    self.lose = if self.d < 0.0 { self.lose + dt } else { 0.0 };
                    if self.lose > SWITCH_S {
                        // another peak dominated it long enough: the melody moved there
                        self.pitch = -1.0;
                        self.since = 0.0;
                        self.lose = 0.0;
                    }
                }
                None => {
                    self.gap += dt;
                    if self.gap > GAP_S {
                        self.pitch = -1.0;
                        self.since = 0.0;
                    }
                }
            }
        }
        if self.pitch < 0.0 {
            // a new note: the most salient one
            let mut best: Option<usize> = None;
            for j in 0..N {
                if ok(j) && best.is_none_or(|b| sal[j] > sal[b]) {
                    best = Some(j);
                }
            }
            if let Some(j) = best {
                self.pitch = (B_LO + j) as f64;
                self.since = 0.0;
                self.gap = 0.0;
                self.q = 0.0;
                self.p = prom_all[j];
                self.lvl = vals[j];
                self.d = dom(j);
            }
        }
        let k = if dt > 0.0 { 1.0 - (-dt / Q_TAU).exp() } else { 1.0 };
        let quality = ss(PROM0, PROM1, self.p) * ss(self.refl - REL0, self.refl - REL1, self.lvl) * ss(FLOOR0, FLOOR1, self.lvl) * ss(DOM0, DOM1, self.d);
        self.q += (quality - self.q) * k;
        let target = if self.pitch >= 0.0 && self.gap == 0.0 {
            ss(HOLD0, HOLD1, self.since) * self.q
        } else if self.pitch >= 0.0 {
            self.out
        } else {
            0.0
        };
        self.out = if target > self.out { target } else { self.out * (-dt / RELEASE_S).exp() };
        (self.out, if self.out > 0.05 { self.pitch } else { -1.0 })
    }
}
