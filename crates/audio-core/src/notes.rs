//! The clean note row: the tonnetz spectrum cleanup (shader-backdrop shaders/tonnetz_hexpins.mp/sim.comp K_UNBLEED,
//! 2026-10-08/09; numpy replica tools/clean_chain.py), here once for every shader on both devices.
//!   A. levels back to POWER (energies of different notes add; the log scale does not);
//!   B. undo the band filters' bleed: measured = K x true with the exact per-band leak K (filters.rs), solved with
//!      non-negative multiplicative updates, warm-started from the last row and over-relaxed;
//!   C. drum flattening: a band is turned down by its drum weight unless it belongs to a pitched note (a clear low
//!      root whose 2nd and 3rd harmonics are present in proportion);
//!   D. overtone removal: from the lowest note up, each note claims the overtones it would produce itself;
//!   E. chord: the clean notes folded to 12 pitch classes, matched against the 24 major / minor triads.
use crate::filters::{leak_matrix, LEAK_K};
use crate::level::to_linear;
use crate::rows::DRUM_SPANS;
use crate::N_BANDS;

pub const DB_RANGE: f64 = 60.0;
pub const UNBLEED_ITERS: usize = 80;
pub const OVERRELAX: f64 = 1.5;
/// harmonics 2..6 sit this many semitones up ...
pub const HARM_OFF: [usize; 5] = [12, 19, 24, 28, 31];
/// ... and a note removes at most this share of its own power from each
pub const HARM_PROF: [f64; 5] = [0.8, 0.5, 0.4, 0.3, 0.25];
pub const BYP_TOP: usize = 48;
pub const BYP_PEAK: f64 = 2.0;
pub const BYP_LO: f64 = 0.1;
pub const BYP_HI: f64 = 4.0;
pub const CHORD_SWITCH: f64 = 1.12;
pub const CHORD_TAU: f64 = 0.12;
const W: usize = 2 * LEAK_K + 1;

pub struct NotesOut {
    /// clean notes, levels 0..1
    pub clean: [f32; N_BANDS],
    /// per pitch class (0 = C): smoothed membership in the current chord, 0..1
    pub chord: [f32; 12],
    /// 0..11 major, 12..23 minor (root = id % 12, 0 = C)
    pub chord_id: u8,
    pub chord_score: f64,
}

pub struct NoteCleanup {
    leak: Vec<[f64; W]>,
    /// last row's bleed-free solution (power): the warm start
    x: [f64; N_BANDS],
    memb: [f64; 12],
    chord_id: usize,
    pub out: NotesOut,
}

impl NoteCleanup {
    /// `orders` = Butterworth order per octave, `fs` = the tap's sample rate (filters.rs).
    pub fn new(orders: &[u8; 10], fs: f64) -> NoteCleanup {
        NoteCleanup { leak: leak_matrix(N_BANDS, orders, fs), x: [0.0; N_BANDS], memb: [0.0; 12], chord_id: 0, out: NotesOut { clean: [0.0; N_BANDS], chord: [0.0; 12], chord_id: 0, chord_score: 0.0 } }
    }

    /// (K v)_b: what band b measures from notes v
    fn kfwd(&self, v: &[f64; N_BANDS]) -> [f64; N_BANDS] {
        let mut out = [0.0; N_BANDS];
        for b in 0..N_BANDS {
            let (lo, hi) = (b.saturating_sub(LEAK_K), (b + LEAK_K + 1).min(N_BANDS));
            let mut acc = 0.0;
            for n in lo..hi {
                acc += self.leak[b][n + LEAK_K - b] * v[n];
            }
            out[b] = acc;
        }
        out
    }

    /// (K^T v)_n: how note n shows up across the bands v
    fn ktrn(&self, v: &[f64; N_BANDS]) -> [f64; N_BANDS] {
        let mut out = [0.0; N_BANDS];
        for n in 0..N_BANDS {
            let (lo, hi) = (n.saturating_sub(LEAK_K), (n + LEAK_K + 1).min(N_BANDS));
            let mut acc = 0.0;
            for b in lo..hi {
                acc += self.leak[b][n + LEAK_K - b] * v[b];
            }
            out[n] = acc;
        }
        out
    }

    /// One row of band levels (0..1); `drum_w` = per band 0..1 how much of it is drum right now (or None);
    /// `dt` = s since the last row (chord colour smoothing).
    pub fn step(&mut self, row: &[f32], drum_w: Option<&[f64; N_BANDS]>, dt: f64) -> &NotesOut {
        let mut p = [0.0; N_BANDS];
        for b in 0..N_BANDS {
            let v = row[b] as f64;
            p[b] = if v > 0.0 { 10f64.powf(DB_RANGE / 10.0 * (v - 1.0)) } else { 0.0 };
        }
        let ktp = self.ktrn(&p);
        let mut x = [0.0; N_BANDS];
        for b in 0..N_BANDS {
            x[b] = self.x[b].max(1e-3 * p[b]); // a new note appears on its first row at full height
        }
        for _ in 0..UNBLEED_ITERS {
            let z = self.ktrn(&self.kfwd(&x));
            for b in 0..N_BANDS {
                x[b] *= (ktp[b] / z[b].max(1e-30)).powf(OVERRELAX);
            }
        }
        self.x = x; // the warm start keeps the deconvolution itself, before the removals below

        if let Some(w) = drum_w {
            let keep = bypass_mask(&x);
            for b in 0..N_BANDS {
                if !keep[b] {
                    x[b] *= 1.0 - w[b].clamp(0.0, 1.0);
                }
            }
        }
        for n in 0..N_BANDS {
            if x[n] <= 0.0 {
                continue;
            }
            for (h, off) in HARM_OFF.iter().enumerate() {
                let m = n + off;
                if m >= N_BANDS {
                    break;
                }
                x[m] = (x[m] - HARM_PROF[h] * x[n]).max(0.0);
            }
        }

        // chord: keep the current one unless a challenger scores CHORD_SWITCH x better (no flicker)
        let mut chroma = [0.0; 12];
        let mut total = 0.0;
        for n in 0..N_BANDS {
            let a = x[n].max(0.0).sqrt();
            chroma[(n + 9) % 12] += a; // band n = note n above A0
            total += a;
        }
        let (mut best_id, mut best_s, mut prev_s) = (self.chord_id, -1e9, -1e9);
        for id in 0..24 {
            let r = id % 12;
            let third = if id < 12 { 4 } else { 3 };
            let ins = chroma[r] + chroma[(r + third) % 12] + chroma[(r + 7) % 12];
            let sc = ins - 0.3 * (total - ins);
            if sc > best_s {
                best_s = sc;
                best_id = id;
            }
            if id == self.chord_id {
                prev_s = sc;
            }
        }
        let chord = if total > 1e-4 && best_s > prev_s * CHORD_SWITCH + 1e-6 * total { best_id } else { self.chord_id };
        self.chord_id = chord;
        let (r, third) = (chord % 12, if chord < 12 { 4 } else { 3 });
        let k = 1.0 - (-dt / CHORD_TAU).exp();
        let o = &mut self.out;
        for c in 0..12 {
            let tgt = if c == r || c == (r + third) % 12 || c == (r + 7) % 12 { 1.0 } else { 0.0 };
            self.memb[c] += (tgt - self.memb[c]) * k;
            o.chord[c] = self.memb[c] as f32;
        }
        o.chord_id = chord as u8;
        o.chord_score = if chord == best_id { best_s } else { prev_s };
        for b in 0..N_BANDS {
            o.clean[b] = if x[b] > 0.0 { (1.0 + 10.0 * x[b].log10() / DB_RANGE).clamp(0.0, 1.0) as f32 } else { 0.0 };
        }
        o
    }
}

/// bands protected from flattening: a low root that is a clear local peak whose 2nd and 3rd harmonics (+12, +19)
/// are present in proportion -- a pitched note -- plus those harmonics and the 4th (+24). Drums have no such pattern.
pub fn bypass_mask(x: &[f64; N_BANDS]) -> [bool; N_BANDS] {
    let mut keep = [false; N_BANDS];
    for n in 2..BYP_TOP.min(N_BANDS - 19) {
        let xn = x[n];
        if xn <= 0.0 || xn < BYP_PEAK * x[n - 2].max(x[n + 2]) || xn < x[n - 1].max(x[n + 1]) {
            continue;
        }
        let (r2, r3) = (x[n + 12] / xn * 4.0, x[n + 19] / xn * 9.0);
        if (BYP_LO..=BYP_HI).contains(&r2) && (BYP_LO..=BYP_HI).contains(&r3) {
            for m in [n, n + 12, n + 19, n + 24] {
                if m < N_BANDS {
                    keep[m] = true;
                }
            }
        }
    }
    keep
}

/// Drum weights for the flattening, without a look-ahead detector (replaces kick_detect.py's `kickflat`): per band,
/// the share of its power that stands above the slow harmonic follower (a transient), gated by the accent envelope
/// of the drum whose span the band is in (`env_unit` = kick, snare, hats at unit strength: 1 at the accent, decaying).
/// A sustained note has follower ~ level -> weight 0; a drum hit jumps far above it -> weight ~ the envelope.
pub fn drum_weights(row: &[f32], follower: &[f64; N_BANDS], env_unit: [f64; 3]) -> [f64; N_BANDS] {
    let mut w = [0.0; N_BANDS];
    for (d, (lo, hi, _)) in DRUM_SPANS.iter().enumerate() {
        for b in *lo..*hi {
            let (x, h) = (row[b] as f64, follower[b]);
            if x > h && x > 0.0 {
                let (px, ph) = (to_linear(x).powi(2), to_linear(h).powi(2));
                w[b] = (env_unit[d] * (1.0 - ph / px)).clamp(0.0, 1.0);
            }
        }
    }
    w
}
