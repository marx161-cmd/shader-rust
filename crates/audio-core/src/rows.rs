//! The light split: the four "stems" rows the shaders read, without a median-window stem split
//! (shader-backdrop live_fallback.LiveFallback.step, 2026-11-21).
//!   drums = the band levels gated by the accent envelopes (kick / snare / hats spans)
//!   bass / tonal = a light harmonic follower (rises slowly, drops at once) times the bass register weight / its rest
//!   onset = rise over a 0.25 s average
//! plus `resid` (row minus follower), which is what the beat tracker listens to.
use crate::accents::{Accent, Drum};
use crate::level::{to_linear, to_norm_db};
use crate::N_BANDS;

/// s: the harmonic follower's rise time
pub const TAU_H: f64 = 0.08;
pub const ONSET_TAU_S: f64 = 0.25;
pub const ONSET_SPAN: f64 = 0.15;
pub const BASS_CROSSOVER_BAND: f64 = 24.0;
pub const CROSSOVER_WIDTH: f64 = 5.0;
/// per drum (kick, snare, hats): the band span [lo, hi) it gates in the drums row, and its envelope decay (s)
pub const DRUM_SPANS: [(usize, usize, f64); 3] = [(0, 28, 0.12), (28, 64, 0.09), (64, N_BANDS, 0.05)];

/// per-band bass share: 1 in the low register, smoothstep down to 0 across the crossover.
pub fn bass_weight(band: usize) -> f64 {
    let t = ((band as f64 - (BASS_CROSSOVER_BAND - CROSSOVER_WIDTH * 0.5)) / CROSSOVER_WIDTH).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

fn slot(d: Drum) -> usize {
    match d {
        Drum::Kick => 0,
        Drum::Snare => 1,
        Drum::Hats => 2,
    }
}

/// the recent accents per drum, for the envelopes at the drawn row's time.
#[derive(Default)]
pub struct RecentAccents {
    ev: [Vec<(f64, f64)>; 3],
}

impl RecentAccents {
    pub fn push(&mut self, a: &Accent) {
        let v = &mut self.ev[slot(a.drum)];
        v.push((a.t, a.strength));
        if v.len() > 64 {
            v.drain(..v.len() - 32);
        }
    }

    pub fn clear(&mut self) {
        self.ev.iter_mut().for_each(Vec::clear);
    }

    /// (age s, strength) of the newest accent at or before `t`, per drum.
    pub fn last(&self, t: f64) -> [Option<(f64, f64)>; 3] {
        [0, 1, 2].map(|d| self.ev[d].iter().rev().find(|e| e.0 <= t).map(|e| (t - e.0, e.1)))
    }
}

pub struct SplitOut {
    pub drums: [f32; N_BANDS],
    pub bass: [f32; N_BANDS],
    pub tonal: [f32; N_BANDS],
    pub onset: [f32; N_BANDS],
    /// row minus the harmonic follower, floored at 0: the beat tracker's feed
    pub resid: [f32; N_BANDS],
    /// the accent envelopes used (kick, snare, hats)
    pub env: [f64; 3],
    pub stem_drums: f64,
    pub stem_bass: f64,
    pub stem_tonal: f64,
}

pub struct LightSplit {
    h: [f64; N_BANDS],
    onset_base: [f64; N_BANDS],
    started: bool,
    last_ts: Option<f64>,
    bw: [f64; N_BANDS],
    pub out: SplitOut,
}

impl Default for LightSplit {
    fn default() -> Self {
        Self::new()
    }
}

impl LightSplit {
    pub fn new() -> LightSplit {
        let mut bw = [0.0; N_BANDS];
        for (b, w) in bw.iter_mut().enumerate() {
            *w = bass_weight(b);
        }
        let z = [0f32; N_BANDS];
        LightSplit {
            h: [0.0; N_BANDS],
            onset_base: [0.0; N_BANDS],
            started: false,
            last_ts: None,
            bw,
            out: SplitOut { drums: z, bass: z, tonal: z, onset: z, resid: z, env: [0.0; 3], stem_drums: 0.0, stem_bass: 0.0, stem_tonal: 0.0 },
        }
    }

    /// One drawn row (levels 0..1) at its audio time. `hits` = per drum the (age s, strength) of the last hit at or
    /// before this row: the live accents (`RecentAccents::last`) or, for a cached song, its analysed hits.
    pub fn step(&mut self, row: &[f32], ts: f64, hits: [Option<(f64, f64)>; 3]) -> &SplitOut {
        let dt = match self.last_ts {
            None => 1.0 / 60.0,
            Some(l) => (ts - l).clamp(0.0, 0.2),
        };
        self.last_ts = Some(ts);
        let a = if dt > 0.0 { 1.0 - (-dt / TAU_H).exp() } else { 0.0 };
        let ab = if dt > 0.0 { 1.0 - (-dt / ONSET_TAU_S).exp() } else { 0.0 };
        let mut x = [0.0f64; N_BANDS];
        for b in 0..N_BANDS {
            let v = row[b] as f64;
            x[b] = if v.is_finite() { v } else { 0.0 };
        }
        if !self.started {
            self.h = x;
            self.onset_base = x;
            self.started = true;
        } else {
            for b in 0..N_BANDS {
                // rises with TAU_H, drops at once
                self.h[b] += if x[b] > self.h[b] { a } else { 1.0 } * (x[b] - self.h[b]);
            }
        }
        let o = &mut self.out;
        let (mut mb, mut mt, mut md) = (0.0f64, 0.0f64, 0.0f64);
        for b in 0..N_BANDS {
            o.onset[b] = ((x[b] - self.onset_base[b]) / ONSET_SPAN).clamp(0.0, 1.0) as f32;
            self.onset_base[b] += ab * (x[b] - self.onset_base[b]);
            let hl = to_linear(self.h[b]);
            let (bass, tonal) = (to_norm_db(hl * self.bw[b]), to_norm_db(hl * (1.0 - self.bw[b])));
            o.bass[b] = bass as f32;
            o.tonal[b] = tonal as f32;
            o.resid[b] = (x[b] - self.h[b]).max(0.0) as f32;
            mb = mb.max(bass);
            mt = mt.max(tonal);
        }
        for (d, (lo, hi, tau)) in DRUM_SPANS.iter().enumerate() {
            let e = match hits[d] {
                Some((age, s)) if age >= 0.0 => s * (-age / tau).exp(),
                _ => 0.0,
            };
            o.env[d] = e;
            for b in *lo..*hi {
                let v = x[b] * e;
                o.drums[b] = v as f32;
                md = md.max(v);
            }
        }
        o.stem_drums = md;
        o.stem_bass = mb;
        o.stem_tonal = mt;
        o
    }

    /// the follower's level per band (for hosts / tests)
    pub fn follower(&self) -> &[f64; N_BANDS] {
        &self.h
    }
}
