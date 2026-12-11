//! Drum accents from band-range flux: the light fallback's detector (shader-backdrop live_fallback.AccentStream),
//! re-tuned for 60 rows per second on MDB-Drums odd tracks (2026-11-22, kick60_tune.py / rate60_test.py).
//!
//! Per drum: the positive per-band rises, summed over the drum's band range, smoothed by a causal boxcar. An accent
//! is a local maximum over +-half that is at least the floor and at least `rel` times the flux's own 1 s average
//! (taken before that row), with at least `gap` between accents. Its time is the peak's time plus `off`.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drum {
    Kick,
    Snare,
    Hats,
}

#[derive(Clone, Copy, Debug)]
pub struct AccentParams {
    pub drum: Drum,
    /// band range [lo, hi)
    pub lo: usize,
    pub hi: usize,
    /// floor on the smoothed flux, per band of the range
    pub fmin: f64,
    /// times the flux's own baseline
    pub rel: f64,
    /// s between accents
    pub gap_s: f64,
    /// s added to the peak's time (the flux peak sits this far from the heard onset)
    pub off_s: f64,
    /// s of causal boxcar on the flux
    pub smooth_s: f64,
    /// s each side a peak must dominate
    pub half_s: f64,
    /// strength = 1 - exp(-flux / this): the median accent reads 0.5 (median MDB-Drums accent flux / ln 2, 2026-11-22;
    /// to be re-checked on library songs)
    pub strength_ref: f64,
}

/// s: the flux's own baseline (EMA)
pub const BASE_TAU_S: f64 = 1.0;

/// the 60 rows/s tuning. Held-out MDB-Drums (+-50 ms): kick F .67, snare .61, hats .78.
pub const ACCENTS: [AccentParams; 3] = [
    AccentParams { drum: Drum::Kick, lo: 2, hi: 24, fmin: 0.02, rel: 2.0, gap_s: 0.10, off_s: 0.06, smooth_s: 0.05, half_s: 0.05, strength_ref: 0.95 },
    AccentParams { drum: Drum::Snare, lo: 30, hi: 48, fmin: 0.0, rel: 3.0, gap_s: 0.10, off_s: 0.03, smooth_s: 1.0 / 60.0, half_s: 1.0 / 60.0, strength_ref: 1.46 },
    AccentParams { drum: Drum::Hats, lo: 100, hi: 108, fmin: 0.01, rel: 3.0, gap_s: 0.05, off_s: -0.015, smooth_s: 1.0 / 60.0, half_s: 1.0 / 60.0, strength_ref: 0.64 },
];

#[derive(Clone, Copy, Debug)]
pub struct Accent {
    pub drum: Drum,
    /// heard time (the peak row's time + off)
    pub t: f64,
    /// smoothed flux at the peak
    pub flux: f64,
    /// 0..1
    pub strength: f64,
}

pub struct AccentStream {
    p: AccentParams,
    rate: f64,
    smooth: usize,
    half: usize,
    prev: Vec<f64>,
    have_prev: bool,
    /// last `smooth` raw flux values
    d: Vec<f64>,
    /// (flux, baseline before the row, time) of the last 2*half+1 rows
    f: Vec<(f64, f64, f64)>,
    base: f64,
    last_ev: f64,
    n: usize,
    /// the newest row's smoothed flux (the beat tracker's onset function reads the kick stream's)
    pub last_flux: f64,
}

impl AccentStream {
    pub fn new(p: AccentParams, rate_hz: f64) -> AccentStream {
        let frames = |s: f64| ((s * rate_hz).round() as usize).max(1);
        let smooth = frames(p.smooth_s);
        AccentStream {
            p,
            rate: rate_hz,
            smooth,
            half: frames(p.half_s),
            prev: vec![0.0; p.hi - p.lo],
            have_prev: false,
            d: vec![0.0; smooth],
            f: Vec::new(),
            base: 0.0,
            last_ev: -1e9,
            n: 0,
            last_flux: 0.0,
        }
    }

    pub fn reset(&mut self) {
        *self = AccentStream::new(self.p, self.rate);
    }

    /// one band row (at least `hi` bands), oldest first. Returns the accent this row confirms, if any: a peak
    /// needs `half` rows after it, so the answer is that much late.
    pub fn feed(&mut self, row: &[f32], t: f64) -> Option<Accent> {
        let p = self.p;
        let mut dd = 0.0;
        for (k, b) in (p.lo..p.hi).enumerate() {
            let x = row[b] as f64;
            if self.have_prev {
                dd += (x - self.prev[k]).max(0.0);
            }
            self.prev[k] = x;
        }
        self.have_prev = true;
        self.d.rotate_left(1);
        *self.d.last_mut().unwrap() = dd;
        let f = if self.n + 1 >= self.smooth { self.d.iter().sum::<f64>() / self.smooth as f64 } else { dd };
        self.n += 1;
        self.last_flux = f;
        let a = (-1.0 / (self.rate * BASE_TAU_S)).exp();
        self.f.push((f, self.base, t));
        self.base = a * self.base + (1.0 - a) * f;
        let w = 2 * self.half + 1;
        if self.f.len() > w {
            self.f.remove(0);
        }
        if self.f.len() < w {
            return None;
        }
        let (fc, bc, tc) = self.f[self.half];
        let mx = self.f.iter().fold(f64::MIN, |m, v| m.max(v.0));
        // fc <= 0: digital silence is never an accent (the Python original fires the snare there: floor 0, baseline 0)
        if fc <= 1e-9 || fc < mx || fc < p.fmin * (p.hi - p.lo) as f64 || fc < p.rel * bc {
            return None;
        }
        if tc - self.last_ev < p.gap_s - 0.5 / self.rate {
            return None;
        }
        self.last_ev = tc;
        Some(Accent { drum: p.drum, t: tc + p.off_s, flux: fc, strength: 1.0 - (-fc / p.strength_ref).exp() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steady_kicks_are_found_once_each() {
        // 2 kicks per second for 10 s: a one-row rise on the low bands, then a decay.
        let rate = 60.0;
        let mut s = AccentStream::new(ACCENTS[0], rate);
        let mut got = vec![];
        let mut lvl = 0.0f32;
        for k in 0..600 {
            lvl = if k % 30 == 0 { 0.8 } else { lvl * 0.8 };
            let mut row = [0.05f32; crate::N_BANDS];
            for b in row.iter_mut().take(24).skip(2) {
                *b += lvl;
            }
            if let Some(a) = s.feed(&row, k as f64 / rate) {
                got.push(a.t);
            }
        }
        assert!((18..=20).contains(&got.len()), "{} accents", got.len());
        for w in got.windows(2) {
            assert!((w[1] - w[0] - 0.5).abs() < 0.02, "interval {}", w[1] - w[0]);
        }
    }

    #[test]
    fn silence_gives_nothing() {
        for p in ACCENTS {
            let mut s = AccentStream::new(p, 60.0);
            let row = [0.0f32; crate::N_BANDS];
            assert!((0..600).all(|k| s.feed(&row, k as f64 / 60.0).is_none()));
        }
    }
}
