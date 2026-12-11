//! Tempo and beat-phase tracker. Base = the PHONE's tracker (ShaderEditor beat/BeatTracker.java, itself a port of
//! shader-backdrop beat_track.py's causal path) because it carries the two fixes made for a dense full-mix onset
//! function, which is what both devices feed now:
//!   1. confidence from how far the winning tempo stands out of the score field (median / spread / z), not best/mean;
//!   2. the normalised autocorrelation averaged over AC_AVG_TAU_S, so one noisy 8 s window cannot move the tempo.
//! Tempo comes from an autocorrelation of ~8 s of onset history; phase is locked by a PLL that corrects the count's
//! RATE, never its position (no teleport). Taps and knocks enter as onsets (`add_onset`); a cached beat map steers
//! through `set_reference`.
//! Parity with the Java original: crates/audio-core/parity/beat (bit-for-bit on recorded rows).
//! On top, from the desktop's beat_track.py: the bar lock (`set_reference_bar`) and the look-ahead phase
//! (`set_lookahead` + `dp_beat_track`), used only where a host has a delay to hide the look-ahead in. Without them
//! and with `java_order()` the behaviour is the Java original's, bit for bit.
//! One deliberate fix against both originals: the published count no longer sits one row ahead of its reference.

pub const KICK_BAND_LO: usize = 4;
pub const KICK_BAND_HI: usize = 27;
pub const HISTORY_S: f64 = 8.0;
pub const NOMINAL_RATE_HZ: f64 = 60.0;
pub const BPM_MIN: f64 = 50.0;
pub const BPM_MAX: f64 = 210.0;
pub const COMB_HARMONICS: [usize; 4] = [1, 2, 3, 4];
pub const COMB_WEIGHTS: [f64; 4] = [1.0, 0.5, 0.34, 0.25];
pub const PRIOR_BPM: f64 = 120.0;
pub const PRIOR_SIGMA_OCT: f64 = 0.9;
pub const ESTIMATE_PERIOD_S: f64 = 0.10;
pub const TEMPO_SWITCH_MARGIN: f64 = 1.15;
pub const TBEAT_TAU_S: f64 = 1.0;
pub const PLL_TAU_S: f64 = 0.5;
pub const PLL_RATE_CLAMP: f64 = 0.25;
pub const PHASE_COMB_BEATS: usize = 8;
pub const PHASE_COMB_DECAY: f64 = 0.85;
pub const CONF_GATE: f64 = 0.15;
pub const CONF_TAU_S: f64 = 0.4;
pub const BEAT_WRAP: f64 = 1024.0;
pub const ODF_SCALE_DECAY_S: f64 = 4.0;
pub const ODF_FLOOR: f64 = 1e-4;
pub const ACTIVITY_WINDOW_S: f64 = 1.5;
pub const AC_AVG_TAU_S: f64 = 8.0;
/// look-ahead phase (desktop): the Ellis DP over this much past + future of an onset function around the drawn row.
pub const LOOKAHEAD_PAST_S: f64 = 2.2;
pub const LOOKAHEAD_FUTURE_S: f64 = 0.6;
pub const LOOKAHEAD_MIN_BEATS: usize = 3;
pub const DP_TIGHTNESS: f64 = 100.0;
pub const DP_ALPHA: f64 = 0.8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseSource {
    Comb,
    Dp,
}

const LEN: usize = (HISTORY_S * NOMINAL_RATE_HZ) as usize;

pub struct BeatTracker {
    odf: Vec<f64>, // ring, oldest at odf_head
    odf_head: usize,
    filled: usize,
    prev_band: Vec<f64>,
    have_prev: bool,
    rate_hz: f64,
    last_audio_t: f64,
    last_mono_t: f64,
    tbeat: f64,
    tbeat_target: f64,
    count: f64,
    conf: f64,
    phase_err: f64,
    since_estimate: f64,
    scale: f64,
    last_odf: f64,
    has_ref: bool,
    ref_phase: f64,
    ref_tbeat: f64,
    ref_count: Option<f64>,
    bpb: u32,
    bar_len: f64,
    la_odf: Vec<f64>,
    la_cur: usize,
    la_rate: f64,
    pub phase_source: PhaseSource,
    /// beats the count will have advanced by the time this row is published (0 in the originals' order)
    ahead: f64,
    java_order: bool,
    ac_avg: Vec<f64>,
    hist: Vec<f64>,
}

impl Default for BeatTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl BeatTracker {
    pub fn new() -> BeatTracker {
        BeatTracker {
            odf: vec![0.0; LEN],
            odf_head: 0,
            filled: 0,
            prev_band: Vec::new(),
            have_prev: false,
            rate_hz: NOMINAL_RATE_HZ,
            last_audio_t: f64::NAN,
            last_mono_t: f64::NAN,
            tbeat: 0.5,
            tbeat_target: 0.5,
            count: 0.0,
            conf: 0.0,
            phase_err: 0.0,
            since_estimate: 0.0,
            scale: ODF_FLOOR,
            last_odf: 0.0,
            has_ref: false,
            ref_phase: 0.0,
            ref_tbeat: 0.0,
            ref_count: None,
            bpb: 0,
            bar_len: 4.0,
            la_odf: Vec::new(),
            la_cur: 0,
            la_rate: 0.0,
            phase_source: PhaseSource::Comb,
            ahead: 0.0,
            java_order: false,
            ac_avg: Vec::new(),
            hist: vec![0.0; LEN],
        }
    }

    /// The originals' order of steps (Java BeatTracker / Python beat_track): the phase is compared with the count
    /// BEFORE the row's advance, which leaves the published count one row (~17 ms) ahead of the reference. Fixed in
    /// `new()` (operator 2026-11-22: remove it); this constructor exists only for the parity test against the Java.
    pub fn java_order() -> BeatTracker {
        BeatTracker { java_order: true, ..BeatTracker::new() }
    }

    /// `row` = band levels 0..1 (norm dB). `audio_t` = the row's own time, `mono_t` = now; both in seconds.
    /// `mono_t` advances the count, so a stalled audio stream cannot freeze it.
    pub fn update(&mut self, row: &[f32], audio_t: f64, mono_t: f64) {
        let dt = if self.last_mono_t.is_nan() { 1.0 / NOMINAL_RATE_HZ } else { clamp(mono_t - self.last_mono_t, 0.0, 0.1) };
        self.last_mono_t = mono_t;
        if !self.last_audio_t.is_nan() {
            let step = audio_t - self.last_audio_t;
            if step > 1e-4 && step < 0.5 {
                self.rate_hz += (1.0 / step - self.rate_hz) * 0.02;
            }
        }
        self.last_audio_t = audio_t;

        self.push_odf(row);
        // every phase below is measured for THIS row's time, so it is compared with where the count will be then.
        self.ahead = if self.java_order { 0.0 } else { dt / self.tbeat.max(1e-3) };

        if self.has_ref {
            self.tbeat_target = clamp(self.ref_tbeat, 60.0 / BPM_MAX, 60.0 / BPM_MIN);
            // bar lock: wrap the reference/count difference to the nearest BAR, so the PLL also walks out a
            // whole-beat offset (up to bpb/2 beats, through the clamped rate, never as a jump).
            self.phase_err = match self.ref_count {
                Some(rc) if self.bpb > 1 => {
                    let diff = rc - (self.count + self.ahead);
                    diff - self.bpb as f64 * round_half_even(diff / self.bpb as f64)
                }
                _ => wrap_signed(self.ref_phase - frac(self.count + self.ahead)),
            };
            self.conf = 1.0;
            self.since_estimate = 0.0;
        } else {
            self.since_estimate += dt;
            if self.since_estimate >= ESTIMATE_PERIOD_S {
                self.since_estimate = 0.0;
                self.estimate(ESTIMATE_PERIOD_S);
            }
        }

        let k = 1.0 - (-dt / TBEAT_TAU_S).exp();
        self.tbeat += (self.tbeat_target - self.tbeat) * k;

        let rate = 1.0 / self.tbeat.max(1e-3);
        let mut corr = self.phase_err / PLL_TAU_S * if self.conf > CONF_GATE { 1.0 } else { 0.0 };
        corr = clamp(corr, -PLL_RATE_CLAMP * rate, PLL_RATE_CLAMP * rate);
        self.count = modp(self.count + dt * (rate + corr), BEAT_WRAP);
    }

    /// A tap or body knock, `ago_s` seconds ago, as loud as the loudest recent onset times `strength`: the tempo
    /// autocorrelation and the phase comb hear it like a kick. With a map reference the onsets do not steer.
    pub fn add_onset(&mut self, strength: f64, ago_s: f64) {
        if self.filled == 0 {
            return;
        }
        let back = ((ago_s * self.rate_hz + 0.5).floor().max(0.0) as usize).min(self.filled - 1);
        let i = (self.odf_head + 2 * LEN - 1 - back) % LEN;
        let v = strength * self.scale.max(0.05);
        self.odf[i] += v;
        if back == 0 {
            self.last_odf = self.odf[i];
        }
        if self.odf[i] > self.scale {
            self.scale = self.odf[i];
        }
    }

    pub fn set_reference(&mut self, phase: f64, tbeat: f64) {
        self.has_ref = true;
        self.ref_count = None;
        self.bpb = 0;
        self.ref_phase = modp(phase, 1.0);
        self.ref_tbeat = tbeat;
    }

    /// `set_reference` plus the reference's continuous beat index and the song's beats per bar: the count locks
    /// to the bar grid and `bar_phase` is 0 on the "1".
    pub fn set_reference_bar(&mut self, phase: f64, tbeat: f64, count: Option<f64>, bpb: u32) {
        self.set_reference(phase, tbeat);
        self.ref_count = count;
        self.bpb = if bpb > 1 { bpb } else { 0 };
        if self.bpb > 0 {
            self.bar_len = self.bpb as f64;
        }
    }

    pub fn clear_reference(&mut self) {
        self.has_ref = false;
        self.ref_count = None;
        self.bpb = 0;
    }

    /// The look-ahead window for the phase: an onset function over past AND future rows around the drawn one
    /// (`cur` = the drawn row's index in it, `rate_hz` = its rows per second). Empty = causal comb only.
    pub fn set_lookahead(&mut self, odf: &[f64], cur: usize, rate_hz: f64) {
        self.la_odf.clear();
        self.la_odf.extend_from_slice(odf);
        self.la_cur = cur;
        self.la_rate = rate_hz;
    }

    pub fn clear_lookahead(&mut self) {
        self.la_odf.clear();
    }

    /// 0 on the "1" once locked to a song's downbeats (else count/4 from an arbitrary origin). Continuous.
    pub fn bar_phase(&self) -> f64 {
        modp(self.count, self.bar_len) / self.bar_len
    }

    pub fn has_reference(&self) -> bool {
        self.has_ref
    }

    pub fn tbeat(&self) -> f64 {
        self.tbeat
    }
    pub fn count(&self) -> f64 {
        self.count
    }
    pub fn conf(&self) -> f64 {
        self.conf
    }
    pub fn bpm(&self) -> f64 {
        60.0 / self.tbeat.max(1e-3)
    }
    pub fn last_odf(&self) -> f64 {
        self.last_odf
    }

    fn push_odf(&mut self, row: &[f32]) {
        let lo = KICK_BAND_LO.min(row.len() - 1);
        let hi = (KICK_BAND_HI + 1).min(row.len());
        let mut value = 0.0;
        if !self.have_prev || self.prev_band.len() != hi - lo {
            self.prev_band = vec![0.0; hi - lo];
            self.have_prev = true;
        } else {
            for b in lo..hi {
                value += (row[b] as f64 - self.prev_band[b - lo]).max(0.0);
            }
        }
        for b in lo..hi {
            self.prev_band[b - lo] = row[b] as f64;
        }

        self.odf[self.odf_head] = value;
        self.odf_head = (self.odf_head + 1) % LEN;
        self.filled = (self.filled + 1).min(LEN);
        self.last_odf = value;

        if value > self.scale {
            self.scale = value;
        } else {
            self.scale *= (-1.0 / (ODF_SCALE_DECAY_S * self.rate_hz)).exp();
        }
        self.scale = self.scale.max(ODF_FLOOR);
    }

    /// copies the filled part of the ring, oldest first, into hist; returns its size.
    fn history(&mut self) -> usize {
        let n = self.filled;
        let start = (self.odf_head + LEN - n) % LEN;
        for i in 0..n {
            self.hist[i] = self.odf[(start + i) % LEN];
        }
        n
    }

    fn score_lag(&self, ac: &[f64], lag: f64) -> f64 {
        if lag < 1.0 {
            return 0.0;
        }
        let mut total = 0.0;
        for h in 0..COMB_HARMONICS.len() {
            let idx = lag * COMB_HARMONICS[h] as f64;
            let i = idx as usize;
            if i + 1 >= ac.len() {
                break;
            }
            let f = idx - i as f64;
            total += COMB_WEIGHTS[h] * (ac[i] * (1.0 - f) + ac[i + 1] * f);
        }
        let bpm = 60.0 * self.rate_hz / lag;
        if !(BPM_MIN..=BPM_MAX).contains(&bpm) {
            return 0.0;
        }
        let z = (bpm / PRIOR_BPM).ln() / 2f64.ln() / PRIOR_SIGMA_OCT;
        total * (-0.5 * z * z).exp()
    }

    fn estimate(&mut self, dt: f64) {
        let n = self.history();
        if n < (3.0 * self.rate_hz) as usize {
            return;
        }
        let recent_n = ((ACTIVITY_WINDOW_S * self.rate_hz) as usize).max(2).min(n);
        let recent = self.hist[n - recent_n..n].iter().sum::<f64>() / recent_n as f64;
        let activity = recent / self.scale.max(ODF_FLOOR);
        let conf_k = 1.0 - (-dt / CONF_TAU_S).exp();

        let mut mean = 0.0;
        for i in 0..n {
            mean += self.hist[i];
        }
        mean /= n as f64;
        let mut denom = 0.0;
        for i in 0..n {
            let c = self.hist[i] - mean;
            self.hist[i] = c;
            denom += c * c;
        }
        if denom <= 1e-12 || activity < 1e-3 {
            self.conf += (0.0 - self.conf) * conf_k;
            self.phase_err = 0.0;
            self.restore_history(n, mean);
            return;
        }

        let lag_min = ((60.0 / BPM_MAX * self.rate_hz + 0.5).floor() as usize).max(2);
        let lag_max_wanted = (60.0 / BPM_MIN * self.rate_hz + 0.5).floor() as usize;
        // the comb reads up to 4x the longest lag (+1 for interpolation).
        let ac_len = n.min(lag_max_wanted * COMB_HARMONICS[COMB_HARMONICS.len() - 1] + 2);
        let mut ac = vec![0.0; ac_len];
        for (lag, a) in ac.iter_mut().enumerate() {
            let mut s = 0.0;
            for i in lag..n {
                s += self.hist[i] * self.hist[i - lag];
            }
            *a = s / denom;
        }
        if self.ac_avg.len() != ac_len {
            self.ac_avg = ac;
        } else {
            let k = 1.0 - (-dt / AC_AVG_TAU_S).exp();
            for i in 0..ac_len {
                self.ac_avg[i] += (ac[i] - self.ac_avg[i]) * k;
            }
        }
        let ac = std::mem::take(&mut self.ac_avg);
        self.estimate_from(&ac, n, mean, activity, conf_k, lag_min, lag_max_wanted);
        self.ac_avg = ac;
    }

    #[allow(clippy::too_many_arguments)]
    fn estimate_from(&mut self, ac: &[f64], n: usize, mean: f64, activity: f64, conf_k: f64, lag_min: usize, lag_max_wanted: usize) {
        let lag_max = (ac.len() as i64 - 2).min(lag_max_wanted as i64);
        if lag_max <= lag_min as i64 {
            self.conf += (0.0 - self.conf) * conf_k;
            self.restore_history(n, mean);
            return;
        }
        let nl = lag_max as usize - lag_min + 1;
        let mut scores = vec![0.0; nl];
        let mut best_i = 0;
        for i in 0..nl {
            scores[i] = self.score_lag(ac, (lag_min + i) as f64);
            if scores[i] > scores[best_i] {
                best_i = i;
            }
        }
        let best = scores[best_i];
        if best <= 0.0 {
            self.conf += (0.0 - self.conf) * conf_k;
            self.restore_history(n, mean);
            return;
        }
        let offset = if best_i > 0 && best_i < nl - 1 { parabolic(scores[best_i - 1], best, scores[best_i + 1]) } else { 0.0 };
        let cand_lag = (lag_min + best_i) as f64 + offset;
        let cand_tbeat = cand_lag / self.rate_hz;

        let inc_lag = self.tbeat_target * self.rate_hz;
        let inc_score = self.score_lag(ac, inc_lag);
        let (lock_lag, lock_score) = if best > inc_score * TEMPO_SWITCH_MARGIN || inc_score <= 0.0 {
            self.tbeat_target = clamp(cand_tbeat, 60.0 / BPM_MAX, 60.0 / BPM_MIN);
            (cand_lag, best)
        } else {
            (inc_lag, inc_score)
        };

        // confidence from the score spread
        let mut sorted = scores.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let med = if nl % 2 == 1 { sorted[nl / 2] } else { 0.5 * (sorted[nl / 2 - 1] + sorted[nl / 2]) };
        let mut s_mean = 0.0;
        for s in &scores {
            s_mean += s;
        }
        s_mean /= nl as f64;
        let mut var = 0.0;
        for s in &scores {
            var += (s - s_mean) * (s - s_mean);
        }
        let std = (var / nl as f64).sqrt();
        let prom = (lock_score - med) / (sorted[nl - 1] - med + 1e-12);
        let z = (best - med) / (std + 1e-12);
        let target = clamp(prom, 0.0, 1.0) * clamp((z - 1.0) / 2.0, 0.0, 1.0) * clamp(activity * 12.0, 0.0, 1.0);
        self.conf += (target - self.conf) * conf_k;

        self.restore_history(n, mean);
        self.phase_err = if self.conf > CONF_GATE {
            match self.measure_dp_phase(lock_lag) {
                Some(e) => {
                    self.phase_source = PhaseSource::Dp;
                    e
                }
                None => {
                    self.phase_source = PhaseSource::Comb;
                    self.measure_phase_error(n, lock_lag)
                }
            }
        } else {
            0.0
        };
    }

    fn restore_history(&mut self, n: usize, mean: f64) {
        for i in 0..n {
            self.hist[i] += mean;
        }
    }

    /// Phase from the DP over the look-ahead window: the best beat sequence for the past AND the future rows, then
    /// how far the drawn row sits past its last beat. None = no usable window.
    fn measure_dp_phase(&self, lag: f64) -> Option<f64> {
        if self.la_odf.len() < 8 || self.la_cur < 2 {
            return None;
        }
        let period = lag / self.rate_hz * self.la_rate; // history lag (feed rate) -> window rows
        if period < 2.0 {
            return None;
        }
        let beats = dp_beat_track(&self.la_odf, period);
        let past = beats.iter().rev().find(|b| **b <= self.la_cur)?;
        if beats.len() < LOOKAHEAD_MIN_BEATS {
            return None;
        }
        let measured = modp((self.la_cur - past) as f64 / period, 1.0);
        Some(wrap_signed(measured - frac(self.count + self.ahead)))
    }

    fn measure_phase_error(&self, n: usize, lag: f64) -> f64 {
        let l = lag.max(2.0);
        let n_off = l.ceil() as usize;
        if (n as f64) < l * 2.0 {
            return 0.0;
        }
        let k_max = PHASE_COMB_BEATS.min(((n - 1) as f64 / l) as usize);
        if k_max < 1 {
            return 0.0;
        }
        let newest = n as i64 - 1;
        let mut best_off = 0;
        let mut best_val = -1.0;
        let mut vals = vec![0.0; n_off];
        for off in 0..n_off {
            let mut total = 0.0;
            let mut w = 1.0;
            for k in 0..k_max {
                let idx = newest - off as i64 - (k as f64 * l + 0.5).floor() as i64;
                if idx < 0 {
                    break;
                }
                total += w * self.hist[idx as usize];
                w *= PHASE_COMB_DECAY;
            }
            vals[off] = total;
            if total > best_val {
                best_val = total;
                best_off = off;
            }
        }
        if best_val <= 0.0 {
            return 0.0;
        }
        let best_pos = if best_off > 0 && best_off < n_off - 1 {
            best_off as f64 + parabolic(vals[best_off - 1], vals[best_off], vals[best_off + 1])
        } else {
            best_off as f64
        };
        let measured = modp(best_pos / l, 1.0);
        wrap_signed(measured - frac(self.count + self.ahead))
    }
}

pub fn parabolic(lo: f64, mid: f64, hi: f64) -> f64 {
    let denom = lo - 2.0 * mid + hi;
    if denom.abs() < 1e-12 {
        return 0.0;
    }
    clamp(0.5 * (lo - hi) / denom, -0.5, 0.5)
}

pub fn wrap_signed(x: f64) -> f64 {
    modp(x + 0.5, 1.0) - 0.5
}

/// Java's `%` made non-negative.
pub fn modp(x: f64, m: f64) -> f64 {
    let r = x % m;
    if r < 0.0 {
        r + m
    } else {
        r
    }
}

pub fn frac(x: f64) -> f64 {
    modp(x, 1.0)
}

/// Java's Math.max(lo, Math.min(hi, x)).
pub fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    lo.max(hi.min(x))
}

/// Python's round(): halves go to the even neighbour.
pub fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

/// Ellis dynamic-programming beat tracker over a finished window (beat_track.dp_beat_track): every path is scored to
/// the end before a beat is committed, so a fill or a dropped bar loses to the grid that keeps the tempo regular.
/// `period` in rows per beat. Returns the beat rows, oldest first.
pub fn dp_beat_track(odf: &[f64], period: f64) -> Vec<usize> {
    let n = odf.len();
    if n < 4 || period < 2.0 {
        return vec![];
    }
    let mean = odf.iter().sum::<f64>() / n as f64;
    let sd = (odf.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n as f64).sqrt();
    let o: Vec<f64> = odf.iter().map(|v| if sd > 0.0 { (v - mean) / sd } else { v - mean }).collect();

    let w_lo = (round_half_even(period * 0.5) as usize).max(1);
    let w_hi = (round_half_even(period * 2.0) as usize).max(w_lo + 1);
    let l = w_hi - w_lo + 1;
    // penalty by gap, stored for gaps w_hi down to w_lo
    let rev_pen: Vec<f64> = (0..l).map(|j| -DP_TIGHTNESS * ((w_hi - j) as f64 / period).ln().powi(2)).collect();

    let mut c = vec![0.0; n];
    let mut p: Vec<i64> = vec![-1; n];
    for i in 0..n {
        if i < w_lo {
            c[i] = o[i];
            continue;
        }
        let hi = i - w_lo;
        let lo = i.saturating_sub(w_hi);
        let m = hi - lo + 1;
        let (mut best_k, mut best) = (0, f64::MIN);
        for k in 0..m {
            let sc = c[lo + k] + DP_ALPHA * rev_pen[l - m + k];
            if sc > best {
                best = sc;
                best_k = k;
            }
        }
        c[i] = o[i] + best;
        p[i] = (lo + best_k) as i64;
    }

    let loc: Vec<usize> = (1..n - 1).filter(|&i| c[i] >= c[i - 1] && c[i] >= c[i + 1]).collect();
    if loc.is_empty() {
        return vec![];
    }
    let mut v: Vec<f64> = loc.iter().map(|&i| c[i]).collect();
    v.sort_by(|a, b| a.total_cmp(b));
    let med = if v.len() % 2 == 1 { v[v.len() / 2] } else { 0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2]) };
    let thresh = 0.5 * med;
    let mut last = loc.iter().rev().find(|&&i| c[i] > thresh).copied().unwrap_or(*loc.last().unwrap()) as i64;
    let mut beats = vec![];
    while last >= 0 {
        beats.push(last as usize);
        last = p[last as usize];
    }
    beats.reverse();
    beats
}
