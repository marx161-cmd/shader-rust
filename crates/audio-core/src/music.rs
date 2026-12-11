//! The shared "music state" layer, LIVE part (shader-backdrop music_state.py without its song-cache branch, which
//! arrives with the song layer): every shader gets the same `u_ms_*` set whatever the source.
//!   - six live axes (energy, weight, density, brightness, pulse, voice), each scaled against THIS song so far;
//!   - live section changes: a sustained jump of the short-term values away from the section's mean, applied on a beat;
//!   - the music/speech gate score (level stability x onset periodicity), published for diagnosis;
//!   - the ONE published beat count: the tracker's while audio arrives, the synthetic song's when nothing plays
//!     (`idle`), with whole-beat offsets so it never jumps.
use crate::beat::round_half_even;
use crate::level::smoothstep;
use crate::synth::{self, Ms, SynthOut};
use std::collections::VecDeque;

pub const N_LIVE: usize = 6; // energy, weight, density, brightness, pulse, voice
const PULSE: usize = 4;
/// smallest live span that counts as a real change (live units)
pub const LIVE_MIN_RANGE: [f64; N_LIVE] = [0.15, 0.10, 1.5, 0.06, 0.20, 0.08];
/// change detector weights (pulse is left out: the live confidence is too jumpy to vote)
const NOVELTY_W: [f64; N_LIVE] = [1.0, 1.0, 0.8, 0.6, 0.0, 0.5];
pub const RANGE_TAU_S: f64 = 45.0;
pub const CUR_TAU_S: f64 = 0.5;
pub const PULSE_TAU_S: f64 = 2.5;
pub const WARMUP_S: f64 = 4.0;
pub const SHORT_TAU_S: f64 = 2.0;
pub const NOVELTY_ON: f64 = 0.12;
pub const NOVELTY_HOLD_S: f64 = 0.6;
pub const MIN_SECTION_BEATS: f64 = 12.0;
pub const SILENCE_LEVEL: f64 = 0.05;
pub const SILENCE_S: f64 = 1.5;
/// a drum weight rising through this = one onset
pub const ONSET_ON: f64 = 0.5;
pub const ONSET_REFRACT_S: f64 = 0.08;
pub const DENSITY_WIN_S: f64 = 2.0;
// music-vs-speech gate
pub const GATE_WIN_S: f64 = 4.0;
pub const GATE_MIN_N: usize = 24;
pub const AC_LAG_MIN_S: f64 = 0.30;
pub const AC_LAG_MAX_S: f64 = 1.00;
pub const GATE_AC_LO: f64 = 0.15;
pub const GATE_AC_HI: f64 = 0.35;
pub const GATE_CV_LO: f64 = 0.08;
pub const GATE_CV_HI: f64 = 0.25;
pub const GATE_RMS_TAU: f64 = 1.0;
pub const GATE_ENTER: f64 = 0.30;
pub const GATE_EXIT: f64 = 0.45;
pub const GATE_DOWN_S: f64 = 8.0;
pub const GATE_UP_S: f64 = 1.0;

/// level 0..1 (-60 dB floor) -> linear energy
fn e(x: f64) -> f64 {
    10f64.powf(6.0 * (x - 1.0))
}

/// song-relative scaling: a running lo/hi that snaps out to new extremes and slowly relaxes inward.
#[derive(Clone, Copy)]
struct Range {
    min_span: f64,
    lohi: Option<(f64, f64)>,
}

impl Range {
    fn rel(&mut self, x: f64, dt: f64) -> f64 {
        let (mut lo, mut hi) = self.lohi.unwrap_or((x - 0.5 * self.min_span, x + 0.5 * self.min_span));
        let a = 1.0 - (-dt / RANGE_TAU_S).exp();
        let mid = 0.5 * (lo + hi);
        lo = x.min(lo + (mid - lo) * a);
        hi = x.max(hi + (mid - hi) * a);
        self.lohi = Some((lo, hi));
        let span = (hi - lo).max(self.min_span);
        let c = 0.5 * (lo + hi);
        ((x - (c - 0.5 * span)) / span).clamp(0.0, 1.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Live,
    Synth,
}

/// one drawn row's inputs.
pub struct MusicIn<'a> {
    /// now, s (monotonic)
    pub t: f64,
    // the tap's meta features (levels 0..1; centroid as a share of 28160 Hz)
    pub rms: f64,
    pub sub: f64,
    pub bass: f64,
    pub centroid: f64,
    pub onset: f64,
    /// the drawn band row and the tonal row (levels 0..1)
    pub bands: &'a [f32],
    pub tonal: &'a [f32],
    /// kick / mid / high drum weights 0..1 (an onset = a rise through 0.5)
    pub drums: [f64; 3],
    pub beat_conf: f64,
    /// the beat tracker's count
    pub beat_count: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct MusicOut {
    /// the published beat count (tracker count + a whole-beat offset)
    pub beat_count: f64,
    pub ms: Ms,
    pub music_score: f64,
    /// what the gate wanted (diagnostic; while audio arrives the clock is always the music's)
    pub gate_mode: Mode,
}

pub struct MusicState {
    vocal: Vec<bool>,
    ranges: [Range; N_LIVE],
    cur: [f64; N_LIVE],
    short: [f64; N_LIVE],
    sec_sum: [f64; N_LIVE],
    sec_n: u64,
    sec_vals: [f64; N_LIVE],
    impact: f64,
    changes: u64,
    change_t: f64,
    change_beat: Option<f64>,
    novel_since: Option<f64>,
    pending_change: bool,
    onset_t: [f64; 3],
    onset_hist: VecDeque<f64>,
    prev_w: [f64; 3],
    silent_since: Option<f64>,
    song_t: f64,
    last_t: Option<f64>,
    pub music_score: f64,
    pub mode: Mode,
    pub_count: Option<f64>,
    pub_off: f64,
    pub_synth: bool,
    synth_origin: f64,
    synth_seed: i64,
    below: Option<f64>,
    above: Option<f64>,
    gate_hist: VecDeque<(f64, f64, f64)>,
}

impl MusicState {
    pub fn new(n_bands: usize) -> MusicState {
        let vocal = (0..n_bands)
            .map(|b| {
                let hz = 27.5 * 2f64.powf(b as f64 / 12.0);
                (300.0..=3400.0).contains(&hz)
            })
            .collect();
        MusicState {
            vocal,
            ranges: LIVE_MIN_RANGE.map(|m| Range { min_span: m, lohi: None }),
            cur: [0.5; N_LIVE],
            short: [0.5; N_LIVE],
            sec_sum: [0.0; N_LIVE],
            sec_n: 0,
            sec_vals: [0.5; N_LIVE],
            impact: 0.0,
            changes: 0,
            change_t: 0.0,
            change_beat: None,
            novel_since: None,
            pending_change: false,
            onset_t: [-1.0; 3],
            onset_hist: VecDeque::new(),
            prev_w: [0.0; 3],
            silent_since: None,
            song_t: 0.0,
            last_t: None,
            music_score: 1.0,
            mode: Mode::Live,
            pub_count: None,
            pub_off: 0.0,
            pub_synth: false,
            synth_origin: 0.0,
            synth_seed: 0,
            below: None,
            above: None,
            gate_hist: VecDeque::new(),
        }
    }

    /// a new track started: the song-relative ranges and the gate start from scratch.
    pub fn new_track(&mut self) {
        self.reset_song();
        self.mode = Mode::Live;
        self.below = None;
        self.above = None;
        self.gate_hist.clear();
    }

    fn reset_song(&mut self) {
        self.song_t = 0.0;
        for r in self.ranges.iter_mut() {
            r.lohi = None;
        }
        self.sec_n = 0;
        self.sec_sum = [0.0; N_LIVE];
        self.change_beat = None;
    }

    fn onsets(&mut self, w: [f64; 3], t: f64) -> f64 {
        for k in 0..3 {
            if w[k] >= ONSET_ON && ONSET_ON > self.prev_w[k] && t - self.onset_t[k] > ONSET_REFRACT_S {
                self.onset_t[k] = t;
                self.onset_hist.push_back(t);
            }
            self.prev_w[k] = w[k];
        }
        let cut = t - DENSITY_WIN_S;
        while self.onset_hist.front().is_some_and(|x| *x < cut) {
            self.onset_hist.pop_front();
        }
        self.onset_hist.len() as f64 / DENSITY_WIN_S
    }

    fn live_raw(&mut self, i: &MusicIn) -> [f64; N_LIVE] {
        let rms = (1.5 * i.rms - 0.5).clamp(0.0, 1.0);
        let e_rms = e(i.rms) + 1e-12;
        let weight = (e(i.sub) + e(i.bass)) / e_rms;
        let hz = (i.centroid * 28160.0).max(20.0);
        let bright = ((hz / 20.0).log2() / (16000.0f64 / 20.0).log2()).min(1.0);
        let density = self.onsets(i.drums, i.t);
        let voice = if i.bands.len() == self.vocal.len() && i.tonal.len() == self.vocal.len() {
            let mut et = 0.0;
            let mut eb = 0.0;
            for b in 0..self.vocal.len() {
                if self.vocal[b] {
                    et += e((i.tonal[b] as f64).clamp(0.0, 1.0));
                }
                eb += e((i.bands[b] as f64).clamp(0.0, 1.0));
            }
            et / (eb + 1e-12)
        } else {
            0.0
        };
        [rms, weight.min(1.0), density, bright, i.beat_conf, voice.min(1.0)]
    }

    fn live(&mut self, raw: [f64; N_LIVE], dt: f64, t: f64, beat_count: f64) {
        if raw[0] < SILENCE_LEVEL {
            let since = *self.silent_since.get_or_insert(t);
            if t - since >= SILENCE_S {
                self.reset_song();
            }
            return;
        }
        self.silent_since = None;
        let a_cur = 1.0 - (-dt / CUR_TAU_S).exp();
        let a_short = 1.0 - (-dt / SHORT_TAU_S).exp();
        let a_pulse = 1.0 - (-dt / PULSE_TAU_S).exp();
        for k in 0..N_LIVE {
            let r = self.ranges[k].rel(raw[k], dt);
            self.cur[k] += (r - self.cur[k]) * if k == PULSE { a_pulse } else { a_cur };
            self.short[k] += (r - self.short[k]) * a_short;
        }
        self.song_t += dt;
        if self.song_t < WARMUP_S {
            return;
        }
        for k in 0..N_LIVE {
            self.sec_sum[k] += self.cur[k];
        }
        self.sec_n += 1;
        for k in 0..N_LIVE {
            self.sec_vals[k] = self.sec_sum[k] / self.sec_n as f64;
        }
        let change_beat = *self.change_beat.get_or_insert(beat_count);
        // change detection: short-term vs this section's mean, held, with a minimum section length
        let nov = ((0..N_LIVE).map(|k| NOVELTY_W[k] * (self.short[k] - self.sec_vals[k]).powi(2)).sum::<f64>() / NOVELTY_W.iter().sum::<f64>()).sqrt();
        let old_enough = beat_count - change_beat >= MIN_SECTION_BEATS && self.sec_n > 60;
        if nov > NOVELTY_ON && old_enough {
            let since = *self.novel_since.get_or_insert(t);
            if t - since >= NOVELTY_HOLD_S {
                self.pending_change = true;
            }
        } else {
            self.novel_since = None;
        }
        // apply on the next beat
        if self.pending_change && beat_count.rem_euclid(1.0) < 0.25 {
            self.pending_change = false;
            self.novel_since = None;
            self.impact = (2.0 * (self.short[0] - self.sec_vals[0])).clamp(0.0, 1.0);
            self.changes += 1;
            self.change_t = t;
            self.change_beat = Some(beat_count);
            self.sec_sum = self.short;
            self.sec_n = 1;
        }
    }

    /// music score 0..1 over the rolling window: level stability, modulated by the onset-autocorrelation peak.
    fn classify(&mut self, rms: f64, onset: f64, t: f64) -> f64 {
        self.gate_hist.push_back((t, rms, onset));
        while self.gate_hist.front().is_some_and(|x| t - x.0 > GATE_WIN_S) {
            self.gate_hist.pop_front();
        }
        let n = self.gate_hist.len();
        if n < GATE_MIN_N {
            return self.music_score; // warm-up: hold the last verdict
        }
        let dt_avg = (self.gate_hist[n - 1].0 - self.gate_hist[0].0) / (n - 1).max(1) as f64;
        // low-pass the level first: the raw rms carries the BEAT itself, so a hard 4/4 would read as unstable
        let a = if dt_avg > 0.0 { (-dt_avg / GATE_RMS_TAU).exp() } else { 0.0 };
        let mut acc = self.gate_hist[0].1;
        let mut sm = Vec::with_capacity(n);
        for x in self.gate_hist.iter() {
            acc = x.1 + a * (acc - x.1);
            sm.push(acc);
        }
        let mean = sm.iter().sum::<f64>() / n as f64;
        let std = (sm.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n as f64).sqrt();
        let cv = if mean > 1e-6 { std / mean } else { 1.0 };
        let om = self.gate_hist.iter().map(|x| x.2).sum::<f64>() / n as f64;
        let o: Vec<f64> = self.gate_hist.iter().map(|x| x.2 - om).collect();
        let denom: f64 = o.iter().map(|v| v * v).sum();
        let mut peak = 0.0;
        if denom > 1e-9 && dt_avg > 0.0 {
            let lo = (AC_LAG_MIN_S / dt_avg) as usize;
            let hi = ((AC_LAG_MAX_S / dt_avg) as usize).min(n - 1);
            if hi > lo {
                peak = (lo..=hi).map(|lag| (lag..n).map(|i| o[i] * o[i - lag]).sum::<f64>() / denom).fold(f64::MIN, f64::max);
            }
        }
        let steady = 1.0 - smoothstep(GATE_CV_LO, GATE_CV_HI, cv.min(1.0));
        steady * (0.7 + 0.3 * smoothstep(GATE_AC_LO, GATE_AC_HI, peak))
    }

    fn gate(&mut self, score: f64, t: f64) {
        if score < GATE_ENTER {
            let b = *self.below.get_or_insert(t);
            self.above = None;
            if self.mode != Mode::Synth && t - b >= GATE_DOWN_S {
                self.mode = Mode::Synth;
            }
        } else if score > GATE_EXIT {
            let a = *self.above.get_or_insert(t);
            self.below = None;
            if self.mode != Mode::Live && t - a >= GATE_UP_S {
                self.mode = Mode::Live;
            }
        } else {
            self.below = None;
            self.above = None;
        }
    }

    fn dt(&mut self, t: f64) -> f64 {
        let dt = match self.last_t {
            None => 1.0 / 60.0,
            Some(l) => (t - l).clamp(1e-3, 0.25),
        };
        self.last_t = Some(t);
        dt
    }

    /// No fresh audio at all (nothing playing): feed the gate silence; after its hold the synthetic song takes over
    /// from wherever the count is, starting at the next whole beat. None = still holding the last live values.
    /// `flywheel` = the beat tracker's count if the host keeps it running through the pause: the published count then
    /// keeps following it until the synthetic song starts, so that start is seamless (the Python original freezes
    /// the count for those seconds; pass None for that behaviour).
    pub fn idle(&mut self, t: f64, flywheel: Option<f64>) -> Option<SynthOut> {
        let dt = self.dt(t);
        self.music_score = self.classify(0.0, 0.0, t);
        self.gate(self.music_score, t);
        if self.mode != Mode::Synth {
            if let (Some(c), false) = (flywheel, self.pub_synth) {
                self.pub_count = Some(c + self.pub_off);
            }
            return None;
        }
        let mut c = self.pub_count.unwrap_or(0.0);
        if !self.pub_synth {
            self.synth_origin = c.ceil();
            self.synth_seed = ((t * 1000.0) as i64) & 0xFFFFFF;
        }
        let pos = (c - self.synth_origin).max(0.0);
        c += dt * synth::bpm_at(pos, self.synth_seed) / 60.0;
        self.pub_count = Some(c);
        self.pub_synth = true;
        Some(synth::uniforms_at(c, self.synth_origin, self.synth_seed))
    }

    /// One drawn row with fresh audio: the published count follows the beat tracker (the music's own clock).
    /// No fresh audio, but a KNOWN SONG is steering the beat (the phone showing the desktop's song, a paused player):
    /// the published count simply follows the tracker; the gate and the synthetic song stay out of it.
    pub fn follow(&mut self, t: f64, tracker_count: f64) -> f64 {
        self.last_t = Some(t);
        if self.pub_synth {
            self.pub_off = round_half_even(self.pub_count.unwrap_or(tracker_count) - tracker_count);
            self.pub_synth = false;
        }
        self.mode = Mode::Live;
        self.below = None;
        self.above = None;
        let c = tracker_count + self.pub_off;
        self.pub_count = Some(c);
        c
    }

    /// the published beat count as of the last call
    pub fn published_count(&self) -> Option<f64> {
        self.pub_count
    }

    pub fn update(&mut self, i: &MusicIn) -> MusicOut {
        let t = i.t;
        let dt = self.dt(t);
        self.music_score = self.classify(i.rms, i.onset, t);
        self.gate(self.music_score, t);
        let gate_mode = self.mode;
        self.mode = Mode::Live;
        self.below = None;
        self.above = None;
        if self.pub_count.is_none() {
            self.pub_count = Some(i.beat_count);
        }
        if self.pub_synth {
            // back from the synthetic song: a WHOLE-beat offset keeps the count continuous, the phase is the music's
            self.pub_off = round_half_even(self.pub_count.unwrap() - i.beat_count);
            // (the Python original means to re-anchor the section timer here, but that branch never runs; kept as is)
        }
        let pbc = i.beat_count + self.pub_off;
        self.pub_count = Some(pbc);
        self.pub_synth = false;
        let raw = self.live_raw(i);
        self.live(raw, dt, t, pbc);
        let ax = |v: &[f64; N_LIVE]| [v[0], v[1], v[2], v[3], v[4], v[5], -1.0, self.impact];
        MusicOut {
            beat_count: pbc,
            ms: Ms {
                source: 0.0,
                cur: ax(&self.cur),
                sec: ax(&self.sec_vals),
                next: [-1.0; 8],
                change: self.changes as f64,
                change_age: t - self.change_t,
                next_in: -1.0,
                drop_in: -1.0,
                bar_phase: pbc.rem_euclid(4.0) / 4.0,
                repeat: -1.0,
                song_pos: -1.0,
            },
            music_score: self.music_score,
            gate_mode,
        }
    }
}
