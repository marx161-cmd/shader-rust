//! The engine: every module of this crate wired into one "row in, block out" step. Pure like the rest: the host
//! pushes one band row per 1/60 s with its audio time, and gets the block for the row that is being HEARD now.
//!
//! Timing. Each band's filter delays it differently (filters.rs), so band b of the heard moment k is read `shift_b`
//! rows later; a row is complete once its slowest band has arrived (`max_shift` rows, ~0.28 s). The drawn row sits
//! max(host delay, max_shift) behind the newest: on the desktop that is the speaker delay (the picture waits for
//! the sound), on the phone just the filter delay. Whatever lies between "complete" and "drawn" is look-ahead: the
//! accents are found before their row is drawn, and the beat phase sees the future side of the grid.
use crate::accents::{AccentStream, ACCENTS};
use crate::beat::{LOOKAHEAD_FUTURE_S, LOOKAHEAD_PAST_S};
use crate::block::Block;
use crate::clock::{BeatClock, Event, SongRef};
use crate::filters;
use crate::held::HeldTone;
use crate::music::{Mode, MusicIn, MusicState};
use crate::notes::{drum_weights, NoteCleanup};
use crate::rows::{LightSplit, RecentAccents, DRUM_SPANS};
use crate::N_BANDS;
use std::collections::VecDeque;

/// s of rows kept (must cover the largest delay + the look-ahead's past side)
const KEEP_S: f64 = 8.0;
/// rows further apart than this (pause, sink idle) restart the accent streams and the row history
pub const GAP_RESET_S: f64 = 0.5;
/// the look-ahead phase is used only when at least this much future is available
const MIN_FUTURE_S: f64 = 0.25;

#[derive(Clone)]
pub struct Config {
    /// rows per second the host delivers
    pub rate_hz: f64,
    /// how far the heard sound is behind the tap, s (desktop: the speaker delay; phone: 0)
    pub delay_s: f64,
    /// Butterworth order per octave + sample rate of the tap's filter bank
    pub orders: [u8; 10],
    pub fs: f64,
    /// line the bands up by their filter delays
    pub band_delay_comp: bool,
    /// run the note cleanup (the costliest part; off = the clean row and chord stay empty)
    pub notes: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config { rate_hz: crate::NOMINAL_RATE_HZ, delay_s: 0.0, orders: filters::DEFAULT_ORDERS, fs: filters::FS_DEFAULT, band_delay_comp: true, notes: true }
    }
}

struct Row {
    t: f64,
    bands: [f32; N_BANDS],
    meta: [f32; 11],
}

/// What a known, playing song adds to one row (the song layer: crate song-core, or a host that forwards a beat map).
/// Everything None / empty = live analysis only.
#[derive(Clone, Copy, Default)]
pub struct SongFrame {
    /// the song's beat map at the heard moment
    pub beat: Option<SongRef>,
    /// per drum (kick, snare, hats): (age s, envelope strength) of its newest ANALYSED hit; replaces the live accents
    pub hits: Option<[Option<(f64, f64)>; 3]>,
    /// analysed stem levels 0..1 (bass, tonal); None keeps the live value
    pub levels: [Option<f64>; 2],
    /// the analysed song's u_ms_* set; replaces the live one
    pub ms: Option<crate::synth::Ms>,
    /// the song layer's own section-change counter (added to the live one so the published counter never runs back)
    pub ms_changes: f64,
    /// 1 when a song layer feeds this frame (readers then skip their own song overlays)
    pub layer: bool,
}

pub struct Engine {
    cfg: Config,
    shift: [usize; N_BANDS],
    max_shift: usize,
    /// raw rows, newest last; `first` = the row number of raw[0]
    raw: VecDeque<Row>,
    /// delay-compensated rows + the kick stream's flux, for row numbers comp_first ..
    comp: VecDeque<([f32; N_BANDS], f64, f64)>,
    comp_first: u64,
    n_rows: u64,
    acc: Vec<AccentStream>,
    recent: RecentAccents,
    split: LightSplit,
    pub clock: BeatClock,
    held: HeldTone,
    music: MusicState,
    notes: Option<NoteCleanup>,
    last_now: Option<f64>,
    /// the live section-change counter as of the last row with audio
    live_changes: f64,
    la: Vec<f64>,
    pub block: Block,
}

impl Engine {
    pub fn new(cfg: Config) -> Engine {
        let mut shift = [0usize; N_BANDS];
        if cfg.band_delay_comp {
            for (b, d) in filters::delays_s(N_BANDS, &cfg.orders, cfg.fs).iter().enumerate() {
                shift[b] = (d * cfg.rate_hz).round() as usize;
            }
        }
        let max_shift = shift.iter().copied().max().unwrap_or(0);
        Engine {
            shift,
            max_shift,
            raw: VecDeque::new(),
            comp: VecDeque::new(),
            comp_first: 0,
            n_rows: 0,
            acc: ACCENTS.iter().map(|p| AccentStream::new(*p, cfg.rate_hz)).collect(),
            recent: RecentAccents::default(),
            split: LightSplit::new(),
            clock: BeatClock::new(),
            held: HeldTone::new(),
            music: MusicState::new(N_BANDS),
            notes: cfg.notes.then(|| NoteCleanup::new(&cfg.orders, cfg.fs)),
            last_now: None,
            live_changes: 0.0,
            la: Vec::new(),
            block: Block::default(),
            cfg,
        }
    }

    pub fn set_delay(&mut self, delay_s: f64) {
        self.cfg.delay_s = delay_s.max(0.0);
    }

    /// rows between the newest row and the drawn one
    pub fn drawn_lag_rows(&self) -> usize {
        ((self.cfg.delay_s * self.cfg.rate_hz).round() as usize).max(self.max_shift)
    }

    pub fn event(&mut self, now_ns: i64, ev: &Event) {
        self.clock.event(now_ns, ev);
    }

    /// a new track started (the song layer / host knows): song-relative scales start over.
    pub fn new_track(&mut self) {
        self.music.new_track();
    }

    /// One fresh row from the tap. `t_audio` = its time on the tap's clock, `now_ns` = the host's monotonic clock,
    /// `song` = what the playing known song adds for the DRAWN moment (`SongFrame::default()` = nothing).
    /// Returns true when the block was updated (false while the history is still filling).
    pub fn push_row(&mut self, t_audio: f64, bands: &[f32], meta: [f32; 11], now_ns: i64, song: &SongFrame) -> bool {
        if self.raw.back().is_some_and(|r| t_audio - r.t > GAP_RESET_S || t_audio < r.t) {
            // the audio stopped for a while: no flux across the hole, no stale rows
            self.raw.clear();
            self.comp.clear();
            self.comp_first = self.n_rows;
            self.acc.iter_mut().for_each(AccentStream::reset);
            self.recent.clear();
        }
        if self.raw.is_empty() {
            self.comp_first = self.n_rows;
            self.comp.clear();
        }
        let mut row = Row { t: t_audio, bands: [0.0; N_BANDS], meta };
        for b in 0..N_BANDS {
            let v = bands[b];
            row.bands[b] = if v.is_finite() { v } else { 0.0 };
        }
        self.raw.push_back(row);
        self.n_rows += 1;
        let keep = (KEEP_S * self.cfg.rate_hz) as usize;
        while self.raw.len() > keep {
            self.raw.pop_front();
        }
        // row numbers: raw[i] is number raw_first + i
        let raw_first = self.n_rows - self.raw.len() as u64;
        let newest = self.n_rows - 1;

        // 1. the newest COMPLETE row (every band's delayed source has arrived): compensate it, find its accents
        if newest < raw_first + self.max_shift as u64 {
            return false;
        }
        let f = newest - self.max_shift as u64;
        let fi = (f - raw_first) as usize;
        let mut c = [0f32; N_BANDS];
        for b in 0..N_BANDS {
            c[b] = self.raw[fi + self.shift[b]].bands[b];
        }
        let tf = self.raw[fi].t;
        // audio time -> when it is HEARD on the host clock: the drawn row (lag rows behind the newest) is heard now
        let heard_off = now_ns as f64 / 1e9 - tf + (self.drawn_lag_rows() - self.max_shift) as f64 / self.cfg.rate_hz;
        for (d, a) in self.acc.iter_mut().enumerate() {
            if let Some(x) = a.feed(&c, tf) {
                self.recent.push(&x);
                self.block.push_accent(x.t + heard_off, x.strength, d as u8);
            }
        }
        self.comp.push_back((c, self.acc[0].last_flux, tf));
        while self.comp.len() > keep {
            self.comp.pop_front();
            self.comp_first += 1;
        }

        // 2. the drawn row
        let lag = self.drawn_lag_rows() as u64;
        if newest < self.comp_first + lag {
            return false;
        }
        let d = newest - lag;
        let di = (d - self.comp_first) as usize;
        let (row, _, td) = self.comp[di];
        let meta = if d >= raw_first { self.raw[(d - raw_first) as usize].meta } else { meta };
        let now = now_ns as f64 / 1e9;
        let dt = self.last_now.map(|l| (now - l).clamp(0.0, 0.25)).unwrap_or(1.0 / self.cfg.rate_hz);
        self.last_now = Some(now);

        // 3. light split, gated by the accents known at the drawn moment
        let hits = song.hits.unwrap_or_else(|| self.recent.last(td));
        let sp = self.split.step(&row, td, hits);
        let (drums, bass, tonal, onset, resid) = (sp.drums, sp.bass, sp.tonal, sp.onset, sp.resid);
        let (env, stems) = (sp.env, [sp.stem_drums, song.levels[0].unwrap_or(sp.stem_bass), song.levels[1].unwrap_or(sp.stem_tonal)]);
        let mut unit = [0.0; 3];
        for k in 0..3 {
            unit[k] = hits[k].map(|(age, _)| (-age / DRUM_SPANS[k].2).exp()).unwrap_or(0.0);
        }

        // 4. beat: look-ahead window of the kick flux around the drawn row, then the clock
        let future = self.comp.len() - 1 - di;
        if future as f64 / self.cfg.rate_hz >= MIN_FUTURE_S {
            let lp = (LOOKAHEAD_PAST_S * self.cfg.rate_hz) as usize;
            let lf = (LOOKAHEAD_FUTURE_S * self.cfg.rate_hz) as usize;
            let (lo, hi) = (di.saturating_sub(lp), (di + lf + 1).min(self.comp.len()));
            self.la.clear();
            self.la.extend((lo..hi).map(|k| self.comp[k].1));
            self.clock.tracker.set_lookahead(&self.la, di - lo, self.cfg.rate_hz);
        } else {
            self.clock.tracker.clear_lookahead();
        }
        let beat = self.clock.frame(&resid, td, now_ns, song.beat);

        // 5. held tones, clean notes
        let (held, pitch) = self.held.update(&tonal, now);
        let w = drum_weights(&row, self.split.follower(), unit);
        let b = &mut self.block;
        if let Some(n) = self.notes.as_mut() {
            let o = n.step(&row, Some(&w), dt);
            b.rows[6] = o.clean;
            b.chord = o.chord;
            b.set("chord_id", &[o.chord_id as f64]);
            b.set("chord_score", &[o.chord_score]);
        }

        // 6. music state (owns the published beat count)
        let m = self.music.update(&MusicIn { t: now, rms: meta[0] as f64, sub: meta[1] as f64, bass: meta[2] as f64, centroid: meta[8] as f64, onset: meta[10] as f64, bands: &row, tonal: &tonal, drums: unit, beat_conf: beat.conf, beat_count: beat.count });

        // 7. the block
        b.seq = b.seq.wrapping_add(1);
        b.t_write_ns = now_ns;
        b.t_audio = td;
        b.beat_count = m.beat_count;
        b.beat_rate = beat.rate_per_sec;
        b.rows[0] = row;
        b.rows[1] = drums;
        b.rows[2] = bass;
        b.rows[3] = tonal;
        b.rows[4] = onset;
        for k in 0..N_BANDS {
            b.rows[5][k] = w[k] as f32;
        }
        b.meta = meta;
        b.set("u_tbeat", &[beat.tbeat]);
        b.set("u_beat_phase", &[m.beat_count.rem_euclid(1.0)]);
        b.set("u_beat_count", &[m.beat_count]);
        b.set("u_beat_conf", &[beat.conf]);
        b.set("u_beat_bpm", &[beat.bpm]);
        b.set("u_beat_bar_phase", &[beat.bar_phase]);
        b.set("beat_source", &[beat.source as u8 as f64]);
        b.set("beat_odf", &[self.clock.tracker.last_odf()]);
        b.set("u_kick", &[env[0]]);
        b.set("u_drum_mid", &[env[1]]);
        b.set("u_drum_high", &[env[2]]);
        b.set("u_stem_drums", &[stems[0]]);
        b.set("u_stem_bass", &[stems[1]]);
        b.set("u_stem_tonal", &[stems[2]]);
        b.set("u_held", &[held]);
        b.set("u_held_pitch", &[pitch]);
        let mut ms = song.ms.unwrap_or(m.ms);
        self.live_changes = m.ms.change;
        ms.change = m.ms.change + song.ms_changes;
        set_ms(b, &ms);
        b.set("song_layer", &[if song.layer { 1.0 } else { 0.0 }]);
        b.set("music_score", &[m.music_score]);
        b.set("mode", &[0.0]);
        b.set("gate_mode", &[if m.gate_mode == Mode::Synth { 1.0 } else { 0.0 }]);
        b.set("tap_bpm", &[self.clock.tap_bpm().unwrap_or(0.0)]);
        b.set("rate_hz", &[self.cfg.rate_hz]);
        b.set("delay_s", &[lag as f64 / self.cfg.rate_hz]);
        true
    }

    /// No fresh audio (nothing playing): call this once per 1/60 s instead of `push_row`. The beat keeps running at
    /// its last tempo; after the gate's hold the synthetic song takes over. The band rows fall silent.
    pub fn idle(&mut self, now_ns: i64, song: &SongFrame) {
        let now = now_ns as f64 / 1e9;
        self.last_now = Some(now);
        let silent = [0f32; N_BANDS];
        self.clock.tracker.clear_lookahead();
        let beat = self.clock.frame(&silent, now, now_ns, song.beat);
        // a known song steering the beat (the phone showing the desktop's song, a paused player) is not "nothing
        // plays": no gate, no synthetic song -- the song's own values go out
        let syn = if song.beat.is_some() {
            self.music.follow(now, beat.count);
            None
        } else {
            self.music.idle(now, Some(beat.count))
        };
        let b = &mut self.block;
        b.seq = b.seq.wrapping_add(1);
        b.t_write_ns = now_ns;
        for r in b.rows.iter_mut() {
            *r = silent;
        }
        b.meta = [0.0; 11];
        for n in ["u_stem_drums", "u_stem_bass", "u_stem_tonal", "u_held"] {
            b.set(n, &[0.0]);
        }
        b.set("u_held_pitch", &[-1.0]);
        b.set("song_layer", &[if song.layer { 1.0 } else { 0.0 }]);
        b.set("music_score", &[self.music.music_score]);
        b.set("tap_bpm", &[self.clock.tap_bpm().unwrap_or(0.0)]);
        match syn {
            Some(u) => {
                b.beat_count = u.beat_count;
                b.beat_rate = u.beat_bpm / 60.0;
                b.set("u_tbeat", &[60.0 / u.beat_bpm]);
                b.set("u_beat_phase", &[u.beat_phase]);
                b.set("u_beat_count", &[u.beat_count]);
                b.set("u_beat_conf", &[1.0]);
                b.set("u_beat_bpm", &[u.beat_bpm]);
                b.set("u_beat_bar_phase", &[u.ms.bar_phase]);
                b.set("u_kick", &[u.kick]);
                b.set("u_drum_mid", &[u.drum_mid]);
                b.set("u_drum_high", &[u.drum_high]);
                set_ms(b, &u.ms);
                b.set("mode", &[1.0]);
                b.set("gate_mode", &[1.0]);
            }
            None => {
                // still holding: the last music values stay, the beat runs on
                let c = self.music.published_count().unwrap_or(beat.count);
                b.beat_count = c;
                b.beat_rate = beat.rate_per_sec;
                b.set("u_beat_phase", &[c.rem_euclid(1.0)]);
                b.set("u_beat_count", &[c]);
                b.set("u_beat_conf", &[beat.conf]);
                b.set("u_beat_bar_phase", &[beat.bar_phase]);
                b.set("u_tbeat", &[beat.tbeat]);
                b.set("u_beat_bpm", &[beat.bpm]);
                // the song's analysed hits keep the drum values alive (there are no bands to gate a drums row with)
                for (k, n) in ["u_kick", "u_drum_mid", "u_drum_high"].iter().enumerate() {
                    let e = match song.hits.and_then(|h| h[k]) {
                        Some((age, st)) if age >= 0.0 => st * (-age / DRUM_SPANS[k].2).exp(),
                        _ => 0.0,
                    };
                    b.set(n, &[e]);
                }
                if let Some(v) = song.levels[0] {
                    b.set("u_stem_bass", &[v]);
                }
                if let Some(v) = song.levels[1] {
                    b.set("u_stem_tonal", &[v]);
                }
                if let Some(mut ms) = song.ms {
                    ms.change += self.live_changes;
                    set_ms(b, &ms);
                }
                b.set("mode", &[0.0]);
            }
        }
        b.set("beat_source", &[if syn.is_some() { 0.0 } else { beat.source as u8 as f64 }]);
    }
}

fn set_ms(b: &mut Block, m: &crate::synth::Ms) {
    b.set("u_ms_source", &[m.source]);
    b.set("u_ms_cur_a", &m.cur[..4]);
    b.set("u_ms_cur_b", &m.cur[4..]);
    b.set("u_ms_sec_a", &m.sec[..4]);
    b.set("u_ms_sec_b", &m.sec[4..]);
    b.set("u_ms_next_a", &m.next[..4]);
    b.set("u_ms_next_b", &m.next[4..]);
    b.set("u_ms_change", &[m.change]);
    b.set("u_ms_change_age", &[m.change_age]);
    b.set("u_ms_next_in", &[m.next_in]);
    b.set("u_ms_drop_in", &[m.drop_in]);
    b.set("u_ms_bar_phase", &[m.bar_phase]);
    b.set("u_ms_repeat", &[m.repeat]);
    b.set("u_ms_song_pos", &[m.song_pos]);
}
