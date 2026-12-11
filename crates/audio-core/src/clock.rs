//! The beat clock around the tracker: who steers the beat right now, and the tap-tempo gesture. Base = the phone's
//! ShaderEditor beat/BeatClock.java (2026-10-10 .. v125), minus everything Android (media session, files, touch
//! plumbing): the host hands in rows, timed events and, when a cached song plays, where its beat map is.
//!
//! Priority: a cached song's beat map > tap tempo > the live tracker. Body knocks are rhythm onsets for the live
//! tracker; a tap-tempo lock comes only from the deliberate gesture (or a ready list of tap times from the host).
//! All event times are nanoseconds on the host's monotonic clock.
use crate::beat::{modp, BeatTracker, BPM_MAX, BPM_MIN, CONF_GATE};

/// at least this many even taps switch tap tempo on; exactly one tap switches it off.
pub const TAP_MIN: usize = 4;
/// every tap interval must be within this share of their median.
pub const TAP_TOL: f64 = 0.15;
/// the tapping finger must lift again within this.
pub const TAP_UP_MAX_NS: i64 = 350_000_000;
/// a knock counts as loud as the loudest recent onset times this.
pub const TAP_ONSET: f64 = 1.0;

// Android MotionEvent masked actions (the phone host forwards them as they are)
pub const ACTION_DOWN: i32 = 0;
pub const ACTION_UP: i32 = 1;
pub const ACTION_CANCEL: i32 = 3;
pub const ACTION_POINTER_DOWN: i32 = 5;
pub const ACTION_POINTER_UP: i32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Source {
    None = 0,
    Live = 1,
    /// a cached song playing on this device
    Map = 2,
    Tap = 3,
    /// (phone) the desktop's song, heard through its go signal
    Desktop = 4,
}

#[derive(Clone, Debug)]
pub enum Event {
    /// a touch event of the hold + tap gesture: masked action, pointer count incl. the acting one, its pointer id.
    Touch { action: i32, pointers: i32, id: i32, t_ns: i64 },
    /// a finished list of tap times (a host without multi-touch: pad button, remote): judged like a gesture.
    Taps(Vec<i64>),
    /// tap tempo off (wallpaper hidden, or asked for).
    TapOff,
    /// a knock on the device's body at `t_ns`: a rhythm onset.
    Knock { t_ns: i64 },
}

/// where the playing song's beat map is at this moment (from `map_lookup`), for the steering.
#[derive(Clone, Copy, Debug)]
pub struct SongRef {
    /// continuous beat index
    pub count: f64,
    pub tbeat: f64,
    /// beats per bar when the downbeats are known, else 0 (no bar lock)
    pub bpb: u32,
    /// Source::Map or Source::Desktop
    pub source: Source,
}

#[derive(Clone, Copy, Debug)]
pub struct BeatState {
    pub count: f64,
    pub rate_per_sec: f64,
    pub bpm: f64,
    pub tbeat: f64,
    pub conf: f64,
    pub phase: f64,
    pub bar_phase: f64,
    pub source: Source,
    /// when this state was true: readers extrapolate `count + rate_per_sec * dt` (at most 0.1 s ahead).
    pub t_ns: i64,
}

pub struct BeatClock {
    pub tracker: BeatTracker,
    gesture_live: bool,
    anchor_id: i32,
    tapper_down_at: i64,
    taps: Vec<i64>,
    tap_active: bool,
    tap_t0: i64,
    tap_period_ns: f64,
    song_source: Source,
    /// the last thing the tap logic decided, for the host's log ("tap 120.0 BPM (5 taps)", "tap gesture ignored: ...").
    pub tap_note: Option<String>,
}

impl Default for BeatClock {
    fn default() -> Self {
        Self::new()
    }
}

impl BeatClock {
    pub fn new() -> BeatClock {
        BeatClock {
            tracker: BeatTracker::new(),
            gesture_live: false,
            anchor_id: 0,
            tapper_down_at: 0,
            taps: Vec::new(),
            tap_active: false,
            tap_t0: 0,
            tap_period_ns: 0.0,
            song_source: Source::None,
            tap_note: None,
        }
    }

    pub fn tap_active(&self) -> bool {
        self.tap_active
    }

    /// the tap tempo in BPM while it is on.
    pub fn tap_bpm(&self) -> Option<f64> {
        self.tap_active.then(|| 60e9 / self.tap_period_ns)
    }

    pub fn event(&mut self, now_ns: i64, ev: &Event) {
        match *ev {
            Event::Knock { t_ns } => self.tracker.add_onset(TAP_ONSET, (now_ns - t_ns) as f64 / 1e9),
            Event::TapOff => {
                self.gesture_live = false;
                self.clear_tap("off");
            }
            Event::Taps(ref t) => {
                self.taps = t.clone();
                self.end_gesture();
            }
            Event::Touch { action, pointers, id, t_ns } => match action {
                ACTION_DOWN => {
                    // the holding finger
                    self.gesture_live = true;
                    self.anchor_id = id;
                    self.tapper_down_at = 0;
                    self.taps.clear();
                }
                ACTION_POINTER_DOWN if self.gesture_live => {
                    if pointers == 2 {
                        self.tapper_down_at = t_ns;
                    } else {
                        self.gesture_live = false;
                        self.tap_note = Some(format!("tap gesture voided: {pointers} fingers"));
                    }
                }
                ACTION_POINTER_UP if self.gesture_live => {
                    if id == self.anchor_id {
                        // the holding finger lifted first
                        self.end_gesture();
                    } else {
                        if self.tapper_down_at != 0 && t_ns - self.tapper_down_at <= TAP_UP_MAX_NS {
                            self.taps.push(self.tapper_down_at);
                        }
                        self.tapper_down_at = 0;
                    }
                }
                ACTION_UP if self.gesture_live => self.end_gesture(),
                ACTION_CANCEL => self.gesture_live = false,
                _ => {}
            },
        }
    }

    /// the gesture ended: 1 tap = off, TAP_MIN+ even taps = on (re-tap while on replaces the tempo).
    fn end_gesture(&mut self) {
        self.gesture_live = false;
        let n = self.taps.len();
        if n == 1 {
            self.clear_tap("off gesture");
            return;
        }
        if n < TAP_MIN {
            if n > 0 {
                self.tap_note = Some(format!("tap gesture ignored: {n} taps"));
            }
            return;
        }
        let iv: Vec<f64> = self.taps.windows(2).map(|w| (w[1] - w[0]) as f64).collect();
        let mut sorted = iv.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let med = sorted[sorted.len() / 2];
        if !(med > 0.0 && iv.iter().all(|v| (v - med).abs() <= TAP_TOL * med)) {
            self.tap_note = Some("tap gesture ignored: uneven taps".into());
            return;
        }
        // least-squares grid through the taps: time = t0 + i * period
        let base = self.taps[0];
        let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
        for (i, t) in self.taps.iter().enumerate() {
            let (x, y) = (i as f64, (t - base) as f64);
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
        }
        let nf = n as f64;
        let period = (nf * sxy - sx * sy) / (nf * sxx - sx * sx);
        let bpm = 60e9 / period;
        if !(BPM_MIN..=BPM_MAX).contains(&bpm) {
            self.tap_note = Some(format!("tap gesture ignored: {bpm:.1} BPM out of range"));
            return;
        }
        self.tap_period_ns = period;
        self.tap_t0 = base + ((sy - period * sx) / nf) as i64;
        self.tap_active = true;
        self.tap_note = Some(format!("tap {bpm:.1} BPM ({n} taps)"));
    }

    fn clear_tap(&mut self, why: &str) {
        if self.tap_active {
            self.tap_note = Some(format!("tap cleared: {why}"));
        }
        self.tap_active = false;
        self.taps.clear();
    }

    /// who steers this row: the song's map, else the taps, else nobody (the tracker listens to the music).
    fn steer(&mut self, now_ns: i64, song: Option<SongRef>) {
        match song {
            Some(r) => {
                self.song_source = r.source;
                self.tracker.set_reference_bar(modp(r.count, 1.0), r.tbeat, (r.bpb > 1).then_some(r.count), r.bpb);
            }
            None => {
                self.song_source = Source::None;
                if self.tap_active {
                    let beats = (now_ns - self.tap_t0) as f64 / self.tap_period_ns;
                    self.tracker.set_reference(modp(beats, 1.0), self.tap_period_ns / 1e9);
                } else {
                    self.tracker.clear_reference();
                }
            }
        }
    }

    /// One band row (levels 0..1). `audio_t` = the row's own time in s, `now_ns` = now; `song` = the playing cached
    /// song's map position, if any. For the look-ahead phase call `tracker.set_lookahead` before this.
    pub fn frame(&mut self, row: &[f32], audio_t: f64, now_ns: i64, song: Option<SongRef>) -> BeatState {
        self.steer(now_ns, song);
        self.tracker.update(row, audio_t, now_ns as f64 / 1e9);
        self.state(now_ns)
    }

    pub fn state(&self, now_ns: i64) -> BeatState {
        let t = &self.tracker;
        let source = match self.song_source {
            Source::Map | Source::Desktop => self.song_source,
            _ if self.tap_active => Source::Tap,
            _ if t.conf() > CONF_GATE => Source::Live,
            _ => Source::None,
        };
        BeatState {
            count: t.count(),
            rate_per_sec: 1.0 / t.tbeat().max(1e-3),
            bpm: t.bpm(),
            tbeat: t.tbeat(),
            conf: t.conf(),
            phase: modp(t.count(), 1.0),
            bar_phase: t.bar_phase(),
            source,
            t_ns: now_ns,
        }
    }
}

/// Where time `t` (s into the song) sits in a beat map `bt` (beat times, s): (continuous beat index, beat length).
/// Before the first / after the last beat the edge interval is extended. None = no usable map.
pub fn map_lookup(bt: &[f64], t: f64, median_iv: f64) -> Option<(f64, f64)> {
    if bt.len() < 2 || median_iv <= 0.0 {
        return None;
    }
    let last = bt.len() - 1;
    Some(if t <= bt[0] {
        let tb = bt[1] - bt[0];
        (-(bt[0] - t) / tb.max(1e-6), tb)
    } else if t >= bt[last] {
        let tb = bt[last] - bt[last - 1];
        (last as f64 + (t - bt[last]) / tb.max(1e-6), tb)
    } else {
        let lo = bt.partition_point(|b| *b <= t) - 1;
        let tb = bt[lo + 1] - bt[lo];
        (lo as f64 + (t - bt[lo]) / tb.max(1e-6), tb)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    const MS: i64 = 1_000_000;

    fn run(c: &mut BeatClock, from_ns: i64, secs: f64, song: impl Fn(i64) -> Option<SongRef>) -> BeatState {
        let row = [0.0f32; crate::N_BANDS];
        let mut st = c.state(from_ns);
        for k in 0..(secs * 60.0) as i64 {
            let now = from_ns + k * 1_000_000_000 / 60;
            st = c.frame(&row, now as f64 / 1e9, now, song(now));
        }
        st
    }

    #[test]
    fn hold_and_tap_gesture_locks_tempo_and_phase() {
        let mut c = BeatClock::new();
        // one finger holds, a second taps 5 times at 500 ms (120 BPM), the holder lifts.
        c.event(0, &Event::Touch { action: ACTION_DOWN, pointers: 1, id: 0, t_ns: 0 });
        for i in 0..5 {
            let t = (100 + 500 * i) * MS;
            c.event(t, &Event::Touch { action: ACTION_POINTER_DOWN, pointers: 2, id: 1, t_ns: t });
            c.event(t + 80 * MS, &Event::Touch { action: ACTION_POINTER_UP, pointers: 2, id: 1, t_ns: t + 80 * MS });
        }
        c.event(2400 * MS, &Event::Touch { action: ACTION_UP, pointers: 1, id: 0, t_ns: 2400 * MS });
        assert!((c.tap_bpm().unwrap() - 120.0).abs() < 1e-6, "{:?}", c.tap_note);
        let st = run(&mut c, 2400 * MS, 12.0, |_| None);
        assert_eq!(st.source, Source::Tap);
        assert!((st.bpm - 120.0).abs() < 0.5, "bpm {}", st.bpm);
        // beats fall on the taps: 100 ms + k * 500 ms (no one-row lead: see beat.rs java_order)
        let want = modp((st.t_ns - 100 * MS) as f64 / (500 * MS) as f64, 1.0);
        let d = (st.phase - want + 0.5).rem_euclid(1.0) - 0.5;
        assert!(d.abs() < 0.005, "phase {} want {}", st.phase, want);
        // hold + one tap = off
        c.event(0, &Event::Taps(vec![5]));
        assert!(!c.tap_active());
    }

    #[test]
    fn uneven_or_too_few_taps_are_ignored() {
        let mut c = BeatClock::new();
        c.event(0, &Event::Taps(vec![0, 500 * MS, 1000 * MS]));
        assert!(!c.tap_active());
        c.event(0, &Event::Taps(vec![0, 500 * MS, 1400 * MS, 1900 * MS]));
        assert!(!c.tap_active() && c.tap_note.as_deref() == Some("tap gesture ignored: uneven taps"));
        c.event(0, &Event::Taps((0..5).map(|i| i * 100 * MS).collect())); // 600 BPM
        assert!(!c.tap_active());
    }

    #[test]
    fn a_song_map_outranks_taps_and_locks_the_bar() {
        let mut c = BeatClock::new();
        c.event(0, &Event::Taps((0..5).map(|i| i * 500 * MS).collect()));
        let bt: Vec<f64> = (0..400).map(|i| 0.2 + i as f64 * 0.4).collect(); // 150 BPM
        let song = |now: i64| {
            let (count, tbeat) = map_lookup(&bt, now as f64 / 1e9, 0.4).unwrap();
            Some(SongRef { count, tbeat, bpb: 4, source: Source::Map })
        };
        let st = run(&mut c, 0, 40.0, song);
        assert_eq!(st.source, Source::Map);
        assert!((st.bpm - 150.0).abs() < 0.5, "bpm {}", st.bpm);
        let (count, _) = map_lookup(&bt, st.t_ns as f64 / 1e9, 0.4).unwrap();
        // locked to the bar: same position within the 4-beat bar as the map
        let d = (st.count - count + 2.0).rem_euclid(4.0) - 2.0;
        assert!(d.abs() < 0.005, "bar offset {d}");
        assert!((st.bar_phase - modp(count, 4.0) / 4.0).abs() < 0.02 || (st.bar_phase - modp(count, 4.0) / 4.0).abs() > 0.98);
        // the song stops: the taps take over again
        let st = run(&mut c, st.t_ns, 1.0, |_| None);
        assert_eq!(st.source, Source::Tap);
    }

    #[test]
    fn map_lookup_edges() {
        let bt = [1.0, 1.5, 2.0, 2.6];
        assert_eq!(map_lookup(&bt, 1.25, 0.5), Some((0.5, 0.5)));
        assert_eq!(map_lookup(&bt, 0.5, 0.5), Some((-1.0, 0.5)));
        let (c, tb) = map_lookup(&bt, 2.9, 0.5).unwrap();
        assert!((c - 3.5).abs() < 1e-9 && (tb - 0.6).abs() < 1e-9);
        assert_eq!(map_lookup(&bt[..1], 1.0, 0.5), None);
    }
}
