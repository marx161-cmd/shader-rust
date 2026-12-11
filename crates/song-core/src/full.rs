//! The WHOLE v2 pack as plain arrays (for the music hub): every list and curve the song-input names file
//! (shader-backdrop song_input/song_input_names.json, tables T0..T18 + curves) describes, read once, nothing derived.
//! `Song` (lib.rs) stays the small reader the beat clock uses; this one is separate so the beat path is unchanged.
//! Column orders follow the names file: drum_<family> (t, activation, peak dBFS); notes_<stem> (pitch, t_on, t_off,
//! strength); meta_json events / sections / meter as in the pack.
use crate::npz::Npz;
use serde_json::Value;
use std::io;

pub const DRUMS: [&str; 5] = ["kick", "snare", "tom", "hat", "cymbal"];
/// pack keys of the five drum families, in DRUMS order
pub const DRUM_KEYS: [&str; 5] = ["drum_kick", "drum_snare", "drum_toms", "drum_hh", "drum_cymbals"];
/// the pitched stems (note lists), names-file note_tables_order
pub const NOTE_STEMS: [&str; 5] = ["bass", "guitar", "piano", "vocals", "other"];
/// the six stems with loudness curves, names-file stems_order
pub const STEMS: [&str; 6] = ["drums", "bass", "guitar", "piano", "vocals", "other"];
pub const AXES6: [&str; 6] = ["energy", "weight", "density", "brightness", "pulse", "voice"];
pub const AXES8: [&str; 8] = ["energy", "weight", "density", "brightness", "pulse", "voice", "tension", "impact"];
/// raw per-frame curves, AXES6 order
pub const RAW_KEYS: [&str; 6] = ["curve_loudness_lufs", "curve_weight", "curve_density_per_s", "curve_brightness_hz", "curve_pulse", "curve_voice"];

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub t: f64,
    pub strength: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Note {
    pub pitch: f64,
    pub t_on: f64,
    pub t_off: f64,
    pub strength: f64,
}

#[derive(Clone, Debug)]
pub struct FullSection {
    pub start_s: f64,
    pub end_s: f64,
    pub repeat_id: f64,
    pub occurrence: f64,
    pub score: [f64; 8],
}

/// drops + entries (the names file's `drop` list)
#[derive(Clone, Copy, Debug)]
pub struct Drop {
    pub t: f64,
    /// 0 drop, 1 entry
    pub kind: f64,
    pub strength_lu: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub t: f64,
    pub until: f64,
    pub score: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Chord {
    pub start: f64,
    pub end: f64,
    pub root: f64,
    pub quality: f64,
}

/// a frame curve at `rate` per second (f32 is plenty: the pack stores f16 / f32)
#[derive(Clone, Debug, Default)]
pub struct Curve {
    pub rate: f64,
    pub v: Vec<f32>,
}

impl Curve {
    /// names-file `interp`: None outside [0, len/rate] or when empty; linear between frames
    pub fn at(&self, t: f64) -> Option<f64> {
        let n = self.v.len();
        if n == 0 || t < 0.0 || !t.is_finite() {
            return None;
        }
        let x = t * self.rate;
        if x >= (n - 1) as f64 {
            return if x > n as f64 + self.rate { None } else { Some(self.v[n - 1] as f64) };
        }
        let k = x.floor() as usize;
        let (a, b) = (self.v[k] as f64, self.v[k + 1] as f64);
        Some(a + (x - k as f64) * (b - a))
    }
}

pub struct PackData {
    pub path: String,
    pub duration: f64,
    pub bpm: f64,
    pub beats_per_bar: f64,
    pub beats: Vec<f64>,
    pub beat_strength: Vec<f64>,
    pub beat_tempo: Vec<f64>,
    pub downbeats: Vec<f64>,
    pub downbeat_strength: Vec<f64>,
    /// per bar: struct_bar_tension (raw 0..4), struct_novelty_bars (0..1)
    pub bar_tension: Vec<f64>,
    pub bar_novelty: Vec<f64>,
    /// DRUMS order; empty list = the pack has that family but no hits (or no such key)
    pub drums: [Vec<Hit>; 5],
    pub has_drums: bool,
    /// NOTE_STEMS order, sorted by t_on
    pub notes: [Vec<Note>; 5],
    pub has_notes: [bool; 5],
    /// STEMS order: stemloud60_<stem>_momentary (LUFS)
    pub stem_lufs: [Curve; 6],
    pub has_stems: bool,
    /// loud60_momentary, loud60_punch_db, loud60_shortterm (LUFS)
    pub mix_lufs: [Curve; 3],
    /// rel_* (0..1 song-relative), AXES6 order
    pub rel: [Curve; 6],
    /// curve_* raw, AXES6 order (LUFS, share, events/s, Hz, 0..1, share)
    pub raw: [Curve; 6],
    pub sections: Vec<FullSection>,
    pub drops: Vec<Drop>,
    pub builds: Vec<Span>,
    pub silences: Vec<Span>,
    pub chords: Vec<Chord>,
    /// harm_chord_fit per beat
    pub chord_fit: Vec<f64>,
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Python's json.dumps writes bare NaN / Infinity / -Infinity (some packs have `"loudness_integrated_lufs": NaN`);
/// strict JSON has none: make them null (outside strings only).
pub fn json_nan_to_null(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let (mut in_str, mut esc) = (false, false);
    let mut rest = s;
    while let Some(ch) = rest.chars().next() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else if ch == '"' {
            in_str = true;
        } else if let Some(tok) = ["-Infinity", "Infinity", "NaN"].iter().find(|t| rest.starts_with(**t)) {
            out.push_str("null");
            rest = &rest[tok.len()..];
            continue;
        }
        out.push(ch);
        rest = &rest[ch.len_utf8()..];
    }
    out
}

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or(-1.0)
}

impl PackData {
    pub fn load(path: &str) -> io::Result<PackData> {
        let z = Npz::open(path)?;
        let raw = String::from_utf8_lossy(z.get("meta_json")?.bytes()).into_owned();
        let meta: Value = serde_json::from_str(&json_nan_to_null(&raw)).map_err(|e| bad(format!("meta_json: {e}")))?;
        let opt = |k: &str| if z.has(k) { z.f64(k).ok() } else { None };
        let curve = |k: &str, rate: f64| Curve { rate, v: opt(k).map(|v| v.iter().map(|x| *x as f32).collect()).unwrap_or_default() };
        let beats = z.f64("beats")?;
        let downbeats = z.f64("downbeats")?;
        let nb = beats.len();
        let per = |k: &str, n: usize, def: f64| {
            let mut v = opt(k).unwrap_or_default();
            v.resize(n, def);
            v
        };
        let mut drums: [Vec<Hit>; 5] = Default::default();
        let mut has_drums = false;
        for (d, key) in DRUM_KEYS.iter().enumerate() {
            if let Some(v) = opt(key) {
                has_drums = true;
                let mut h: Vec<Hit> = v.chunks_exact(3).filter(|r| r[0].is_finite()).map(|r| Hit { t: r[0], strength: if r[1].is_finite() { r[1].clamp(0.0, 1.0) } else { 0.0 } }).collect();
                h.sort_by(|a, b| a.t.total_cmp(&b.t));
                drums[d] = h;
            }
        }
        let mut notes: [Vec<Note>; 5] = Default::default();
        let mut has_notes = [false; 5];
        for (s, stem) in NOTE_STEMS.iter().enumerate() {
            if let Some(v) = opt(&format!("notes_{stem}")) {
                has_notes[s] = true;
                let mut n: Vec<Note> = v
                    .chunks_exact(4)
                    .filter(|r| r.iter().all(|x| x.is_finite()) && r[2] >= r[1])
                    .map(|r| Note { pitch: r[0], t_on: r[1], t_off: r[2], strength: r[3].clamp(0.0, 1.0) })
                    .collect();
                n.sort_by(|a, b| a.t_on.total_cmp(&b.t_on));
                notes[s] = n;
            }
        }
        let stem_lufs = STEMS.map(|s| curve(&format!("stemloud60_{s}_momentary"), 60.0));
        let has_stems = stem_lufs.iter().all(|c| !c.v.is_empty());
        let mix_lufs = ["loud60_momentary", "loud60_punch_db", "loud60_shortterm"].map(|k| curve(k, 60.0));
        let rel = AXES6.map(|a| curve(&format!("rel_{a}"), 60.0));
        let raw = RAW_KEYS.map(|k| curve(k, 60.0));

        let sections: Vec<FullSection> = meta["sections"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|s| FullSection {
                        start_s: num(&s["start_s"]),
                        end_s: num(&s["end_s"]),
                        repeat_id: s.get("repeat_id").map(num).unwrap_or(-1.0),
                        occurrence: s.get("occurrence").map(num).unwrap_or(0.0),
                        score: AXES8.map(|ax| s["score"].get(ax).and_then(Value::as_f64).unwrap_or(0.0)),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let events: Vec<Value> = meta["events"].as_array().cloned().unwrap_or_default();
        let mut drops: Vec<Drop> = events
            .iter()
            .filter(|e| e["type"] == "drop" || e["type"] == "entry")
            .map(|e| Drop { t: num(&e["t"]), kind: if e["type"] == "drop" { 0.0 } else { 1.0 }, strength_lu: e.get("strength_lu").and_then(Value::as_f64).unwrap_or(0.0) })
            .collect();
        drops.sort_by(|a, b| a.t.total_cmp(&b.t));
        let span = |ty: &str| {
            let mut v: Vec<Span> = events.iter().filter(|e| e["type"] == ty).map(|e| Span { t: num(&e["t"]), until: num(&e["until"]), score: e.get("score").and_then(Value::as_f64).unwrap_or(1.0) }).collect();
            v.sort_by(|a, b| a.t.total_cmp(&b.t));
            v
        };
        let builds = span("build");
        let silences = span("silence");
        let chords = match (opt("harm_chord_seg_t"), opt("harm_chord_seg_root"), opt("harm_chord_seg_qual")) {
            (Some(t), Some(r), Some(q)) => t.chunks_exact(2).zip(r.iter().zip(q.iter())).map(|(se, (r, q))| Chord { start: se[0], end: se[1], root: *r, quality: *q }).collect(),
            _ => Vec::new(),
        };
        let nbar = downbeats.len();
        Ok(PackData {
            path: path.to_string(),
            duration: meta["duration_s"].as_f64().unwrap_or(0.0),
            bpm: meta["bpm"].as_f64().unwrap_or(0.0),
            beats_per_bar: meta.get("beats_per_bar").and_then(Value::as_f64).unwrap_or(4.0),
            beat_strength: per("grid_beat_strength", nb, 1.0),
            beat_tempo: per("grid_tempo_bpm", nb, 0.0),
            downbeat_strength: per("grid_downbeat_strength", nbar, 1.0),
            bar_tension: per("struct_bar_tension", nbar, 0.0),
            bar_novelty: per("struct_novelty_bars", nbar, 0.0),
            chord_fit: per("harm_chord_fit", nb, 0.0),
            beats,
            downbeats,
            drums,
            has_drums,
            notes,
            has_notes,
            stem_lufs,
            has_stems,
            mix_lufs,
            rel,
            raw,
            sections,
            drops,
            builds,
            silences,
            chords,
        })
    }

    /// names-file `bi`: fractional beat index at t
    pub fn beat_index(&self, t: f64) -> f64 {
        let b = &self.beats;
        let n = b.len();
        if n < 2 {
            return 0.0;
        }
        if t <= b[0] {
            return (t - b[0]) / (b[1] - b[0]).max(1e-3);
        }
        let i = crate::upper(b, t) - 1;
        if i >= n - 1 {
            return (n - 1) as f64 + (t - b[n - 1]) / (b[n - 1] - b[n - 2]).max(1e-3);
        }
        i as f64 + (t - b[i]) / (b[i + 1] - b[i]).max(1e-6)
    }

    /// names-file `bt`: the time of fractional beat index x
    pub fn beat_time(&self, x: f64) -> f64 {
        let b = &self.beats;
        let n = b.len();
        if n < 2 {
            return x * 0.5;
        }
        if x <= 0.0 {
            return b[0] + x * (b[1] - b[0]).max(1e-3);
        }
        if x >= (n - 1) as f64 {
            return b[n - 1] + (x - (n - 1) as f64) * (b[n - 1] - b[n - 2]).max(1e-3);
        }
        let i = x.floor() as usize;
        b[i] + (x - i as f64) * (b[i + 1] - b[i])
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn nan_to_null() {
        assert_eq!(super::json_nan_to_null(r#"{"a": NaN, "b": "NaN", "c": [-Infinity, Infinity], "d": "x\"NaN", "e": "y\\", "f": NaN}"#), r#"{"a": null, "b": "NaN", "c": [null, null], "d": "x\"NaN", "e": "y\\", "f": null}"#);
        assert_eq!(super::json_nan_to_null("{\"k\": \"\u{4f4e}\u{901f}\", \"n\": NaN}"), "{\"k\": \"\u{4f4e}\u{901f}\", \"n\": null}");
    }
}
