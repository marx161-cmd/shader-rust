//! song-core: what a known song gives the live analysis. One port of the Python pieces that were spread over
//! shader-backdrop song_features.py (index + analysis), beat_session.py (beat map + bar lock), music_state.py
//! (_cached: the u_ms_* set of an analysed song) and live_fallback.py (CachedSong: analysed drum hits + stem loudness).
//! Parity against those originals: crates/song-core/parity.
#[path = "../../pilot-core/src/npz.rs"]
pub mod npz;
pub mod sha1;
/// the whole pack as plain arrays (music hub); the beat-clock reader `Song` below is unchanged
pub mod full;

use audio_core::clock::{SongRef, Source};
use audio_core::synth::Ms;
use npz::Npz;
use serde_json::Value;
use std::io;

pub const METER_CONF_GATE: f64 = 0.40;
pub const TARGET_LUFS: f64 = -18.0;
/// dB added to the cached stem loudness so it sits on the live 0..1 scale (bass, tonal)
pub const CACHE_CAL: [f64; 2] = [0.0, -6.1];
const TONAL_STEMS: [&str; 4] = ["other", "vocals", "guitar", "piano"];
const AXES: [&str; 8] = ["energy", "weight", "density", "brightness", "pulse", "voice", "tension", "impact"];

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// numpy.searchsorted(a, x, side="right")
pub fn upper(a: &[f64], x: f64) -> usize {
    a.partition_point(|v| *v <= x)
}

/// numpy.searchsorted(a, x) (side="left")
pub fn lower(a: &[f64], x: f64) -> usize {
    a.partition_point(|v| *v < x)
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

// ------------------------------------------------------------------------------------------------ the index
#[cfg(feature = "index")]
pub mod index {
    use rusqlite::{Connection, OpenFlags};

    /// urllib.parse.unquote (UTF-8, invalid sequences replaced)
    pub fn unquote(s: &str) -> String {
        let b = s.as_bytes();
        let mut out = Vec::with_capacity(b.len());
        let mut i = 0;
        while i < b.len() {
            if b[i] == b'%' && i + 2 < b.len() + 0 && i + 2 <= b.len() - 1 {
                if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
            }
            out.push(b[i]);
            i += 1;
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    pub fn open(db_path: &str) -> rusqlite::Result<Connection> {
        let c = Connection::open_with_flags(db_path, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX)?;
        c.busy_timeout(std::time::Duration::from_secs(5))?;
        Ok(c)
    }

    /// the analysis file for a now-playing key (song_features.lookup), or None.
    pub fn lookup(db: &Connection, key: &str) -> Option<String> {
        if key.is_empty() {
            return None;
        }
        if let Some(rest) = key.strip_prefix("file:") {
            return db.query_row("SELECT npz FROM song_features WHERE src = ?1", [unquote(rest)], |r| r.get(0)).ok();
        }
        let mut ids: Vec<String> = key.strip_prefix("yt:").map(|v| vec![v.to_string()]).unwrap_or_default();
        if let Ok(mut st) = db.prepare("SELECT k2.key FROM track_keys k1 JOIN track_keys k2 ON k2.track_id = k1.track_id WHERE k1.key = ?1 AND k2.key LIKE 'yt:%'") {
            if let Ok(rows) = st.query_map([key], |r| r.get::<_, String>(0)) {
                ids.extend(rows.flatten().map(|k| k[3..].to_string()));
            }
        }
        ids.iter().find_map(|vid| db.query_row("SELECT npz FROM song_features WHERE yt = ?1 ORDER BY added DESC", [vid], |r| r.get(0)).ok())
    }

    /// the audio file an analysis belongs to (song_inputs.index_src_of).
    pub fn src_of(db: &Connection, npz: &str) -> Option<String> {
        db.query_row("SELECT src FROM song_features WHERE npz = ?1", [npz], |r| r.get(0)).ok()
    }
}

/// song_inputs.song_id_of: sha1(realpath(src)) first 16 hex digits
pub fn song_id_of(src: &str) -> String {
    let real = std::fs::canonicalize(src).map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|_| src.to_string());
    sha1::hex(real.as_bytes())[..16].to_string()
}

// ------------------------------------------------------------------------------------------------ one song
pub struct Section {
    pub start_s: f64,
    pub start_beat: f64,
    pub score: [f64; 8],
    pub repeat_id: f64,
}

/// the playing song's analysed drum hits and stem loudness (the v2 pack; live_fallback.CachedSong)
pub struct Pack {
    /// kick, snare, hats: (time s, strength 0..1)
    pub hits: [Vec<(f64, f64)>; 3],
    gain: f64,
    /// bass, tonal momentary loudness curves (LUFS) at 60 per s; empty = none
    curve: [Vec<f64>; 2],
    pub song_id: String,
}

pub struct Song {
    pub path: String,
    pub fps: f64,
    pub duration: f64,
    pub bpb: u32,
    pub meter_conf: f64,
    pub beats: Vec<f64>,
    pub downbeats: Vec<f64>,
    pub bar_db_idx: Option<Vec<f64>>,
    pub bar_lock: Option<Vec<bool>>,
    rel: [Vec<f64>; 6],
    pub sections: Vec<Section>,
    starts: Vec<f64>,
    pub drops: Vec<f64>,
    // beat map (beat_session._begin)
    median_iv: f64,
    map_bpb: u32,
    map_bar0: f64,
    /// Some when the file is a v2 pack with all three drum lists
    pub pack: Option<Pack>,
}

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0)
}

impl Song {
    pub fn load(path: &str) -> io::Result<Song> {
        let z = Npz::open(path)?;
        let meta: Value = serde_json::from_slice(z.get("meta_json")?.bytes()).map_err(|e| bad(format!("meta_json: {e}")))?;
        let beats = z.f64("beats")?;
        let downbeats = z.f64("downbeats")?;
        let opt = |k: &str| if z.has(k) { z.f64(k).ok() } else { None };
        let mut rel: [Vec<f64>; 6] = Default::default();
        for (k, name) in AXES.iter().take(6).enumerate() {
            rel[k] = z.f64(&format!("rel_{name}"))?;
        }
        let sections: Vec<Section> = meta["sections"]
            .as_array()
            .ok_or_else(|| bad("sections"))?
            .iter()
            .map(|s| Section { start_s: num(&s["start_s"]), start_beat: num(&s["start_beat"]), score: AXES.map(|a| num(&s["score"][a])), repeat_id: s.get("repeat_id").map(num).unwrap_or(-1.0) })
            .collect();
        let drops = meta["events"].as_array().map(|e| e.iter().filter(|x| x["type"] == "drop").map(|x| num(&x["t"])).collect()).unwrap_or_default();
        let bpb = meta.get("beats_per_bar").and_then(Value::as_i64).unwrap_or(4) as u32;
        let meter_conf = meta.get("meter_conf").map(num).unwrap_or(0.0);
        let bar_db_idx = opt("bar_db_idx");
        let bar_lock = opt("bar_lock").map(|v| v.iter().map(|x| *x != 0.0).collect());

        // the beat map + bar lock (only on a meter the analysis is confident about)
        let iv: Vec<f64> = beats.windows(2).map(|w| w[1] - w[0]).collect();
        let (mut map_bpb, mut map_bar0) = (0, 0.0);
        if meter_conf >= METER_CONF_GATE && bpb > 1 {
            map_bpb = bpb;
            let i0 = if downbeats.is_empty() { 0 } else { lower(&beats, downbeats[0]) };
            map_bar0 = (i0 % bpb as usize) as f64;
        }

        // the v2 pack part
        let pack = if z.has("drum_kick") && z.has("drum_snare") && z.has("drum_hh") {
            let hits = ["drum_kick", "drum_snare", "drum_hh"].map(|k| z.f64(k).map(|v| v.chunks_exact(3).map(|h| (h[0], h[1].clamp(0.0, 1.0))).collect()).unwrap_or_default());
            let l = |stem: &str| opt(&format!("stemloud60_{stem}_momentary"));
            let ton: Vec<Vec<f64>> = TONAL_STEMS.iter().filter_map(|s| l(s)).collect();
            let tonal = if ton.is_empty() { vec![] } else { (0..ton[0].len()).map(|i| 10.0 * (ton.iter().map(|c| 10f64.powf(c.get(i).copied().unwrap_or(f64::NEG_INFINITY) / 10.0)).sum::<f64>() + 1e-12).log10()).collect() };
            let prov: Value = z.get("provenance_json").ok().and_then(|p| serde_json::from_slice(p.bytes()).ok()).unwrap_or(Value::Null);
            let gain = meta.get("loudness_integrated_lufs").and_then(Value::as_f64).map(|l| TARGET_LUFS - l).unwrap_or(0.0);
            Some(Pack { hits, gain, curve: [l("bass").unwrap_or_default(), tonal], song_id: prov["song_id"].as_str().unwrap_or("").to_string() })
        } else {
            None
        };

        Ok(Song {
            path: path.to_string(),
            fps: num(&meta["fps"]),
            duration: num(&meta["duration_s"]),
            bpb,
            meter_conf,
            starts: sections.iter().map(|s| s.start_s).collect(),
            median_iv: median(&iv),
            map_bpb,
            map_bar0,
            beats,
            downbeats,
            bar_db_idx,
            bar_lock,
            rel,
            sections,
            drops,
            pack,
        })
    }

    pub fn curve(&self, axis: usize, t: f64) -> f64 {
        let a = &self.rel[axis];
        if a.is_empty() {
            return 0.0;
        }
        a[(t * self.fps).clamp(0.0, (a.len() - 1) as f64) as usize]
    }

    pub fn section_at(&self, t: f64) -> usize {
        upper(&self.starts, t).saturating_sub(1)
    }

    /// fractional beat index at song time t (before the first beat < 0)
    pub fn beat_index_at(&self, t: f64) -> f64 {
        let b = &self.beats;
        if t <= b[0] {
            return (t - b[0]) / (b[1] - b[0]).max(1e-3);
        }
        let i = upper(b, t) - 1;
        if i >= b.len() - 1 {
            return (b.len() - 1) as f64 + (t - b[b.len() - 1]) / (b[b.len() - 1] - b[b.len() - 2]).max(1e-3);
        }
        i as f64 + (t - b[i]) / (b[i + 1] - b[i]).max(1e-6)
    }

    /// The beat-map steering for the HEARD position `t` (beat_session: map_lookup + the bar lock rule), or None when
    /// the song has no usable grid.
    pub fn beat_ref(&self, t: f64) -> Option<SongRef> {
        let bt = &self.beats;
        if bt.len() < 8 || self.median_iv <= 0.0 {
            return None;
        }
        let n = bt.len();
        let (count, tbeat) = if t <= bt[0] {
            let iv = bt[1] - bt[0];
            (-(bt[0] - t) / iv.max(1e-6), iv)
        } else if t >= bt[n - 1] {
            let iv = bt[n - 1] - bt[n - 2];
            ((n - 1) as f64 + (t - bt[n - 1]) / iv.max(1e-6), iv)
        } else {
            let i = (lower(bt, t) as i64 - 1).clamp(0, n as i64 - 2) as usize;
            let iv = bt[i + 1] - bt[i];
            (i as f64 + (t - bt[i]) / iv.max(1e-6), iv)
        };
        let (mut bpb, mut bar0) = (self.map_bpb, self.map_bar0);
        if let (Some(db), Some(lock), true) = (&self.bar_db_idx, &self.bar_lock, bpb > 1) {
            if !db.is_empty() {
                // per-bar map: lock only inside a bar the analysis marked safe, anchored on THAT bar's "1"
                let k = upper(db, count) as i64 - 1;
                if k >= 0 && (k as usize) < db.len() && lock.get(k as usize).copied().unwrap_or(false) && count < db[k as usize] + bpb as f64 {
                    bar0 = db[k as usize].rem_euclid(bpb as f64);
                } else {
                    bpb = 0;
                }
            }
        }
        // with a bar lock the tracker gets the bar-relative count; without one only the phase matters
        Some(SongRef { count: if bpb > 1 { count - bar0 } else { count.rem_euclid(1.0) }, tbeat, bpb, source: Source::Map })
    }

    /// per drum (kick, snare, hats): (age s, envelope strength 0.5 + 0.5 x hit strength) of the newest analysed hit at
    /// or before song time t. None = no pack.
    pub fn drum_hits(&self, t: f64) -> Option<[Option<(f64, f64)>; 3]> {
        let p = self.pack.as_ref()?;
        Some([0, 1, 2].map(|d| {
            let h = &p.hits[d];
            let i = h.partition_point(|x| x.0 <= t);
            (i > 0).then(|| (t - h[i - 1].0, 0.5 + 0.5 * h[i - 1].1))
        }))
    }

    /// cached stem level on the live 0..1 scale: 0 = bass, 1 = tonal. None = keep the live value.
    pub fn stem_level(&self, stem: usize, t: f64) -> Option<f64> {
        let p = self.pack.as_ref()?;
        let c = &p.curve[stem];
        if c.is_empty() {
            return None;
        }
        let l = c[(t * 60.0).clamp(0.0, (c.len() - 1) as f64) as usize];
        if !l.is_finite() {
            return Some(0.0);
        }
        Some(((l + p.gain + 60.0 + CACHE_CAL[stem]) / 60.0).clamp(0.0, 1.0))
    }
}

/// the running part of music_state._cached: the section-change counter
#[derive(Default)]
pub struct CachedState {
    cache_sec: Option<usize>,
    pub changes: u64,
    change_t: f64,
}

impl CachedState {
    pub fn reset(&mut self) {
        self.cache_sec = None;
    }

    /// the u_ms_* set of an analysed song at heard position `pos` (music_state._cached). `t` = now, s.
    pub fn cached(&mut self, song: &Song, pos: f64, t: f64) -> Ms {
        let mut i = song.section_at(pos);
        // count a change only on a forward step (or a real jump back = a seek)
        match self.cache_sec {
            None => self.cache_sec = Some(i),
            Some(c) if i > c || (i < c && pos < song.starts[c] - 1.0) => {
                self.changes += 1;
                self.change_t = t;
                self.cache_sec = Some(i);
            }
            Some(c) => i = c,
        }
        let sec = &song.sections[i];
        let nxt = song.sections.get(i + 1);
        let bi = song.beat_index_at(pos);
        let mut cur = [0.0; 8];
        for (k, c) in cur.iter_mut().take(6).enumerate() {
            *c = song.curve(k, pos);
        }
        cur[6] = sec.score[6];
        cur[7] = sec.score[7];
        let d = upper(&song.drops, pos);
        let db = &song.downbeats;
        let k = upper(db, pos) as i64 - 1;
        let bar_phase = if k >= 0 && (k as usize) + 1 < db.len() { (pos - db[k as usize]) / (db[k as usize + 1] - db[k as usize]).max(1e-3) } else { bi.rem_euclid(song.bpb as f64) / song.bpb as f64 };
        Ms {
            source: 1.0,
            cur,
            sec: sec.score,
            next: nxt.map(|n| n.score).unwrap_or([-1.0; 8]),
            change: self.changes as f64,
            change_age: t - self.change_t,
            next_in: nxt.map(|n| n.start_beat - bi).unwrap_or(-1.0),
            drop_in: song.drops.get(d).map(|x| x - pos).unwrap_or(-1.0),
            bar_phase,
            repeat: sec.repeat_id,
            song_pos: pos,
        }
    }
}
