//! The song layer when someone else knows what is playing (the phone: ShaderEditor's media session + go signal):
//! the reader sends `song <wall0_ns> <t0> <playing> <speed> <anchored> <source> <pack path>` about 20 times a second
//! (its song clock: heard position t0 at its System.nanoTime() wall0), this loads the pack (crate song-core) and gives
//! the frame for now: beat map with the bar lock, analysed drum hits, stem levels, the u_ms_* set.
use audio_core::clock::Source;
use audio_core::engine::SongFrame;
use song_core::{CachedState, Song};
use std::sync::{Arc, Mutex};

struct Loaded {
    path: String,
    song: Option<Arc<Song>>,
    done: bool,
}

pub struct ExtSong {
    cur: Arc<Mutex<Loaded>>,
    path: Option<String>,
    state: CachedState,
    announced: bool,
    // the newest song-clock snapshot
    wall0_ns: i64,
    t0: f64,
    rate: f64,
    anchored: bool,
    source: Source,
    seen_ns: i64,
}

impl Default for ExtSong {
    fn default() -> Self {
        ExtSong { cur: Arc::new(Mutex::new(Loaded { path: String::new(), song: None, done: true })), path: None, state: CachedState::default(), announced: true, wall0_ns: 0, t0: 0.0, rate: 0.0, anchored: false, source: Source::Map, seen_ns: i64::MIN / 2 }
    }
}

impl ExtSong {
    /// one `song` event (the fields after the verb; the pack path is the rest of the line and may hold spaces).
    pub fn event(&mut self, now_ns: i64, rest: &str) -> bool {
        let mut it = rest.splitn(7, ' ');
        let (Some(w), Some(t0), Some(pl), Some(sp), Some(an), Some(src), Some(path)) = (it.next(), it.next(), it.next(), it.next(), it.next(), it.next(), it.next()) else { return false };
        let (Ok(w), Ok(t0), Ok(sp)) = (w.parse::<i64>(), t0.parse::<f64>(), sp.parse::<f64>()) else { return false };
        self.wall0_ns = w;
        self.t0 = t0;
        self.rate = if pl == "1" { sp } else { 0.0 };
        self.anchored = an == "1";
        self.source = if src == "4" { Source::Desktop } else { Source::Map };
        self.seen_ns = now_ns;
        if self.path.as_deref() != Some(path) {
            self.path = Some(path.to_string());
            self.state.reset();
            self.announced = false;
            let cur = Arc::clone(&self.cur);
            *cur.lock().unwrap() = Loaded { path: path.to_string(), song: None, done: false };
            let p = path.to_string();
            let _ = std::thread::Builder::new().name("song-load".into()).spawn(move || {
                let got = Song::load(&p).map_err(|e| eprintln!("shader-audio: song load {p}: {e}")).ok().map(Arc::new);
                let mut c = cur.lock().unwrap();
                if c.path == p {
                    c.song = got;
                    c.done = true;
                }
            });
            return true; // a new track
        }
        false
    }

    pub fn clear(&mut self) {
        self.path = None;
        self.seen_ns = i64::MIN / 2;
    }

    /// has a reader ever taken over the song layer (then the block says song_layer = 1)
    pub fn active(&self, now_ns: i64) -> bool {
        now_ns - self.seen_ns < 1_000_000_000
    }

    /// the song clock for other parts of the process (the music hub): (pack path, heard position now, rate, anchored)
    pub fn clock(&self, now_ns: i64) -> Option<(&str, f64, f64, bool)> {
        if !self.active(now_ns) {
            return None;
        }
        let path = self.path.as_deref()?;
        Some((path, self.t0 + (now_ns - self.wall0_ns) as f64 / 1e9 * self.rate, self.rate, self.anchored))
    }

    pub fn frame(&mut self, now_ns: i64) -> SongFrame {
        let mut f = SongFrame { layer: true, ms_changes: self.state.changes as f64, ..SongFrame::default() };
        let (Some(path), true) = (self.path.clone(), self.active(now_ns)) else { return f };
        let (song, done) = {
            let c = self.cur.lock().unwrap();
            if c.path != path {
                return f;
            }
            (c.song.clone(), c.done)
        };
        if done && !self.announced {
            self.announced = true;
            match &song {
                Some(s) => eprintln!("shader-audio: song {path} ({})", if s.pack.is_some() { "analysed hits + levels" } else { "sections + beat map only" }),
                None => eprintln!("shader-audio: song {path}: not loadable, live"),
            }
        }
        let Some(song) = song else { return f };
        let t = self.t0 + (now_ns - self.wall0_ns) as f64 / 1e9 * self.rate;
        f.beat = song.beat_ref(t).map(|mut r| {
            r.source = self.source;
            r
        });
        if (0.0..=song.duration).contains(&t) {
            f.ms = Some(self.state.cached(&song, t, now_ns as f64 / 1e9));
            f.ms_changes = self.state.changes as f64;
        }
        if self.anchored {
            f.hits = song.drum_hits(t);
            f.levels = [song.stem_level(0, t), song.stem_level(1, t)];
        }
        f
    }
}
