//! The desktop song layer inside shader-audio (stage 3): who is playing (MPRIS, the now-playing port shared with
//! shader-go-signal), which analysed song that is (the index in tracks.db), and what it gives at the heard position
//! (crate song-core): the beat map with its bar lock, analysed drum hits, stem levels, the u_ms_* set.
//! Replaces, in the renderer's Python: beat_session's steering, live_fallback.cache_overlay, music_state.cached_overlay.
use crate::nowplaying::{NowPlaying, NowPlayingApi, POLL_PERIOD_S};
use audio_core::engine::SongFrame;
use song_core::{index, song_id_of, CachedState, Song};
use std::sync::{Arc, Mutex};

struct Loaded {
    key: String,
    /// None while loading or when the key has no analysis
    song: Option<Arc<Song>>,
    /// the pack belongs to this very file (provenance check): its hits / levels may be used
    pack_ok: bool,
    done: bool,
}

pub struct SongLayer {
    np: Arc<NowPlaying>,
    db_path: String,
    cur: Arc<Mutex<Loaded>>,
    key: Option<String>,
    state: CachedState,
    announced: bool,
}

impl SongLayer {
    pub fn start(db_path: &str) -> SongLayer {
        let np = NowPlaying::new(POLL_PERIOD_S).start();
        eprintln!("shader-audio: song layer on (index {db_path})");
        SongLayer { np, db_path: db_path.to_string(), cur: Arc::new(Mutex::new(Loaded { key: String::new(), song: None, pack_ok: false, done: true })), key: None, state: CachedState::default(), announced: true }
    }

    /// The frame for now (`delay_s` = how far the heard sound is behind the player) and whether a NEW track began.
    pub fn frame(&mut self, _now_ns: i64, delay_s: f64) -> (SongFrame, bool) {
        let mut f = SongFrame { layer: true, ms_changes: self.state.changes as f64, ..SongFrame::default() };
        let Some((obs, pos)) = self.np.current() else {
            let new = self.key.take().is_some();
            return (f, new);
        };
        let Some(key) = obs.key.clone() else { return (f, false) };
        let mut new_track = false;
        if self.key.as_deref() != Some(key.as_str()) {
            self.key = Some(key.clone());
            self.state.reset();
            self.announced = false;
            new_track = true;
            // the lookup and the pack load must not stall the 60/s loop
            let (cur, db_path) = (Arc::clone(&self.cur), self.db_path.clone());
            *cur.lock().unwrap() = Loaded { key: key.clone(), song: None, pack_ok: false, done: false };
            let key_for_load = key.clone();
            let _ = std::thread::Builder::new().name("song-load".into()).spawn(move || {
                let key = key_for_load;
                let got = index::open(&db_path).ok().and_then(|db| {
                    let path = index::lookup(&db, &key)?;
                    let song = Song::load(&path).map_err(|e| eprintln!("shader-audio: song load {path}: {e}")).ok()?;
                    let ok = song.pack.as_ref().is_some_and(|p| path.contains("/features_v2/") && index::src_of(&db, &path).is_some_and(|src| song_id_of(&src) == p.song_id));
                    Some((Arc::new(song), ok))
                });
                let mut c = cur.lock().unwrap();
                if c.key == key {
                    c.pack_ok = got.as_ref().is_some_and(|g| g.1);
                    c.song = got.map(|g| g.0);
                    c.done = true;
                }
            });
        }
        let (song, pack_ok, done) = {
            let c = self.cur.lock().unwrap();
            if c.key != key {
                return (f, new_track);
            }
            (c.song.clone(), c.pack_ok, c.done)
        };
        if done && !self.announced {
            self.announced = true;
            match &song {
                Some(s) => eprintln!("shader-audio: song {key} -> {} ({})", s.path, if pack_ok { "analysed hits + levels" } else { "sections + beat map only" }),
                None => eprintln!("shader-audio: song {key} -> no analysis, live"),
            }
        }
        let Some(song) = song else { return (f, new_track) };
        let t = pos - delay_s;
        f.beat = song.beat_ref(t);
        if (0.0..=song.duration).contains(&t) {
            let now_s = crate::nowplaying::monotonic();
            let ms = self.state.cached(&song, t, now_s);
            f.ms_changes = self.state.changes as f64;
            f.ms = Some(ms);
        }
        // analysed hits / levels need a trusted position (the player anchored) and the verified pack
        if pack_ok && self.np.anchored() {
            f.hits = song.drum_hits(t);
            f.levels = [song.stem_level(0, t), song.stem_level(1, t)];
        }
        (f, new_track)
    }
}
