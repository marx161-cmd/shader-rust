//! The hub: evaluates every route 60 times a second and hands the active shader its slot values (feed.rs); answers
//! the `mhub` verbs (command()); keeps the patch per shader feed in `<state_dir>/<feed>.json` (atomic writes), with
//! undo and history. The rules a model needs are in `describe` itself.
use crate::feed::{FeedWriter, Rec};
use crate::genre::{self, Labels, Mask, Reading};
use crate::routes::{apply_options, cond_holds, shape, shape_event, Amount, Route, AMOUNT_MAX};
use crate::slots::{fmt, Combine, ShaderInfo, Slot};
use crate::sources::{catalogue, salience_rule, Def, Kind, PackSources, SUBJECTS};
use serde_json::{json, Value};
use song_core::full::PackData;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex};

pub const MAX_ROUTES_PER_SLOT: usize = 24;   // 2026-11-25: 8 -> 24 (a slot may collect votes from many sources)
pub const MAX_ROUTES: usize = 256;            // 2026-11-25: 64 -> 256
const TAP_VERBS: &str = "tap <slot> add <style> [| <style> ...] | tap <slot> rm <style> | tap <slot> gain <0..10> | tap <slot> list | tap <slot> clear";
/// "nothing announced" / "never fired" (the song-input absent value for times)
pub const NONE_S: f64 = 10000.0;
const HIST_S: f64 = 60.0;
const MERGE_S: f64 = 0.03;
const JUMP_S: f64 = 0.3;
const UNDO_MAX: usize = 50;
const HISTORY_MAX: usize = 200;

#[derive(Clone, Debug)]
pub struct HubConfig {
    pub shaders_dir: String,
    pub feeds_dir: String,
    pub state_dir: String,
    /// ShaderEditor plays the feed back this far behind the stamp: the hub computes values for now + this
    pub app_delay_s: f64,
    /// the genre side files + labels.json (genre.rs); None = `<pack dir>/../genre_v1` of each pack
    pub genre_dir: Option<String>,
}

impl HubConfig {
    pub fn phone_default() -> HubConfig {
        let home = std::env::var("HOME").unwrap_or_default();
        HubConfig { shaders_dir: format!("{home}/shaders"), feeds_dir: format!("{home}/.shader/feeds"), state_dir: format!("{home}/.shader/hub"), app_delay_s: crate::feed::APP_DELAY_S, genre_dir: Some(format!("{home}/.shader/genre_v1")) }
    }
}

/// the playing song as the host knows it (phone: ShaderEditor's `song` event)
#[derive(Clone, Debug)]
pub struct SongIn {
    pub path: String,
    /// heard song position at `now`
    pub t_now: f64,
    /// song seconds per second (0 = paused)
    pub rate: f64,
    pub anchored: bool,
}

/// what the live analysis block has (shader-audio fills it from audio-core's Block)
#[derive(Clone, Debug, Default)]
pub struct LiveInput {
    pub valid: bool,
    pub beat_count: f64,
    pub beat_rate: f64,
    pub bar_phase: f64,
    pub bpm: f64,
    pub conf: f64,
    pub mix_level: f64,
    pub accent_seq: u32,
    pub accent_t: Vec<f64>,
    pub accent_strength: Vec<f32>,
    pub accent_drum: Vec<f32>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    None,
    Live,
    Pack,
}

impl Mode {
    fn word(self) -> &'static str {
        match self {
            Mode::None => "none",
            Mode::Live => "live",
            Mode::Pack => "pack",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum GSrc {
    Style(usize),
    Family(usize),
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct SrcRef {
    i: usize,
    sal: bool,
    /// a genre source (genre.<style slug> / genre.<family>): its share now; `i` is unused then
    g: Option<GSrc>,
}

// ------------------------------------------------------------------------------------------------ live sources
const LIVE_NAMES: [&str; 9] = ["kick.hit", "snare.hit", "hat.hit", "beat.hit", "bar.start", "beat.phase", "beat.tempo", "bar.phase", "mix.level"];

#[derive(Default)]
struct LiveState {
    valid: bool,
    beat_ok: bool,
    now: f64,
    count: f64,
    rate: f64,
    bar_phase: f64,
    bpm: f64,
    mix: f64,
    last_seq: Option<u32>,
    /// kick, snare, hat, beat, bar: recorded moments (mono s)
    ev: [VecDeque<(f64, f64)>; 5],
    last_floor: Option<f64>,
    last_bar_phase: f64,
}

impl LiveState {
    fn update(&mut self, li: &LiveInput, now: f64, floor: f64) {
        self.valid = li.valid;
        self.now = now;
        if !li.valid {
            self.last_seq = None;
            self.last_floor = None;
            return;
        }
        self.beat_ok = li.conf > 0.15 && li.beat_rate > 0.2;
        self.count = li.beat_count;
        self.rate = li.beat_rate;
        self.bpm = li.bpm;
        self.mix = li.mix_level.clamp(0.0, 1.0);
        // accents: newly found ones; one heard before the newest snapshot fires with the next one
        if let Some(last) = self.last_seq {
            let new = li.accent_seq.wrapping_sub(last).min(li.accent_t.len() as u32);
            for k in 0..new {
                let s = li.accent_seq.wrapping_sub(new - k);
                let slot = s as usize % li.accent_t.len().max(1);
                let d = li.accent_drum.get(slot).copied().unwrap_or(0.0).round() as usize;
                if d < 3 {
                    let t = li.accent_t[slot].max(floor + 1e-6);
                    self.ev[d].push_back((t, li.accent_strength.get(slot).copied().unwrap_or(1.0).clamp(0.0, 1.0) as f64));
                }
            }
        }
        self.last_seq = Some(li.accent_seq);
        if self.beat_ok {
            let f = li.beat_count.floor();
            if let Some(lf) = self.last_floor {
                if f > lf && f - lf < 4.0 {
                    self.ev[3].push_back(((now - (li.beat_count - f) / li.beat_rate).max(floor + 1e-6), 1.0));
                }
            }
            self.last_floor = Some(f);
            if li.bar_phase < self.last_bar_phase - 0.5 {
                self.ev[4].push_back(((now - li.bar_phase * 4.0 / li.beat_rate).max(floor + 1e-6), 1.0));
            }
            self.last_bar_phase = li.bar_phase;
        } else {
            self.last_floor = None;
        }
        for q in self.ev.iter_mut() {
            while q.len() > 64 || q.front().is_some_and(|x| x.0 < now - HIST_S) {
                q.pop_front();
            }
        }
    }

    fn which(name: &str) -> Option<usize> {
        LIVE_NAMES.iter().position(|x| *x == name)
    }

    fn known(&self, k: usize) -> bool {
        self.valid && (k < 3 || k == 8 || self.beat_ok)
    }

    fn events(&self, k: usize, lo: f64, hi: f64) -> Vec<(f64, f64)> {
        let mut out: Vec<(f64, f64)> = self.ev[k].iter().filter(|x| x.0 > lo && x.0 <= hi).copied().collect();
        if self.beat_ok && (k == 3 || k == 4) {
            // predicted from the beat clock (it extrapolates), after the ones already recorded
            let after = self.ev[k].back().map(|x| x.0 + 0.05).unwrap_or(f64::NEG_INFINITY);
            let step = if k == 3 { 1.0 / self.rate } else { 4.0 / self.rate };
            let mut t = if k == 3 { self.now + (self.count.floor() + 1.0 - self.count) / self.rate } else { self.now + (1.0 - self.bar_phase) * 4.0 / self.rate };
            let mut guard = 0;
            while t <= hi && guard < 256 {
                if t > lo && t > after {
                    out.push((t, 1.0));
                }
                t += step;
                guard += 1;
            }
        }
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        out
    }

    fn last(&self, k: usize, t: f64) -> Option<(f64, f64)> {
        self.ev.get(k)?.iter().rev().find(|x| x.0 <= t).copied()
    }

    fn value(&self, k: usize, t: f64) -> Option<f64> {
        if !self.known(k) {
            return None;
        }
        let dt = t - self.now;
        match k {
            5 => Some((self.count + dt * self.rate).rem_euclid(1.0)),
            6 => Some(self.bpm),
            7 => Some((self.bar_phase + dt * self.rate / 4.0).rem_euclid(1.0)),
            8 => Some(self.mix),
            _ => self.last(k, t).map(|x| x.1),
        }
    }
}

// ------------------------------------------------------------------------------------------------ patch store
/// a slot's genre tap: the styles that open it (canonical words: exact style names or 'Family---*') and its gain
#[derive(Clone, Debug, PartialEq)]
pub struct Tap {
    pub styles: Vec<String>,
    pub gain: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Patch {
    pub routes: Vec<Route>,
    pub next_id: u32,
    /// None = the shader's HUB_GENRE lines (followed live); Some = changed with `mhub tap` (saved)
    pub taps: Option<BTreeMap<String, Tap>>,
}

impl Patch {
    fn to_json(&self) -> Value {
        let taps = match &self.taps {
            None => Value::Null,
            Some(m) => Value::Object(m.iter().map(|(k, t)| (k.clone(), json!({"styles": t.styles, "gain": t.gain}))).collect()),
        };
        json!({"routes": self.routes.iter().map(Route::to_json).collect::<Vec<_>>(), "next_id": self.next_id, "taps": taps})
    }
    fn from_json(v: &Value) -> Patch {
        let taps = v.get("taps").and_then(Value::as_object).map(|m| {
            m.iter()
                .map(|(k, t)| (k.clone(), Tap { styles: t["styles"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default(), gain: t["gain"].as_f64().unwrap_or(1.0).clamp(0.0, genre::GAIN_MAX) }))
                .collect()
        });
        Patch { routes: v.get("routes").and_then(Value::as_array).map(|a| a.iter().filter_map(Route::from_json).collect()).unwrap_or_default(), next_id: v.get("next_id").and_then(Value::as_u64).unwrap_or(1) as u32, taps }
    }
}

/// a slot's tap, resolved against the label list
#[derive(Clone)]
struct TapRt {
    mask: Mask,
    n: usize,
    gain: f64,
}

#[derive(Default)]
struct Store {
    patch: Patch,
    /// (the patch before a change, the command that changed it)
    undo: Vec<(Patch, String)>,
    /// (unix time s, command, the answer)
    history: Vec<(f64, String, String)>,
    /// false = the shader's shipped patch, never changed
    saved: bool,
}

fn unix_now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

// ------------------------------------------------------------------------------------------------ slot runtime
#[derive(Clone)]
struct Fire {
    t: f64,
    strength: f64,
    winner: String,
    contrib: Vec<(String, f64)>,
}

struct FireRec {
    wall: f64,
    strength: f64,
    winner: String,
    contrib: Vec<(String, f64)>,
}

struct Frame {
    wall: f64,
    v: [f32; 4],
    contrib: Vec<(Arc<str>, f32)>,
    /// the slot's genre opening this frame (NaN = the slot has no tap)
    open: f32,
}

#[derive(Default)]
struct SlotRt {
    level: Option<f64>,
    committed: VecDeque<Fire>,
    horizon: Option<f64>,
    last: Option<Fire>,
    /// level-into-trigger routes: armed (below the threshold since the last firing)
    armed: HashMap<String, bool>,
    frames: VecDeque<Frame>,
    fires: VecDeque<FireRec>,
    /// firings the genre tap held back (song time), not yet reached
    held: VecDeque<f64>,
    /// ... and when they were reached (wall s), for watch
    held_rec: VecDeque<f64>,
    out: [f32; 4],
}

impl SlotRt {
    fn reset_triggers(&mut self, keep_last: bool) {
        self.committed.clear();
        self.held.clear();
        self.horizon = None;
        self.armed.clear();
        if !keep_last {
            self.last = None;
        }
    }
}

struct Loaded {
    path: String,
    src: Option<Arc<PackSources>>,
    done: bool,
    err: Option<String>,
    /// the song's genre reading (side file) or why there is none
    genre: Result<Arc<Reading>, String>,
    labels: Option<(String, Arc<Labels>)>,
}

/// the side file + label list of a pack (both may be missing: no reading)
fn load_genre(pack: &str, dir: Option<&str>) -> (Result<Arc<Reading>, String>, Option<(String, Arc<Labels>)>) {
    let lp = format!("{}/labels.json", genre::genre_dir_for(pack, dir));
    let labels = Labels::load(&lp).ok().map(|l| (lp, Arc::new(l)));
    let sp = genre::side_path(pack, dir);
    let r = if std::path::Path::new(&sp).exists() {
        Reading::load(&sp).and_then(|r| match &labels {
            Some((_, l)) if l.len() != r.n_labels => Err(format!("{sp} has {} styles, the label list {}", r.n_labels, l.len())),
            _ => Ok(Arc::new(r)),
        })
    } else {
        Err(format!("no genre side file for this song ({sp}); the genre run may not have reached it yet"))
    };
    (r, labels)
}

pub struct Reply {
    pub ok: bool,
    pub text: String,
}

fn ok(t: impl Into<String>) -> Reply {
    Reply { ok: true, text: t.into() }
}
fn err(t: impl Into<String>) -> Reply {
    Reply { ok: false, text: t.into() }
}

pub struct Hub {
    pub cfg: HubConfig,
    defs: Arc<Vec<Def>>,
    index: HashMap<String, usize>,
    pub shader: Option<ShaderInfo>,
    store: Store,
    loader: Arc<Mutex<Loaded>>,
    song: Option<Arc<PackSources>>,
    song_path: Option<String>,
    /// the load result of song_path was taken (and logged once)
    song_polled: bool,
    live: LiveState,
    pub mode: Mode,
    pub t: f64,
    playing: bool,
    wall: f64,
    rate: f64,
    rt: Vec<SlotRt>,
    feed: Option<FeedWriter>,
    feed_err: Option<String>,
    generation: u32,
    patch_wall: f64,
    /// lines for the host's log
    pub log: Vec<String>,
    /// the playing song's genre reading (Err = why there is none: every tap fully open)
    genre: Result<Arc<Reading>, String>,
    labels: Option<Arc<Labels>>,
    labels_path: Option<String>,
    /// per slot: its tap resolved (None = no list: untouched by genre)
    taps_rt: Vec<Option<TapRt>>,
    /// problems with the HUB_GENRE lines / tap lists (shown in describe)
    tap_warnings: Vec<String>,
}

pub fn lev(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + if a[i - 1] == b[j - 1] { 0 } else { 1 });
        }
        prev = cur;
    }
    prev[b.len()]
}

/// the closest words (up to 3)
pub fn did_you_mean(w: &str, cands: &[String]) -> Vec<String> {
    let mut v: Vec<(usize, &String)> = cands.iter().map(|c| (lev(w, c), c)).collect();
    v.sort_by_key(|x| x.0);
    let lim = (w.len() / 3).max(2);
    v.into_iter().filter(|x| x.0 <= lim).take(3).map(|x| x.1.clone()).collect()
}

/// a JSON object with its keys in this order (serde_json alone sorts them)
fn ordered(kv: &[(&str, Value)]) -> String {
    let parts: Vec<String> = kv.iter().map(|(k, v)| format!("{}: {}", Value::from(*k), v)).collect();
    format!("{{{}}}", parts.join(", "))
}

fn r3(x: f64) -> Value {
    if x.is_finite() {
        json!((x * 1000.0).round() / 1000.0)
    } else {
        Value::Null
    }
}

impl Hub {
    pub fn new(cfg: HubConfig) -> Hub {
        let defs = Arc::new(catalogue());
        let index = defs.iter().enumerate().map(|(i, d)| (d.name.clone(), i)).collect();
        let mut h = Hub {
            cfg,
            defs,
            index,
            shader: None,
            store: Store::default(),
            loader: Arc::new(Mutex::new(Loaded { path: String::new(), src: None, done: true, err: None, genre: Err("no song".into()), labels: None })),
            song: None,
            song_path: None,
            song_polled: false,
            live: LiveState::default(),
            mode: Mode::None,
            t: 0.0,
            playing: false,
            wall: 0.0,
            rate: 0.0,
            rt: Vec::new(),
            feed: None,
            feed_err: None,
            generation: 0,
            patch_wall: 0.0,
            log: Vec::new(),
            genre: Err("no song".into()),
            labels: None,
            labels_path: None,
            taps_rt: Vec::new(),
            tap_warnings: Vec::new(),
        };
        if let Some(d) = h.cfg.genre_dir.clone() {
            let lp = format!("{d}/labels.json");
            if let Ok(l) = Labels::load(&lp) {
                h.labels = Some(Arc::new(l));
                h.labels_path = Some(lp);
            }
        }
        h
    }

    pub fn defs(&self) -> &[Def] {
        &self.defs
    }

    // ---------------------------------------------------------------------------------------- shader selection
    /// the active hub shader (None = no hub shader on screen). Same file + same slots = nothing happens.
    pub fn set_shader(&mut self, info: Option<ShaderInfo>) {
        let same = match (&self.shader, &info) {
            (Some(a), Some(b)) => a.path == b.path && a.feed == b.feed && a.slots.len() == b.slots.len() && a.slots.iter().zip(&b.slots).all(|(x, y)| x.name == y.name && x.spec() == y.spec() && x.sentence == y.sentence) && a.default_routes == b.default_routes && a.genre_lines == b.genre_lines && a.warnings == b.warnings,
            (None, None) => true,
            _ => false,
        };
        if same {
            return;
        }
        let old_feed = self.shader.as_ref().and_then(|s| s.feed.clone());
        let new_feed = info.as_ref().and_then(|s| s.feed.clone());
        self.shader = info;
        if old_feed != new_feed {
            self.feed = None;
            self.feed_err = None;
            self.store = Store::default();
            if let Some(f) = &new_feed {
                self.load_store(f);
            }
            self.log.push(match &self.shader {
                Some(s) => format!("music-hub: shader {} (feed {}, {} slots)", s.path, new_feed.as_deref().unwrap_or("-"), s.slots.len()),
                None => "music-hub: no hub shader on screen".into(),
            });
        }
        let n = self.shader.as_ref().map(|s| s.slots.len()).unwrap_or(0);
        self.rt = (0..n).map(|_| SlotRt::default()).collect();
        self.generation = self.generation.wrapping_add(1);
        self.patch_wall = self.wall;
        self.rebuild_taps();
    }

    fn store_path(&self, feed: &str) -> String {
        format!("{}/{feed}.json", self.cfg.state_dir)
    }

    fn load_store(&mut self, feed: &str) {
        let p = self.store_path(feed);
        match std::fs::read(&p).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) {
            Some(v) => {
                self.store.patch = Patch::from_json(&v["patch"]);
                self.store.undo = v["undo"].as_array().map(|a| a.iter().map(|u| (Patch::from_json(&u["patch"]), u["command"].as_str().unwrap_or("").to_string())).collect()).unwrap_or_default();
                self.store.history = v["history"].as_array().map(|a| a.iter().map(|h| (h["time"].as_f64().unwrap_or(0.0), h["command"].as_str().unwrap_or("").to_string(), h["answer"].as_str().unwrap_or("").to_string())).collect()).unwrap_or_default();
                self.store.saved = true;
            }
            None => {
                self.store.patch = self.default_patch().0;
                self.store.saved = false;
            }
        }
    }

    /// atomic: write a temp file, then rename over the patch file
    fn save_store(&mut self) -> Result<(), String> {
        let Some(feed) = self.shader.as_ref().and_then(|s| s.feed.clone()) else { return Err("no feed".into()) };
        let _ = std::fs::create_dir_all(&self.cfg.state_dir);
        let p = self.store_path(&feed);
        let v = json!({
            "about": "music hub patch for the shader feed below. Change it ONLY with `mhub` (route add / set / rm, undo, reset); never edit this file.",
            "feed": feed,
            "shader": self.shader.as_ref().map(|s| s.path.clone()),
            "patch": self.store.patch.to_json(),
            "undo": self.store.undo.iter().map(|(p, c)| json!({"patch": p.to_json(), "command": c})).collect::<Vec<_>>(),
            "history": self.store.history.iter().map(|(t, c, a)| json!({"time": t, "command": c, "answer": a})).collect::<Vec<_>>(),
        });
        let tmp = format!("{p}.tmp{}", std::process::id());
        let body = serde_json::to_vec_pretty(&v).map_err(|e| e.to_string())?;
        std::fs::write(&tmp, body).map_err(|e| format!("{tmp}: {e}"))?;
        std::fs::rename(&tmp, &p).map_err(|e| format!("{p}: {e}"))?;
        self.store.saved = true;
        Ok(())
    }

    /// the shader's HUB_ROUTE lines as a patch (+ the problems of lines that do not apply)
    fn default_patch(&self) -> (Patch, Vec<String>) {
        let mut p = Patch { routes: Vec::new(), next_id: 1, taps: None };
        let mut probs = Vec::new();
        let lines = self.shader.as_ref().map(|s| s.default_routes.clone()).unwrap_or_default();
        for l in lines {
            let toks: Vec<&str> = l.split_whitespace().filter(|t| *t != "->").collect();
            let id = format!("r{}", p.next_id);
            match self.build_route(&id, &toks, &p) {
                Ok((r, _)) => {
                    p.routes.push(r);
                    p.next_id += 1;
                }
                Err(e) => probs.push(format!("HUB_ROUTE '{l}': {e}")),
            }
        }
        (p, probs)
    }

    // ---------------------------------------------------------------------------------------- song loading
    fn want_song(&mut self, path: Option<&str>) {
        if self.song_path.as_deref() == path {
            return;
        }
        self.song_path = path.map(str::to_string);
        self.song = None;
        self.song_polled = false;
        self.genre = Err("the song is loading".into());
        let Some(p) = path else {
            self.genre = Err("no song".into());
            return;
        };
        {
            let mut l = self.loader.lock().unwrap();
            if l.path == p && l.done {
                self.song = l.src.clone();
                self.song_polled = true;
                let (g, lab) = (l.genre.clone(), l.labels.clone());
                drop(l);
                self.take_genre(g, lab);
                return;
            }
            *l = Loaded { path: p.to_string(), src: None, done: false, err: None, genre: Err("the song is loading".into()), labels: None };
        }
        let cur = Arc::clone(&self.loader);
        let defs = Arc::clone(&self.defs);
        let p = p.to_string();
        let gdir = self.cfg.genre_dir.clone();
        let _ = std::thread::Builder::new().name("hub-pack".into()).spawn(move || {
            let t0 = std::time::Instant::now();
            let got = PackData::load(&p).map(|d| Arc::new(PackSources::build(Arc::new(d), defs)));
            let (g, lab) = load_genre(&p, gdir.as_deref());
            let mut c = cur.lock().unwrap();
            if c.path == p {
                c.done = true;
                c.genre = g;
                c.labels = lab;
                match got {
                    Ok(s) => {
                        c.src = Some(s);
                        c.err = Some(format!("loaded in {:.0} ms", t0.elapsed().as_secs_f64() * 1000.0));
                    }
                    Err(e) => c.err = Some(format!("not loadable: {e}")),
                }
            }
        });
    }

    fn poll_song(&mut self) {
        if self.song.is_some() || self.song_polled {
            return;
        }
        let Some(p) = self.song_path.clone() else { return };
        let l = self.loader.lock().unwrap();
        if l.path == p && l.done {
            self.song = l.src.clone();
            self.song_polled = true;
            let note = format!("music-hub: pack {p}: {}", l.err.clone().unwrap_or_default());
            let (g, lab) = (l.genre.clone(), l.labels.clone());
            drop(l);
            self.log.push(note);
            self.take_genre(g, lab);
            self.log.push(match &self.genre {
                Ok(r) => format!("music-hub: genre reading {} ({} steps)", r.path, r.n),
                Err(e) => format!("music-hub: no genre reading: {e}"),
            });
        }
    }

    /// the loaded song's genre reading + (when the hub has none yet, or it changed) the label list
    fn take_genre(&mut self, g: Result<Arc<Reading>, String>, lab: Option<(String, Arc<Labels>)>) {
        self.genre = g;
        if let Some((lp, l)) = lab {
            let changed = match &self.labels {
                None => true,
                Some(old) => old.names != l.names,
            };
            if changed {
                self.labels = Some(l);
                self.labels_path = Some(lp);
                // the routes may name genre sources: rebuild the shipped patch if it is the one in force
                if !self.store.saved {
                    self.store.patch = self.default_patch().0;
                }
                self.rebuild_taps();
            }
        }
    }

    /// load a pack synchronously (tests / the harness)
    pub fn load_song_now(&mut self, path: &str) -> Result<(), String> {
        let d = PackData::load(path).map_err(|e| e.to_string())?;
        let s = Arc::new(PackSources::build(Arc::new(d), Arc::clone(&self.defs)));
        let (g, lab) = load_genre(path, self.cfg.genre_dir.as_deref());
        *self.loader.lock().unwrap() = Loaded { path: path.into(), src: Some(s.clone()), done: true, err: None, genre: g.clone(), labels: lab.clone() };
        self.song_path = Some(path.into());
        self.song = Some(s);
        self.song_polled = true;
        self.take_genre(g, lab);
        Ok(())
    }

    pub fn pack(&self) -> Option<&Arc<PackSources>> {
        self.song.as_ref()
    }

    // ---------------------------------------------------------------------------------------- sources in the current mode
    fn resolve(&self, name: &str) -> Option<SrcRef> {
        if let Some(i) = self.index.get(name) {
            return Some(SrcRef { i: *i, sal: false, g: None });
        }
        if let Some(rest) = name.strip_prefix("genre.") {
            let l = self.labels.as_ref()?;
            if let Some(i) = l.slugs.iter().position(|s| s == rest) {
                return Some(SrcRef { i: usize::MAX, sal: false, g: Some(GSrc::Style(i)) });
            }
            return l.families.iter().position(|f| f.1 == rest).map(|f| SrcRef { i: usize::MAX, sal: false, g: Some(GSrc::Family(f)) });
        }
        let base = name.strip_suffix(".salience")?;
        self.index.get(base).map(|i| SrcRef { i: *i, sal: true, g: None })
    }

    fn kind(&self, r: SrcRef) -> Kind {
        if r.sal || r.g.is_some() { Kind::Level } else { self.defs[r.i].kind }
    }

    /// a reading is in force: pack mode, the song's side file and the label list loaded
    pub fn has_reading(&self) -> bool {
        self.mode == Mode::Pack && self.genre.is_ok() && self.labels.is_some()
    }

    /// share of a genre source at t (None = no reading)
    fn genre_share(&self, g: GSrc, t: f64) -> Option<f64> {
        if !self.has_reading() {
            return None;
        }
        let l = self.labels.as_ref()?;
        let m = match g {
            GSrc::Style(i) => l.mask(&[genre::Entry::Style(i)]),
            GSrc::Family(f) => l.mask(&[genre::Entry::Family(f)]),
        };
        self.genre.as_ref().ok()?.fraction(&m, t)
    }

    fn known_ref(&self, r: SrcRef) -> u8 {
        match r.g {
            Some(_) => if self.has_reading() { 2 } else { 0 },
            None => self.known(r.i),
        }
    }

    fn salience_ref(&self, r: SrcRef, t: f64) -> f64 {
        match r.g {
            Some(g) => self.genre_share(g, t).unwrap_or(0.0),
            None => self.salience(r.i, t),
        }
    }

    /// 0 absent, 1 live estimate, 2 pack
    fn known(&self, i: usize) -> u8 {
        match self.mode {
            Mode::Pack => {
                if self.song.as_ref().is_some_and(|s| s.known(i)) {
                    2
                } else {
                    0
                }
            }
            Mode::Live => LiveState::which(&self.defs[i].name).filter(|k| self.live.known(*k)).map(|_| 1).unwrap_or(0),
            Mode::None => 0,
        }
    }

    fn salience(&self, i: usize, t: f64) -> f64 {
        match self.mode {
            Mode::Pack => self.song.as_ref().map(|s| s.salience(i, t)).unwrap_or(0.0),
            Mode::Live => {
                if self.known(i) > 0 {
                    0.5
                } else {
                    0.0
                }
            }
            Mode::None => 0.0,
        }
    }

    fn raw(&self, r: SrcRef, t: f64) -> Option<f64> {
        if let Some(g) = r.g {
            return self.genre_share(g, t);
        }
        if self.known(r.i) == 0 {
            return None;
        }
        if r.sal {
            return Some(self.salience(r.i, t));
        }
        match self.mode {
            Mode::Pack => self.song.as_ref()?.value(r.i, t),
            Mode::Live => LiveState::which(&self.defs[r.i].name).and_then(|k| self.live.value(k, t)),
            Mode::None => None,
        }
    }

    fn norm(&self, r: SrcRef, t: f64) -> Option<f64> {
        if r.sal || r.g.is_some() {
            return self.raw(r, t);
        }
        if self.defs[r.i].kind == Kind::Event {
            return None;
        }
        let v = self.raw(r, t)?;
        Some(match (&self.mode, &self.song) {
            (Mode::Pack, Some(s)) => s.norm_of(r.i, v),
            _ => {
                // live: the same norms without a song (pitch is never live)
                let d = &self.defs[r.i];
                let x = match d.norm {
                    crate::sources::Norm::Lin(lo, hi) => (v - lo) / (hi - lo),
                    crate::sources::Norm::Div(k) => v / k,
                    _ => v,
                };
                if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 }
            }
        })
    }

    fn events_in(&self, i: usize, lo: f64, hi: f64) -> Vec<(f64, f64)> {
        if self.known(i) == 0 {
            return Vec::new();
        }
        match self.mode {
            Mode::Pack => {
                let ev = self.song.as_ref().map(|s| s.events(i)).unwrap_or(&[]);
                let a = ev.partition_point(|x| x.0 <= lo);
                let b = ev.partition_point(|x| x.0 <= hi);
                ev[a..b].to_vec()
            }
            Mode::Live => LiveState::which(&self.defs[i].name).map(|k| self.live.events(k, lo, hi)).unwrap_or_default(),
            Mode::None => Vec::new(),
        }
    }

    fn last_event(&self, i: usize, t: f64) -> Option<(f64, f64)> {
        if self.known(i) == 0 {
            return None;
        }
        match self.mode {
            Mode::Pack => {
                let ev = self.song.as_ref()?.events(i);
                let k = ev.partition_point(|x| x.0 <= t);
                (k > 0).then(|| ev[k - 1])
            }
            Mode::Live => LiveState::which(&self.defs[i].name).and_then(|k| self.live.last(k, t)),
            Mode::None => None,
        }
    }

    fn amount_at(&self, r: &Route, src: SrcRef, t: f64) -> f64 {
        match r.amount {
            Amount::Fixed(a) => a,
            Amount::Auto => self.salience_ref(src, t),
        }
    }

    /// the route's condition at t (true when there is none). Live: the future is not known -> evaluated now.
    fn when_ok(&self, r: &Route, t: f64) -> bool {
        let Some(c) = &r.when else { return true };
        let Some(cs) = self.resolve(&c.src) else { return false };
        let tt = if self.mode == Mode::Live { t.min(self.t) } else { t };
        cond_holds(c, self.raw(cs, tt))
    }

    // ---------------------------------------------------------------------------------------- the tick
    /// One frame. `now` = CLOCK_MONOTONIC s. Computes every slot for the moment the app will SHOW this snapshot
    /// (now + app delay) and writes the feed.
    pub fn tick(&mut self, now: f64, song: Option<&SongIn>, live: &LiveInput) {
        self.want_song(song.map(|s| s.path.as_str()));
        self.poll_song();
        let prev = (self.mode, self.t, self.wall, self.song_path.clone());
        let (mode, t, rate) = match (song, &self.song) {
            (Some(s), Some(_)) if s.anchored => (Mode::Pack, s.t_now + self.cfg.app_delay_s * s.rate, s.rate),
            _ if live.valid => (Mode::Live, now + self.cfg.app_delay_s, 1.0),
            _ => (Mode::None, now + self.cfg.app_delay_s, 0.0),
        };
        self.live.update(live, now, if prev.0 == Mode::Live { prev.1 } else { now });
        self.mode = mode;
        self.t = t;
        self.rate = rate;
        self.playing = rate > 0.0;
        self.wall = now;
        // song change / mode change: start over; a jump on the song's time line (seek): re-plan the triggers
        let jumped = prev.0 == mode && mode == Mode::Pack && (t - (prev.1 + (now - prev.2) * rate)).abs() > JUMP_S;
        if prev.0 != mode || prev.3 != self.song_path {
            for r in self.rt.iter_mut() {
                r.reset_triggers(false);
            }
        } else if jumped {
            for r in self.rt.iter_mut() {
                r.reset_triggers(false);
            }
            self.log.push(format!("music-hub: song jumped to {t:.2} s"));
        }
        // only what the tick needs (the whole ShaderInfo carries every HUB_GENRE / HUB_ROUTE line: not per frame)
        let Some((slots, feed)) = self.shader.as_ref().map(|s| (s.slots.clone(), s.feed.clone())) else { return };
        let mut recs: Vec<(String, u8, bool, [f32; 4])> = Vec::with_capacity(slots.len() + 2);
        for (k, slot) in slots.iter().enumerate() {
            let routes: Vec<Route> = self.store.patch.routes.iter().filter(|r| r.to == slot.name).cloned().collect();
            if slot.is_trigger() {
                let (v, interp) = self.tick_trigger(k, slot, &routes);
                recs.push((slot.uniform(), 4, interp, v));
            } else {
                let v = self.tick_level(k, slot, &routes);
                recs.push((slot.uniform(), 1, true, [v, 0.0, 0.0, 0.0]));
            }
        }
        let known_word = match mode {
            Mode::Pack => 2.0,
            Mode::Live => 1.0,
            Mode::None => 0.0,
        };
        let info = [known_word, if self.playing { 1.0 } else { 0.0 }, if mode == Mode::Pack { t as f32 } else { 0.0 }, (self.generation % 1_000_000) as f32];
        recs.push(("hub_info".into(), 4, false, info));
        // hub_genre = (reading known 0/1, share of the strongest style now, its index in labels.json or -1, 0)
        let g = if self.has_reading() {
            match self.genre.as_ref().ok().and_then(|r| r.shares(t).first().copied()) {
                Some((i, sh)) => [1.0, sh as f32, i as f32, 0.0],
                None => [1.0, 0.0, -1.0, 0.0],
            }
        } else {
            [0.0, 0.0, -1.0, 0.0]
        };
        recs.push(("hub_genre".into(), 4, false, g));
        // the feed
        if self.feed.is_none() && self.feed_err.is_none() {
            if let Some(f) = &feed {
                match FeedWriter::open(&format!("{}/{f}.bin", self.cfg.feeds_dir)) {
                    Ok(w) => self.feed = Some(w),
                    Err(e) => {
                        self.log.push(format!("music-hub: {e}"));
                        self.feed_err = Some(e);
                    }
                }
            }
        }
        if let Some(w) = self.feed.as_mut() {
            let rr: Vec<Rec> = recs.iter().map(|(n, c, i, v)| Rec { name: n, comps: *c, interp: *i, v: *v }).collect();
            w.write(now, &rr);
        }
    }

    fn tick_level(&mut self, k: usize, slot: &Slot, routes: &[Route]) -> f32 {
        let (lo, hi) = slot.range();
        let t = self.t;
        let mut contrib: Vec<(Arc<str>, f32)> = Vec::new();
        let mut any = false;
        let mut acc: f64 = 0.0;
        for r in routes {
            let Some(src) = self.resolve(&r.from) else { continue };
            if self.known_ref(src) == 0 {
                continue;
            }
            any = true;
            let x = if self.kind(src) == Kind::Event {
                match self.last_event(src.i, t) {
                    Some((te, s)) => shape_event(r, s).map(|s| s * (-(t - te).max(0.0) / r.decay.max(0.02)).exp()).unwrap_or(0.0),
                    None => 0.0,
                }
            } else {
                self.norm(src, t).map(|x| shape(r, x)).unwrap_or(0.0)
            };
            // a NEGATIVE amount (2026-11-25) = this source speaks against the slot: it subtracts from the sum
            let c = if self.when_ok(r, t) { (x * self.amount_at(r, src, t)).clamp(-AMOUNT_MAX, AMOUNT_MAX) } else { 0.0 };
            contrib.push((Arc::from(r.id.as_str()), c as f32));
            acc = match slot.combine {
                Combine::Sum => acc + c,
                Combine::Strongest => if c.abs() > acc.abs() { c } else { acc },
            };
        }
        // the genre tap: routes -> the value above lo times the opening; no routes -> the opening IS the value
        let open = self.opening(k, t);
        let target = match open {
            Some(o) if routes.is_empty() => if self.has_reading() { lo + (hi - lo) * o } else { slot.rest },
            _ if any => lo + (hi - lo) * acc.clamp(0.0, 1.0) * open.unwrap_or(1.0),
            _ => slot.rest,
        };
        let rt = &mut self.rt[k];
        let dt = 1.0 / 60.0;
        let y = match (rt.level, slot.smooth > 0.0) {
            (Some(y0), true) => y0 + (target - y0) * (1.0 - (-dt / slot.smooth).exp()),
            _ => target,
        };
        let y = if y.is_finite() { y.clamp(lo, hi) } else { slot.rest.clamp(lo, hi) };
        rt.level = Some(y);
        rt.out = [y as f32, 0.0, 0.0, 0.0];
        let wall = self.wall;
        rt.frames.push_back(Frame { wall, v: rt.out, contrib, open: open.map(|o| o as f32).unwrap_or(f32::NAN) });
        while rt.frames.front().is_some_and(|f| f.wall < wall - HIST_S) {
            rt.frames.pop_front();
        }
        y as f32
    }

    /// candidates of one route in (lo, hi]: (t, strength after shape x amount, route id)
    fn candidates(&mut self, k: usize, r: &Route, lo: f64, hi: f64, out: &mut Vec<(f64, f64, String)>) {
        let Some(src) = self.resolve(&r.from) else { return };
        if self.known_ref(src) == 0 {
            return;
        }
        if self.kind(src) == Kind::Event {
            for (te, s) in self.events_in(src.i, lo, hi) {
                if let Some(s) = shape_event(r, s) {
                    let v = (s * self.amount_at(r, src, te)).max(0.0);   // (a trigger ignores a negative amount)
                    if v > 1e-3 && self.when_ok(r, te) {
                        out.push((te, v.min(1.0), r.id.clone()));
                    }
                }
            }
            return;
        }
        // a level / value / flag through its threshold: fires each time it rises through it (60 checks per second;
        // live: only up to now, the future is not known)
        let Some(th) = r.threshold else { return };
        let hi = if self.mode == Mode::Live { hi.min(self.t) } else { hi };
        let k0 = (lo * 60.0).floor() as i64 + 1;
        let k1 = (hi * 60.0).floor() as i64;
        let mut armed = self.rt[k].armed.get(&r.id).copied();
        for g in k0..=k1 {
            let tg = g as f64 / 60.0;
            let x = self.norm(src, tg).unwrap_or(0.0);
            let x = if r.invert { 1.0 - x } else { x };
            match armed {
                None => armed = Some(x < th),
                Some(true) if x >= th => {
                    armed = Some(false);
                    let v = self.amount_at(r, src, tg).max(0.0);
                    if v > 1e-3 && self.when_ok(r, tg) {
                        out.push((tg, v.min(1.0), r.id.clone()));
                    }
                }
                Some(false) if x < th - 0.05 => armed = Some(true),
                _ => {}
            }
        }
        if let Some(a) = armed {
            self.rt[k].armed.insert(r.id.clone(), a);
        }
    }

    fn tick_trigger(&mut self, k: usize, slot: &Slot, routes: &[Route]) -> ([f32; 4], bool) {
        let t = self.t;
        let hi = t + slot.lead;
        let lo = self.rt[k].horizon.unwrap_or(t - 1e-6);
        if self.mode != Mode::None && hi > lo {
            let mut c: Vec<(f64, f64, String)> = Vec::new();
            for r in routes {
                self.candidates(k, r, lo, hi, &mut c);
            }
            c.sort_by(|a, b| a.0.total_cmp(&b.0));
            // coincident moments (within 30 ms) are one firing: strongest wins, or the strengths add up
            let mut i = 0;
            while i < c.len() {
                let t0 = c[i].0;
                let mut j = i;
                while j < c.len() && c[j].0 - t0 <= MERGE_S {
                    j += 1;
                }
                let grp = &c[i..j];
                let best = grp.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
                let strength = match slot.combine {
                    Combine::Strongest => best.1,
                    Combine::Sum => grp.iter().map(|x| x.1).sum::<f64>().min(1.0),
                };
                // the genre tap: the firing's strength x the opening at its moment; too weak = held back (never
                // announced, does not count for the gap)
                let open = self.opening(k, best.0);
                let strength = strength * open.unwrap_or(1.0);
                if open.is_some() && strength < genre::MIN_STRENGTH {
                    self.rt[k].held.push_back(best.0);
                    i = j;
                    continue;
                }
                let fire = Fire { t: best.0, strength: strength.clamp(0.0, 1.0), winner: best.2.clone(), contrib: grp.iter().map(|x| (x.2.clone(), x.1)).collect() };
                let rt = &mut self.rt[k];
                let prev_t = rt.committed.back().map(|f| f.t).or(rt.last.as_ref().map(|f| f.t));
                if prev_t.is_none_or(|p| fire.t - p >= slot.gap - 1e-9) {
                    rt.committed.push_back(fire);
                }
                i = j;
            }
            self.rt[k].horizon = Some(hi);
        }
        let wall = self.wall;
        let open_now = self.opening(k, t);
        let rt = &mut self.rt[k];
        while rt.held.front().is_some_and(|x| *x <= t) {
            rt.held.pop_front();
            rt.held_rec.push_back(wall);
        }
        while rt.held_rec.len() > 4000 || rt.held_rec.front().is_some_and(|w| *w < wall - HIST_S) {
            rt.held_rec.pop_front();
        }
        while rt.committed.front().is_some_and(|f| f.t <= t) {
            let f = rt.committed.pop_front().unwrap();
            rt.fires.push_back(FireRec { wall, strength: f.strength, winner: f.winner.clone(), contrib: f.contrib.clone() });
            rt.last = Some(f);
        }
        while rt.fires.len() > 4000 || rt.fires.front().is_some_and(|f| f.wall < wall - HIST_S) {
            rt.fires.pop_front();
        }
        // song seconds -> real seconds (a paused song: its own seconds, frozen)
        let rate = if self.rate > 0.05 { self.rate } else { 1.0 };
        let (nin, ns) = match rt.committed.front() {
            Some(f) if self.mode != Mode::None => (((f.t - t) / rate).clamp(0.0, NONE_S), f.strength),
            _ => (NONE_S, 0.0),
        };
        let (since, ls) = match &rt.last {
            Some(f) if self.mode != Mode::None => (((t - f.t) / rate).clamp(0.0, NONE_S), f.strength),
            _ => (NONE_S, 0.0),
        };
        let v = [nin as f32, ns as f32, since as f32, ls as f32];
        // a countdown that jumps up (new target) or a "since" that resets = a jump: no smoothing across it
        let p = rt.out;
        let interp = !(v[0] > p[0] + 1e-4 || v[2] + 1e-4 < p[2] || v[1] != p[1] || v[3] != p[3]);
        rt.out = v;
        rt.frames.push_back(Frame { wall, v, contrib: Vec::new(), open: open_now.map(|o| o as f32).unwrap_or(f32::NAN) });
        while rt.frames.front().is_some_and(|f| f.wall < wall - HIST_S) {
            rt.frames.pop_front();
        }
        (v, interp)
    }

    // ---------------------------------------------------------------------------------------- genre taps
    /// slot k's genre opening at song time t: None = the slot has no list (untouched); 1 = no reading (fully open)
    fn opening(&self, k: usize, t: f64) -> Option<f64> {
        let tap = self.taps_rt.get(k)?.as_ref()?;
        if !self.has_reading() {
            return Some(1.0);
        }
        let f = self.genre.as_ref().ok().and_then(|r| r.fraction(&tap.mask, t));
        Some(f.map(|f| (f * tap.gain).min(1.0)).unwrap_or(1.0))
    }

    /// the opening of a slot now, by name (tests / tools)
    pub fn opening_now(&self, slot: &str) -> Option<f64> {
        let k = self.shader.as_ref()?.slots.iter().position(|s| s.name == slot)?;
        self.opening(k, self.t)
    }

    /// the shader's HUB_GENRE lines as taps (several lines per slot add up; the last gain counts) + their problems
    fn shader_taps(&self) -> (BTreeMap<String, Tap>, Vec<String>) {
        let mut out: BTreeMap<String, Tap> = BTreeMap::new();
        let mut warn = Vec::new();
        let Some(sh) = &self.shader else { return (out, warn) };
        if !sh.genre_lines.is_empty() && self.labels.is_none() {
            warn.push(format!("the genre label list is not loaded ({}): the HUB_GENRE names are unchecked and every tap stays fully open", self.cfg.genre_dir.as_deref().map(|d| format!("{d}/labels.json")).unwrap_or_else(|| "genre_v1/labels.json next to the packs".into())));
        }
        for (n, body) in &sh.genre_lines {
            let gl = match genre::parse_line(body) {
                Ok(g) => g,
                Err(e) => {
                    warn.push(format!("line {n}: {e}; the line is skipped"));
                    continue;
                }
            };
            if !sh.slots.iter().any(|s| s.name == gl.slot) {
                let names: Vec<String> = sh.slots.iter().map(|s| s.name.clone()).collect();
                let dym = did_you_mean(&gl.slot, &names);
                warn.push(format!("line {n}: HUB_GENRE names the slot '{}', which this shader does not declare{}; the line is skipped", gl.slot, if dym.is_empty() { String::new() } else { format!(" (did you mean {}?)", dym.join(" or ")) }));
                continue;
            }
            let tap = out.entry(gl.slot.clone()).or_insert(Tap { styles: Vec::new(), gain: 1.0 });
            if let Some(g) = gl.gain {
                tap.gain = g;
            }
            for w in gl.styles {
                let word = match &self.labels {
                    Some(l) => match l.find(&w) {
                        Ok(e) => l.word(&e),
                        Err(e) => {
                            warn.push(format!("line {n} (slot {}): {e} It is left out of the list.", gl.slot));
                            continue;
                        }
                    },
                    None => w,
                };
                if !tap.styles.contains(&word) {
                    tap.styles.push(word);
                }
            }
        }
        for (slot, t) in &out {
            if t.styles.is_empty() {
                warn.push(format!("slot {slot}: HUB_GENRE gives a gain but no styles, so the slot is untouched by genre"));
            }
        }
        (out, warn)
    }

    /// the taps in force: saved ones (changed with mhub tap) or the shader's lines
    fn taps(&self) -> BTreeMap<String, Tap> {
        match &self.store.patch.taps {
            Some(m) => m.clone(),
            None => self.shader_taps().0,
        }
    }

    fn rebuild_taps(&mut self) {
        let (_, mut warn) = self.shader_taps();
        let taps = self.taps();
        let slots = self.slots();
        self.taps_rt = slots
            .iter()
            .map(|s| {
                let t = taps.get(&s.name)?;
                let l = self.labels.as_ref()?;
                let entries: Vec<genre::Entry> = t
                    .styles
                    .iter()
                    .filter_map(|w| match l.find(w) {
                        Ok(e) => Some(e),
                        Err(_) => {
                            warn.push(format!("slot {}: the saved tap names '{w}', which is not in the label list; it is ignored", s.name));
                            None
                        }
                    })
                    .collect();
                let mask = l.mask(&entries);
                let n = genre::mask_count(&mask);
                (n > 0).then_some(TapRt { mask, n, gain: t.gain })
            })
            .collect();
        if self.store.patch.taps.is_some() {
            for name in taps.keys() {
                if !slots.iter().any(|s| &s.name == name) {
                    warn.push(format!("the saved tap of '{name}' has no slot in this shader: kept, not used"));
                }
            }
        }
        self.tap_warnings = warn;
    }

    /// one plain sentence about a slot's genre tap
    fn tap_sentence(&self, slot: &str) -> String {
        let taps = self.taps();
        let k = self.slots().iter().position(|s| s.name == slot);
        match (taps.get(slot), k.and_then(|k| self.taps_rt.get(k).cloned().flatten())) {
            (Some(t), Some(rt)) => {
                let o = k.and_then(|k| self.opening(k, self.t)).unwrap_or(1.0);
                format!(
                    "{slot}'s genre tap lists {} style(s) ({} entr{}){}; {}",
                    rt.n,
                    t.styles.len(),
                    if t.styles.len() == 1 { "y" } else { "ies" },
                    if t.gain != 1.0 { format!(", gain {}", fmt(t.gain)) } else { String::new() },
                    if self.has_reading() { format!("it is open {:.2} now.", o) } else { "no genre reading for this song, so it is fully open.".into() }
                )
            }
            (Some(_), None) if self.labels.is_none() => format!("{slot} has a genre tap, but the label list is not loaded: it stays fully open."),
            (Some(_), None) => format!("{slot} has a genre tap with no valid styles: untouched by genre."),
            (None, _) => format!("{slot} has no genre tap: genre does not touch it."),
        }
    }

    /// what the slots show now (tests)
    pub fn slot_out(&self, name: &str) -> Option<[f32; 4]> {
        let k = self.shader.as_ref()?.slots.iter().position(|s| s.name == name)?;
        Some(self.rt[k].out)
    }

    pub fn routes(&self) -> &[Route] {
        &self.store.patch.routes
    }

    // ---------------------------------------------------------------------------------------- commands
    fn slots(&self) -> Vec<Slot> {
        self.shader.as_ref().map(|s| s.slots.clone()).unwrap_or_default()
    }

    fn slot_list(&self) -> String {
        let s = self.slots();
        if s.is_empty() {
            return "(this shader declares no slots)".into();
        }
        s.iter().map(|s| format!("{} ({})", s.name, if s.is_trigger() { "trigger".to_string() } else { let (lo, hi) = s.range(); format!("level {}..{}", fmt(lo), fmt(hi)) })).collect::<Vec<_>>().join(", ")
    }

    fn no_shader(&self) -> String {
        "No hub shader is on screen, so there are no slots to route to. A shader takes part when its source has '#define FEED <name>' \
         and '// HUB_SLOT ...' lines and it is the visible wallpaper (test aid: put a shader path into ~/.shader/hub/pinned_shader). \
         `mhub describe` still lists every source."
            .into()
    }

    /// teaching message for a name that is not a source
    fn unknown_source(&self, w: &str) -> String {
        let names: Vec<String> = self.defs.iter().map(|d| d.name.clone()).collect();
        if SUBJECTS.contains(&w) {
            let own: Vec<&str> = self.defs.iter().filter(|d| d.subject == w).map(|d| d.name.as_str()).collect();
            return format!("'{w}' is a subject, not a source; its sources are: {}.", own.join(", "));
        }
        if let Some((subj, prop)) = w.split_once('.') {
            if SUBJECTS.contains(&subj) {
                let own: Vec<&str> = self.defs.iter().filter(|d| d.subject == subj).map(|d| d.name.as_str()).collect();
                let ev = self.defs.iter().find(|d| d.subject == subj && d.kind == Kind::Event).map(|d| d.name.clone());
                let hint = match (prop, ev) {
                    ("next" | "in" | "since" | "strength" | "onset" | "hits", Some(e)) => format!(" The {subj} events are the source {e}: a trigger slot reads its next and last moment by itself, so there is no separate '{prop}'."),
                    _ => String::new(),
                };
                let dym = did_you_mean(w, &names);
                return format!("'{w}' is not a source.{hint} {}The sources of {subj} are: {}.", if dym.is_empty() { String::new() } else { format!("Did you mean {}? ", dym.join(" or ")) }, own.join(", "));
            }
        }
        let dym = did_you_mean(w, &names);
        format!(
            "'{w}' is not a source. {}Sources are named <subject>.<property>; subjects: {}. Add '.salience' to any source for how much it stands out right now. `mhub describe` lists all {} with their meaning.",
            if dym.is_empty() { String::new() } else { format!("Did you mean {}? ", dym.join(" or ")) },
            SUBJECTS.join(" "),
            self.defs.len()
        )
    }

    fn unknown_slot(&self, w: &str) -> String {
        let names: Vec<String> = self.slots().iter().map(|s| s.name.clone()).collect();
        let dym = did_you_mean(w, &names);
        format!("'{w}' is not a slot of this shader. {}Its slots: {}.", if dym.is_empty() { String::new() } else { format!("Did you mean {}? ", dym.join(" or ")) }, self.slot_list())
    }

    /// up to three known sources of the kinds a slot takes, the most salient now first
    fn fitting(&self, trigger: bool, prefer_subject: &str) -> Vec<String> {
        let mut c: Vec<(f64, &Def)> = self
            .defs
            .iter()
            .enumerate()
            .filter(|(i, d)| (d.kind == Kind::Event) == trigger && (self.mode == Mode::None || self.known(*i) > 0))
            .map(|(i, d)| (self.salience(i, self.t) + if d.subject == prefer_subject { 2.0 } else { 0.0 }, d))
            .collect();
        c.sort_by(|a, b| b.0.total_cmp(&a.0));
        c.into_iter().take(3).map(|x| x.1.name.clone()).collect()
    }

    /// check + build a route from route-add words: <from> <to> [amount] [options]
    fn build_route(&self, id: &str, toks: &[&str], patch: &Patch) -> Result<(Route, Vec<String>), String> {
        if toks.len() < 2 {
            return Err("route add needs at least: route add <from source> <to slot> [amount -2..2|auto] [options]. Example: route add kick.hit wall_dash 1".into());
        }
        let (from, to) = (toks[0], toks[1]);
        if self.resolve(from).is_none() && self.slots().iter().any(|s| s.name == from) {
            return Err(format!("'{from}' is a slot; the order is <from source> <to slot>{}.", if self.resolve(to).is_some() { format!(": try 'route add {to} {from}'") } else { String::new() }));
        }
        let src = self.resolve(from).ok_or_else(|| self.unknown_source(from))?;
        let slot = self.slots().into_iter().find(|s| s.name == to).ok_or_else(|| self.unknown_slot(to))?;
        let mut r = Route::new(id, from, to);
        let mut notes = Vec::new();
        let mut rest = &toks[2..];
        if let Some(a) = rest.first() {
            if *a == "auto" {
                r.amount = Amount::Auto;
                rest = &rest[1..];
            } else if let Ok(v) = a.parse::<f64>() {
                if !v.is_finite() {
                    return Err("the amount must be a finite number -2..2 or 'auto' (negative = this source speaks AGAINST the slot; level slots only)".into());
                }
                let c = v.clamp(-AMOUNT_MAX, AMOUNT_MAX);
                if c != v {
                    notes.push(format!("amount {} was clamped to {}", fmt(v), fmt(c)));
                }
                r.amount = Amount::Fixed(c);
                rest = &rest[1..];
            }
        }
        apply_options(&mut r, rest, false, &mut notes)?;
        self.check_route(&r, &slot, src, patch)?;
        Ok((r, notes))
    }

    fn check_route(&self, r: &Route, slot: &Slot, src: SrcRef, patch: &Patch) -> Result<(), String> {
        let kind = self.kind(src);
        if slot.is_trigger() && kind != Kind::Event && r.threshold.is_none() {
            return Err(format!(
                "{} is a {} and {} is a trigger slot, which fires on moments. Either add 'threshold <0..1>' to fire each time {} rises through that value (e.g. route add {} {} 1 threshold 0.5), or use an event source such as {}.",
                r.from, kind.word(), slot.name, r.from, r.from, slot.name, self.fitting(true, if src.g.is_some() { "mix" } else { self.defs[src.i].subject }).join(", ")
            ));
        }
        if let Some(c) = &r.when {
            let cs = self.resolve(&c.src).ok_or_else(|| format!("in 'when': {}", self.unknown_source(&c.src)))?;
            if self.kind(cs) == Kind::Event {
                return Err(format!("'when {}' needs a level, value or flag to compare; {} is an event (moments). Use e.g. {}.rate, {}.salience or another level.", c.src, c.src, self.defs[cs.i].subject, c.src));
            }
        }
        let others: Vec<&Route> = patch.routes.iter().filter(|x| x.id != r.id).collect();
        if others.iter().filter(|x| x.to == slot.name).count() >= MAX_ROUTES_PER_SLOT {
            return Err(format!("{} already has {MAX_ROUTES_PER_SLOT} routes (the limit per slot); remove one first (mhub route rm <id>).", slot.name));
        }
        if others.len() >= MAX_ROUTES {
            return Err(format!("the patch already has {MAX_ROUTES} routes (the limit); remove one first."));
        }
        Ok(())
    }

    /// one plain sentence: what drives a slot now
    fn slot_sentence(&self, slot: &str) -> String {
        let rs: Vec<&Route> = self.store.patch.routes.iter().filter(|r| r.to == slot).collect();
        let Some(s) = self.slots().into_iter().find(|s| s.name == slot) else { return format!("{slot} is not a slot of the active shader.") };
        if rs.is_empty() {
            return if s.is_trigger() { format!("{slot} now has no routes and never fires.") } else { format!("{slot} now has no routes and rests at {}.", fmt(s.rest)) };
        }
        let parts: Vec<String> = rs
            .iter()
            .map(|r| {
                let o = r.options();
                format!("{} ({}{}{}, {})", r.from, r.amount_word(), if o.is_empty() { "" } else { ", " }, o, r.id)
            })
            .collect();
        let list = match parts.len() {
            1 => parts[0].clone(),
            _ => format!("{} and {}", parts[..parts.len() - 1].join(", "), parts[parts.len() - 1]),
        };
        if s.is_trigger() {
            format!("{slot} now fires on {list}{}.", if rs.len() > 1 { format!(", the {} winning when they coincide", if s.combine == Combine::Sum { "sum" } else { "strongest" }) } else { String::new() })
        } else {
            format!("{slot} now follows {list}{}.", if rs.len() > 1 { format!(", {}", if s.combine == Combine::Sum { "summed" } else { "the strongest counting" }) } else { String::new() })
        }
    }

    fn commit(&mut self, before: Patch, command: &str, answer: String) -> Reply {
        let mut answer = answer;
        self.store.undo.push((before, command.to_string()));
        if self.store.undo.len() > UNDO_MAX {
            self.store.undo.remove(0);
        }
        self.store.history.push((unix_now(), command.to_string(), answer.clone()));
        if self.store.history.len() > HISTORY_MAX {
            self.store.history.remove(0);
        }
        if let Err(e) = self.save_store() {
            answer.push_str(&format!(" (WARNING: the patch could not be saved: {e}; it is live until shader-audio restarts)"));
        }
        self.after_patch_change();
        ok(answer)
    }

    fn after_patch_change(&mut self) {
        self.rebuild_taps();
        self.generation = self.generation.wrapping_add(1);
        self.patch_wall = self.wall;
        for r in self.rt.iter_mut() {
            r.reset_triggers(true);
        }
    }

    /// one command line (the words after `mhub`)
    pub fn command(&mut self, args: &[String]) -> Reply {
        let a: Vec<&str> = args.iter().map(String::as_str).collect();
        let line = a.join(" ");
        const VERBS: [&str; 9] = ["describe", "route", "tap", "genre", "watch", "undo", "history", "reset", "help"];
        match a.as_slice() {
            [] | ["help"] | ["--help"] | ["-h"] => ok(self.help()),
            ["describe", "--genres"] | ["describe", "genres"] => ok(self.describe_full(true)),
            ["describe", ..] => ok(self.describe()),
            ["genre"] => ok(self.genre_answer()),
            ["genre", "styles", rest @ ..] => ok(self.styles_answer(&rest.join(" "))),
            ["genre", other, ..] => err(format!("'genre {other}' is not a verb. The genre verbs: genre (the reading now + every tap's opening), genre styles [word | all] (the style names to put on a tap list).")),
            ["tap", slot, verb, rest @ ..] => self.tap_cmd(&line, slot, verb, rest),
            ["tap", slot] => self.tap_cmd(&line, slot, "list", &[]),
            ["tap"] => err(format!("The tap verbs: {}. Slots: {}.", TAP_VERBS, self.slot_list())),
            ["route", "add", rest @ ..] => {
                if self.shader.is_none() {
                    return err(self.no_shader());
                }
                let before = self.store.patch.clone();
                let id = format!("r{}", self.store.patch.next_id.max(1));
                match self.build_route(&id, rest, &before) {
                    Ok((r, notes)) => {
                        let to = r.to.clone();
                        self.store.patch.routes.push(r);
                        self.store.patch.next_id = self.store.patch.next_id.max(1) + 1;
                        let mut s = format!("Added {id}. {}", self.slot_sentence(&to));
                        if !notes.is_empty() {
                            s.push_str(&format!(" Note: {}.", notes.join("; ")));
                        }
                        self.commit(before, &line, s)
                    }
                    Err(e) => err(format!("Nothing changed. {e}")),
                }
            }
            ["route", "set", id, rest @ ..] => {
                if self.shader.is_none() {
                    return err(self.no_shader());
                }
                let before = self.store.patch.clone();
                let Some(pos) = before.routes.iter().position(|r| r.id == *id) else { return err(format!("Nothing changed. {}", self.unknown_route(id))) };
                if rest.is_empty() {
                    return err(format!("Nothing changed. Say what to set, e.g. 'route set {id} amount 0.5', 'route set {id} auto', 'route set {id} threshold 0.4', 'route set {id} when vocals.share above 0.3', 'route set {id} when none', 'route set {id} from snare.hit', 'route set {id} to <slot>'."));
                }
                let mut r = before.routes[pos].clone();
                let mut notes = Vec::new();
                let mut toks: Vec<&str> = Vec::new();
                let mut i = 0;
                while i < rest.len() {
                    match rest[i] {
                        "from" if i + 1 < rest.len() => {
                            r.from = rest[i + 1].to_string();
                            i += 2;
                        }
                        "to" if i + 1 < rest.len() => {
                            r.to = rest[i + 1].to_string();
                            i += 2;
                        }
                        "auto" => {
                            r.amount = Amount::Auto;
                            i += 1;
                        }
                        w if i == 0 && w.parse::<f64>().is_ok() => {
                            toks.push("amount");
                            toks.push(w);
                            i += 1;
                        }
                        w => {
                            toks.push(w);
                            i += 1;
                        }
                    }
                }
                if let Err(e) = apply_options(&mut r, &toks, true, &mut notes) {
                    return err(format!("Nothing changed. {e}"));
                }
                let Some(src) = self.resolve(&r.from) else { return err(format!("Nothing changed. {}", self.unknown_source(&r.from))) };
                let Some(slot) = self.slots().into_iter().find(|s| s.name == r.to) else { return err(format!("Nothing changed. {}", self.unknown_slot(&r.to))) };
                if let Err(e) = self.check_route(&r, &slot, src, &before) {
                    return err(format!("Nothing changed. {e}"));
                }
                let old_to = before.routes[pos].to.clone();
                self.store.patch.routes[pos] = r.clone();
                let mut s = format!("Changed {id}. {}", self.slot_sentence(&r.to));
                if old_to != r.to {
                    s.push_str(&format!(" {}", self.slot_sentence(&old_to)));
                }
                if !notes.is_empty() {
                    s.push_str(&format!(" Note: {}.", notes.join("; ")));
                }
                self.commit(before, &line, s)
            }
            ["route", "rm" | "remove" | "delete" | "del", id] => {
                let before = self.store.patch.clone();
                let Some(pos) = before.routes.iter().position(|r| r.id == *id) else { return err(format!("Nothing changed. {}", self.unknown_route(id))) };
                let r = self.store.patch.routes.remove(pos);
                let s = format!("Removed {id} ({} -> {}). {}", r.from, r.to, self.slot_sentence(&r.to));
                self.commit(before, &line, s)
            }
            ["route", "rm" | "remove" | "delete" | "del"] => err(format!("Nothing changed. Say which route: route rm <id>. Routes: {}.", self.route_ids())),
            ["route", "set"] => err(format!("Nothing changed. Say which route: route set <id> <what>. Routes: {}.", self.route_ids())),
            ["route", other, ..] => err(format!("'route {other}' is not a verb. The route verbs: route add <from> <to> [amount] [options], route set <id> <what>, route rm <id>.")),
            ["route"] => err("The route verbs: route add <from> <to> [amount] [options], route set <id> <what>, route rm <id>.".to_string()),
            ["add", ..] | ["set", ..] | ["rm", ..] | ["remove", ..] => err(format!("Nothing changed. Route verbs start with 'route': mhub route {line}.")),
            ["watch", slot, rest @ ..] => {
                let secs = match rest.first() {
                    None => 10.0,
                    Some(s) => match s.parse::<f64>() {
                        Ok(v) if v.is_finite() && v > 0.0 => v.min(HIST_S),
                        _ => return err(format!("watch takes seconds as a number 1..{HIST_S:.0}, got '{s}'.")),
                    },
                };
                self.watch(slot, secs)
            }
            ["watch"] => err(format!("watch needs a slot: watch <slot> [seconds]. Slots: {}.", self.slot_list())),
            ["undo"] => {
                let Some((p, cmd)) = self.store.undo.pop() else { return err("Nothing to undo: no change has been made to this shader's patch.") };
                self.store.patch = p;
                let s = format!("Undid '{cmd}'. The patch now has {} route(s): {}", self.store.patch.routes.len(), self.patch_line());
                self.store.history.push((unix_now(), "undo".into(), s.clone()));
                if let Err(e) = self.save_store() {
                    return err(format!("undo applied in memory but not saved: {e}"));
                }
                self.after_patch_change();
                ok(s)
            }
            ["history"] => ok(self.history()),
            ["reset"] => {
                if self.shader.is_none() {
                    return err(self.no_shader());
                }
                let before = self.store.patch.clone();
                let (p, probs) = self.default_patch();
                // the taps go back to the shader's HUB_GENRE lines too
                self.store.patch = Patch { routes: p.routes, next_id: before.next_id.max(p.next_id), taps: None };
                // ids of the shipped routes start again at r1; later additions continue after the highest id ever used
                let mut s = format!("Reset to the shader's shipped patch: {}", self.patch_line());
                if !probs.is_empty() {
                    s.push_str(&format!(" ({} shipped line(s) did not apply: {})", probs.len(), probs.join("; ")));
                }
                self.commit(before, &line, s)
            }
            ["sources"] => ok(self.describe()),
            [w, ..] => {
                let verbs: Vec<String> = VERBS.iter().map(|s| s.to_string()).collect();
                let dym = did_you_mean(w, &verbs);
                err(format!("'{w}' is not a verb. {}{}", if dym.is_empty() { String::new() } else { format!("Did you mean {}? ", dym.join(" or ")) }, self.help()))
            }
        }
    }

    fn unknown_route(&self, id: &str) -> String {
        format!("There is no route '{id}'. Routes: {}.", self.route_ids())
    }

    fn route_ids(&self) -> String {
        if self.store.patch.routes.is_empty() {
            return "none yet".into();
        }
        self.store.patch.routes.iter().map(|r| format!("{} ({} -> {})", r.id, r.from, r.to)).collect::<Vec<_>>().join(", ")
    }

    fn patch_line(&self) -> String {
        let ss = self.slots();
        if ss.is_empty() {
            return "no slots.".into();
        }
        ss.iter().map(|s| self.slot_sentence(&s.name)).collect::<Vec<_>>().join(" ")
    }

    fn help(&self) -> String {
        format!("mhub verbs: describe [--genres] | route add <from> <to> [amount -2..2|auto] [threshold x] [curve x] [invert] [decay s] [when <source> above|below x] | route set <id> <what> | route rm <id> | {TAP_VERBS} | genre | genre styles [word|all] | watch <slot> [seconds] | undo | history | reset. Start with `mhub describe` (one JSON document with everything needed).")
    }

    // ---------------------------------------------------------------------------------------- genre verbs
    fn tap_cmd(&mut self, line: &str, slot: &str, verb: &str, rest: &[&str]) -> Reply {
        if self.shader.is_none() {
            return err(self.no_shader());
        }
        const TV: [&str; 5] = ["add", "rm", "gain", "list", "clear"];
        if !self.slots().iter().any(|s| s.name == slot) {
            if TV.contains(&slot) && self.slots().iter().any(|s| s.name == verb) {
                return err(format!("Nothing changed. The slot comes first: mhub tap {verb} {slot}{}{}.", if rest.is_empty() { "" } else { " " }, rest.join(" ")));
            }
            return err(format!("Nothing changed. {}", self.unknown_slot(slot)));
        }
        let Some(labels) = self.labels.clone() else {
            return err(format!("Nothing changed. The genre label list is not loaded ({}), so no style name can be checked. It is written by the genre export on comrade and synced with the side files.", self.labels_path.clone().or_else(|| self.cfg.genre_dir.as_ref().map(|d| format!("{d}/labels.json"))).unwrap_or_else(|| "genre_v1/labels.json next to the packs".into())));
        };
        let before = self.store.patch.clone();
        let mut taps = self.taps();
        let answer = match verb {
            "list" | "show" => return ok(self.tap_list(slot)),
            "add" | "rm" | "remove" | "del" | "delete" => {
                let add = verb == "add";
                let words = rest.join(" ");
                let names: Vec<&str> = words.split('|').map(str::trim).filter(|w| !w.is_empty()).collect();
                if names.is_empty() {
                    return err(format!("Nothing changed. Say which style(s): mhub tap {slot} {verb} Rock---Death Metal (several: separate them with |; a whole family: Rock---*). `mhub genre styles <word>` lists names."));
                }
                let mut entries = Vec::new();
                let mut bad = Vec::new();
                for w in &names {
                    match labels.find(w) {
                        Ok(e) => entries.push(labels.word(&e)),
                        Err(e) => bad.push(e),
                    }
                }
                if !bad.is_empty() {
                    return err(format!("Nothing changed. {}", bad.join(" ")));
                }
                let tap = taps.entry(slot.to_string()).or_insert(Tap { styles: Vec::new(), gain: 1.0 });
                let mut done = Vec::new();
                let mut notes = Vec::new();
                for e in entries {
                    if add {
                        if tap.styles.contains(&e) {
                            notes.push(format!("{e} was already on the list"));
                        } else {
                            tap.styles.push(e.clone());
                            done.push(e);
                        }
                    } else if let Some(p) = tap.styles.iter().position(|x| *x == e) {
                        tap.styles.remove(p);
                        done.push(e);
                    } else {
                        let fam = e.split("---").next().unwrap_or("").to_string();
                        let hint = if tap.styles.contains(&format!("{fam}---*")) { format!(" (it is covered by the entry '{fam}---*'; remove that and add the styles you want)") } else { String::new() };
                        notes.push(format!("{e} is not on the list{hint}"));
                    }
                }
                if done.is_empty() {
                    return err(format!("Nothing changed: {}. {}", notes.join("; "), self.tap_brief(slot, &taps)));
                }
                if tap.styles.is_empty() {
                    taps.remove(slot);
                }
                let mut s = format!("{} {} {} {slot}'s genre tap.", if add { "Added" } else { "Removed" }, done.join(" | "), if add { "to" } else { "from" });
                if !notes.is_empty() {
                    s.push_str(&format!(" Note: {}.", notes.join("; ")));
                }
                s
            }
            "gain" => {
                let Some(v) = rest.first().and_then(|x| x.parse::<f64>().ok()).filter(|v| v.is_finite()) else {
                    return err(format!("Nothing changed. gain takes a number 0..{}: mhub tap {slot} gain 1.5 (the opening x gain, at most 1; default 1).", genre::GAIN_MAX));
                };
                let Some(tap) = taps.get_mut(slot) else {
                    return err(format!("Nothing changed. {slot} has no genre list yet, so a gain would do nothing; add styles first: mhub tap {slot} add <style>."));
                };
                let c = v.clamp(0.0, genre::GAIN_MAX);
                tap.gain = c;
                format!("{slot}'s genre tap gain is now {}{}.", fmt(c), if c != v { format!(" (clamped from {})", fmt(v)) } else { String::new() })
            }
            "clear" => {
                if taps.remove(slot).is_none() {
                    return err(format!("Nothing changed: {slot} has no genre list."));
                }
                format!("Cleared {slot}'s genre list: genre no longer touches it.")
            }
            other => return err(format!("'tap {slot} {other}' is not a verb. {TAP_VERBS}.")),
        };
        self.store.patch.taps = Some(taps);
        self.rebuild_taps();
        let answer = format!("{answer} {}", self.tap_sentence(slot));
        self.commit(before, line, answer)
    }

    fn tap_brief(&self, slot: &str, taps: &BTreeMap<String, Tap>) -> String {
        match taps.get(slot) {
            Some(t) => format!("{slot}'s list: {}.", t.styles.join(" | ")),
            None => format!("{slot} has no genre list."),
        }
    }

    fn tap_list(&self, slot: &str) -> String {
        let taps = self.taps();
        let sentence = self.tap_sentence(slot);
        let t = taps.get(slot);
        let entries: Vec<Value> = t
            .map(|t| {
                t.styles
                    .iter()
                    .map(|w| {
                        let share = self.labels.as_ref().and_then(|l| l.find(w).ok()).and_then(|e| {
                            let m = self.labels.as_ref()?.mask(&[e]);
                            if self.has_reading() { self.genre.as_ref().ok()?.fraction(&m, self.t) } else { None }
                        });
                        json!({"style": w, "share_now": share.map(r3)})
                    })
                    .collect()
            })
            .unwrap_or_default();
        let k = self.slots().iter().position(|s| s.name == slot);
        let j = ordered(&[("slot", json!(slot)), ("from", json!(if self.store.patch.taps.is_some() { "changed with mhub tap (saved; mhub reset returns to the shader's HUB_GENRE lines)" } else { "the shader's HUB_GENRE lines" })),
            ("gain", json!(t.map(|t| t.gain).unwrap_or(1.0))), ("styles_counted", json!(k.and_then(|k| self.taps_rt.get(k).cloned().flatten()).map(|r| r.n).unwrap_or(0))),
            ("opening_now", if self.has_reading() { k.and_then(|k| self.opening(k, self.t)).map(r3).unwrap_or(Value::Null) } else { Value::Null }), ("entries", json!(entries))]);
        format!("{sentence}\n{j}")
    }

    /// the reading + the taps as JSON (describe's "genre" section, `mhub genre`)
    fn genre_json(&self) -> String {
        let now: Vec<Value> = if self.has_reading() {
            let l = self.labels.as_ref().unwrap();
            self.genre.as_ref().map(|r| r.shares(self.t)).unwrap_or_default().into_iter().take(8).map(|(i, sh)| json!({"style": l.names[i], "share": r3(sh)})).collect()
        } else {
            Vec::new()
        };
        let taps = self.taps();
        let per: Vec<Value> = self
            .slots()
            .iter()
            .enumerate()
            .filter_map(|(k, s)| {
                let t = taps.get(&s.name)?;
                let n = self.taps_rt.get(k).cloned().flatten().map(|r| r.n).unwrap_or(0);
                Some(json!({"slot": s.name, "opening_now": self.opening(k, self.t).map(r3), "styles": n, "entries": t.styles.len(), "gain": t.gain}))
            })
            .collect();
        let reading = if self.has_reading() {
            "known".to_string()
        } else if self.mode != Mode::Pack {
            "none: no analysed song is playing (live / nothing)".into()
        } else if self.labels.is_none() {
            "none: the label list is not loaded".into()
        } else {
            format!("none: {}", self.genre.as_ref().err().cloned().unwrap_or_default())
        };
        ordered(&[
            ("reading", json!(reading)),
            ("side_file", json!(self.genre.as_ref().ok().map(|r| r.path.clone()))),
            ("now", json!(now)),
            ("taps_from", json!(if self.store.patch.taps.is_some() { "changed with mhub tap (saved)" } else { "the shader's HUB_GENRE lines" })),
            ("taps", json!(per)),
            ("untapped_slots", json!(self.slots().iter().filter(|s| !taps.contains_key(&s.name)).map(|s| s.name.clone()).collect::<Vec<_>>())),
            ("warnings", json!(self.tap_warnings)),
            ("how", json!([
                "a slot's genre TAP is a list of styles ('// HUB_GENRE <slot> [gain x] : Rock---Death Metal | Rock---Thrash' lines in the shader, several add up; or mhub tap). Names exactly as in the label list (mhub genre styles <word>); 'Rock---*' = a whole family",
                "the READING: the song's genre side file, the tagger's strongest 12 of 400 styles per second, smoothed over ~3 s; SHARE of a style = its score / the sum of all stored scores (they add up to 1)",
                "OPENING of a slot = the sum of the shares of the styles on its list x gain, at most 1 (even weights; a list that holds everything the music is now opens fully)",
                "trigger slot: each firing's strength x the opening, weaker than 0.05 = held back (not announced, does not fire). level slot with routes: its value above lo x the opening. level slot with a list and no routes: lo + (hi - lo) x opening (with its smoothing). Slot without a list: untouched",
                "no reading (no side file, live mode): every opening = 1; a list-only level slot rests at its rest",
                "genre sources (level 0..1, usable in routes and 'when'): genre.<style> e.g. genre.rock_death_metal = that style's share now, genre.<family> e.g. genre.rock = the whole family's share; all of them: mhub describe --genres",
                "uniform vec4 hub_genre = (reading known 0/1, share of the strongest style now, its index in the label list or -1, 0)"
            ])),
        ])
    }

    fn genre_answer(&self) -> String {
        let taps = self.taps();
        let tap_part = {
            let v: Vec<String> = self
                .slots()
                .iter()
                .enumerate()
                .filter(|(_, s)| taps.contains_key(&s.name))
                .map(|(k, s)| format!("{} {:.2} ({} styles)", s.name, self.opening(k, self.t).unwrap_or(1.0), self.taps_rt.get(k).cloned().flatten().map(|r| r.n).unwrap_or(0)))
                .collect();
            if v.is_empty() { "No slot has a genre tap.".to_string() } else { format!("Taps open: {}.", v.join(", ")) }
        };
        let sentence = if self.has_reading() {
            let l = self.labels.as_ref().unwrap();
            let top: Vec<String> = self.genre.as_ref().map(|r| r.shares(self.t)).unwrap_or_default().into_iter().take(3).map(|(i, sh)| format!("{} {:.0} %", l.names[i], sh * 100.0)).collect();
            format!("The music now reads as {}. {tap_part}", if top.is_empty() { "nothing (the tagger stored no style here)".to_string() } else { top.join(", ") })
        } else {
            let why = if self.mode != Mode::Pack { "no analysed song is playing".to_string() } else if self.labels.is_none() { "the label list is not loaded".into() } else { self.genre.as_ref().err().cloned().unwrap_or_default() };
            format!("No genre reading ({why}): every tap is fully open and a list-only level slot rests. {tap_part}")
        };
        format!("{sentence}\n{}", self.genre_json())
    }

    fn styles_answer(&self, filter: &str) -> String {
        let Some(l) = &self.labels else { return "The genre label list is not loaded, so there are no style names to show.".into() };
        let f = filter.trim().to_lowercase();
        let share = |i: usize| -> Value {
            if !self.has_reading() {
                return Value::Null;
            }
            self.genre.as_ref().ok().and_then(|r| r.fraction(&l.mask(&[genre::Entry::Style(i)]), self.t)).map(r3).unwrap_or(Value::Null)
        };
        if f.is_empty() {
            let fams: Vec<Value> = l.families.iter().map(|(n, s, m)| json!({"family": n, "write": format!("{n}---*"), "source": format!("genre.{s}"), "styles": m.len()})).collect();
            return format!("{} styles in {} families. `mhub genre styles <word>` lists the matching names (e.g. 'metal', 'Electronic'), `mhub genre styles all` every one.\n{}", l.len(), l.families.len(), json!(fams));
        }
        let hits: Vec<Value> = l
            .names
            .iter()
            .enumerate()
            .filter(|(i, n)| f == "all" || n.to_lowercase().contains(&f) || l.slugs[*i].contains(&f.replace(' ', "_")))
            .map(|(i, n)| json!({"style": n, "source": format!("genre.{}", l.slugs[i]), "share_now": share(i)}))
            .collect();
        if hits.is_empty() {
            let dym = l.suggest(filter);
            return format!("No style name contains '{filter}'.{} Families: {}.", if dym.is_empty() { String::new() } else { format!(" Close: {}.", dym.join(" | ")) }, l.families.iter().map(|x| x.0.as_str()).collect::<Vec<_>>().join(", "));
        }
        format!("{} style(s) match '{filter}' (write them exactly like this on a tap list, separated by |):\n{}", hits.len(), serde_json::to_string(&hits).unwrap_or_default())
    }

    fn history(&self) -> String {
        if self.store.history.is_empty() {
            return format!("No changes yet; the patch is {}. {}", if self.store.saved { "as saved" } else { "the shader's shipped one" }, self.patch_line());
        }
        let now = unix_now();
        let mut s: Vec<String> = self
            .store
            .history
            .iter()
            .rev()
            .take(30)
            .map(|(t, c, a)| {
                let ago = now - t;
                let when = if ago < 120.0 { format!("{ago:.0} s ago") } else if ago < 7200.0 { format!("{:.0} min ago", ago / 60.0) } else { format!("{:.1} h ago", ago / 3600.0) };
                format!("{when}: '{c}' -> {a}")
            })
            .collect();
        s.insert(0, format!("Newest first ({} change(s) kept, {} undo step(s) available):", self.store.history.len(), self.store.undo.len()));
        s.join("\n")
    }

    // ---------------------------------------------------------------------------------------- describe
    fn source_json(&self, i: usize) -> String {
        let d = &self.defs[i];
        let known = self.known(i);
        let mut range = json!(d.range);
        if let (Norm::Pitch, Some(s)) = (d.norm, &self.song) {
            if let Some((lo, hi)) = s.pitch_range(d.subject) {
                range = json!(format!("{}..{} in this song", fmt(lo), fmt(hi)));
            }
        }
        let mut kv: Vec<(&str, Value)> = vec![("name", json!(d.name)), ("kind", json!(d.kind.word())), ("unit", json!(d.unit)), ("range", range), ("is", json!(d.sentence)), ("known", json!(known))];
        if known > 0 {
            if d.kind == Kind::Event {
                let next = self.events_in(i, self.t, self.t + 30.0).first().map(|x| x.0 - self.t);
                kv.push(("next_in_s", next.map(r3).unwrap_or(Value::Null)));
                kv.push(("last_strength", self.last_event(i, self.t).map(|x| r3(x.1)).unwrap_or(Value::Null)));
            } else {
                kv.push(("now", self.raw(SrcRef { i, sal: false, g: None }, self.t).map(r3).unwrap_or(Value::Null)));
            }
            kv.push(("salience", r3(self.salience(i, self.t))));
        }
        ordered(&kv)
    }

    pub fn describe(&self) -> String {
        self.describe_full(false)
    }

    /// genres = also list every genre source (400 styles + the families) at the end
    pub fn describe_full(&self, genres: bool) -> String {
        let slots: Vec<String> = self
            .slots()
            .iter()
            .enumerate()
            .map(|(k, s)| {
                let out = self.rt.get(k).map(|r| r.out).unwrap_or([0.0; 4]);
                let now = if s.is_trigger() {
                    json!({"next_in_s": r3(out[0] as f64), "next_strength": r3(out[1] as f64), "since_s": r3(out[2] as f64), "last_strength": r3(out[3] as f64)})
                } else {
                    r3(out[0] as f64)
                };
                let (lo, hi) = s.range();
                ordered(&[("name", json!(s.name)), ("kind", json!(if s.is_trigger() { "trigger" } else { "level" })), ("range", json!(if s.is_trigger() { "fires; strength 0..1".to_string() } else { format!("{}..{}", fmt(lo), fmt(hi)) })),
                    ("is", json!(s.sentence)), ("properties", json!(s.spec())), ("takes", json!(if s.is_trigger() { "event sources (or a level/value/flag with threshold x)" } else { "level / value / flag sources (and events as decaying pulses)" })),
                    ("now", now), ("driven_by", json!(self.slot_sentence(&s.name))), ("genre_tap", json!(self.tap_sentence(&s.name)))])
            })
            .collect();
        let routes: Vec<String> = self
            .store
            .patch
            .routes
            .iter()
            .map(|r| {
                let orphan = !self.slots().iter().any(|s| s.name == r.to);
                let mut kv = vec![("id", json!(r.id)), ("from", json!(r.from)), ("to", json!(r.to)), ("amount", json!(r.amount_word())), ("options", json!(r.options())), ("active", json!(!orphan && self.resolve(&r.from).is_some_and(|s| self.known_ref(s) > 0)))];
                if orphan {
                    kv.push(("note", json!("its slot is not in the current shader: kept, not evaluated")));
                }
                ordered(&kv)
            })
            .collect();
        let mut groups: Vec<(String, Vec<String>)> = Vec::new();
        for (i, d) in self.defs.iter().enumerate() {
            let g = d.subject.to_string();
            match groups.iter_mut().find(|x| x.0 == g) {
                Some(x) => x.1.push(self.source_json(i)),
                None => groups.push((g, vec![self.source_json(i)])),
            }
        }
        let song = ordered(&[("mode", json!(self.mode.word())), ("known", json!(match self.mode { Mode::Pack => 2, Mode::Live => 1, Mode::None => 0 })),
            ("meaning", json!("known: 2 = the song's analysis pack (every source, with look-ahead), 1 = live estimate (beat.*, bar.start, bar.phase, mix.level, kick / snare / hat hits that fire late, without look-ahead), 0 = nothing known (every slot rests)")),
            ("pack", json!(self.song_path)), ("time_s", if self.mode == Mode::Pack { r3(self.t) } else { Value::Null }), ("playing", json!(self.playing))]);
        let shader = match &self.shader {
            Some(s) => ordered(&[("file", json!(s.path)), ("feed", json!(s.feed)),
                ("uniforms", json!("level slot <name> -> uniform float hub_<name> (inside its range); trigger slot <name> -> uniform vec4 hub_<name> = (seconds until the next firing or 10000 when none is announced, its strength 0..1, seconds since the last firing or 10000, its strength); uniform vec4 hub_info = (known 0/1/2, playing 0/1, song time s, patch generation); uniform vec4 hub_genre = (genre reading known 0/1, share of the strongest style now, its index in the label list or -1, 0). Genre taps are already applied to the slot values")),
                ("patch", json!(if self.store.saved { "changed with mhub (saved)" } else { "the shader's shipped patch (its HUB_ROUTE lines), unchanged" })),
                ("warnings", json!(s.warnings.iter().cloned().chain(self.tap_warnings.iter().cloned()).chain(self.feed_err.clone()).collect::<Vec<_>>()))]),
            None => ordered(&[("file", Value::Null), ("note", json!(self.no_shader()))]),
        };
        let top: Vec<(&str, Result<String, Vec<String>>)> = vec![
            ("what", Ok(json!("The music hub: song anchor points (sources) drive the slots the active shader declares, through routes. Change it ONLY with the verbs below; each answers with one sentence of what is now true. Check a change with watch (it reports what a slot did, so you need not see the screen).").to_string())),
            ("verbs", Ok(json!(["mhub describe", "mhub route add <from source> <to slot> [amount -2..2 | auto] [threshold 0..1] [curve 0.25..4] [invert] [decay s] [when <source> above|below <number>]", "mhub route set <id> <amount | auto | threshold x | threshold none | curve x | invert | invert off | decay s | when ... | when none | from <source> | to <slot>>", "mhub route rm <id>", "mhub tap <slot> add <style> [| <style> ...]   (genre tap: the slot opens when the music is these styles)", "mhub tap <slot> rm <style>", "mhub tap <slot> gain <0..10>", "mhub tap <slot> list", "mhub tap <slot> clear", "mhub genre   (the reading now + every tap's opening)", "mhub genre styles [word | all]   (style names for tap lists)", "mhub describe --genres   (also every genre source)", "mhub watch <slot> [seconds, default 10, max 60]", "mhub undo", "mhub history", "mhub reset   (back to the shader's shipped patch: HUB_ROUTE + HUB_GENRE lines)"]).to_string())),
            ("rules", Ok(json!(["a trigger slot takes event sources; a level/value/flag source drives a trigger only with 'threshold x' (it fires each time the source rises through x)",
                "a level slot takes level/value/flag sources through their 0..1 route input, and event sources as a pulse (strength, decaying with 'decay' s, default 0.3)",
                "route input -> invert -> threshold (below = 0, above rescaled to 0..1) -> curve (x^curve) -> x amount; 'when' gates the route (compared in the condition source's own unit)",
                "amount auto = the source's salience at that moment: whichever part stands out takes over",
                "several routes on one slot: the slot's combine rule (trigger default strongest, level default sum; clamped to the slot range)",
                "limits: 24 routes per slot, 256 in all, amounts -2..2 (negative = the source speaks against a LEVEL slot; a trigger slot ignores negative amounts); slot values are always finite and inside their range",
                "a route from a source that is not known right now contributes nothing; any source name + '.salience' is a level source too",
                "GENRE TAPS decide WHETHER a slot is open in the music playing now (routes say how much): see the \"genre\" section"]).to_string())),
            ("shader", Ok(shader)),
            ("song", Ok(song)),
            ("slots", Err(slots)),
            ("routes", Err(routes)),
            ("genre", Ok(self.genre_json())),
            ("salience", Ok(json!(salience_rule()).to_string())),
        ];
        let mut out = String::from("{\n");
        for (k, v) in &top {
            match v {
                Err(a) if !a.is_empty() => {
                    out.push_str(&format!("  \"{k}\": [\n"));
                    for (j, x) in a.iter().enumerate() {
                        out.push_str(&format!("    {}{}\n", x, if j + 1 < a.len() { "," } else { "" }));
                    }
                    out.push_str("  ],\n");
                }
                Err(_) => out.push_str(&format!("  \"{k}\": [],\n")),
                Ok(s) => out.push_str(&format!("  \"{k}\": {s},\n")),
            }
        }
        out.push_str("  \"sources\": {\n");
        for (j, (g, list)) in groups.iter().enumerate() {
            out.push_str(&format!("    \"{g}\": [\n"));
            for (m, x) in list.iter().enumerate() {
                out.push_str(&format!("      {}{}\n", x, if m + 1 < list.len() { "," } else { "" }));
            }
            out.push_str(&format!("    ]{}\n", if j + 1 < groups.len() { "," } else { "" }));
        }
        if !genres {
            out.push_str("  },\n  \"genre_sources\": \"genre.<style> and genre.<family> (level 0..1: their share now) for each of the label list's styles: mhub describe --genres lists them, mhub genre styles <word> finds names\"\n}");
            return out;
        }
        out.push_str("  },\n  \"genre_sources\": [\n");
        let mut items: Vec<String> = Vec::new();
        if let Some(l) = &self.labels {
            for (f, (n, sl, m)) in l.families.iter().enumerate() {
                let now = self.genre_share(GSrc::Family(f), self.t);
                items.push(ordered(&[("name", json!(format!("genre.{sl}"))), ("kind", json!("level")), ("is", json!(format!("share of the whole family {n} ({} styles) now", m.len()))), ("now", now.map(r3).unwrap_or(Value::Null))]));
            }
            for (i, n) in l.names.iter().enumerate() {
                let now = self.genre_share(GSrc::Style(i), self.t);
                items.push(ordered(&[("name", json!(format!("genre.{}", l.slugs[i]))), ("kind", json!("level")), ("is", json!(format!("share of {n} now"))), ("now", now.map(r3).unwrap_or(Value::Null))]));
            }
        }
        for (j, x) in items.iter().enumerate() {
            out.push_str(&format!("    {}{}\n", x, if j + 1 < items.len() { "," } else { "" }));
        }
        out.push_str("  ]\n}");
        out
    }

    // ---------------------------------------------------------------------------------------- watch
    /// a slot's genre tap over the watched frames: (" sentence", JSON)
    fn watch_tap(&self, k: usize, frames: &[&Frame], from: f64) -> (String, Value) {
        let Some(tap) = self.taps_rt.get(k).cloned().flatten() else { return (String::new(), Value::Null) };
        let o: Vec<f64> = frames.iter().map(|f| f.open as f64).filter(|x| x.is_finite()).collect();
        let held = self.rt[k].held_rec.iter().filter(|w| **w >= from).count();
        let trig = self.shader.as_ref().is_some_and(|s| s.slots[k].is_trigger());
        let (mn, mx) = o.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, x| (a.0.min(*x), a.1.max(*x)));
        let mean = if o.is_empty() { f64::NAN } else { o.iter().sum::<f64>() / o.len() as f64 };
        let reading = self.has_reading();
        let mut s = if o.is_empty() {
            String::new()
        } else if !reading {
            " Its genre tap is fully open (no genre reading for this song).".to_string()
        } else if mx - mn < 1e-3 {
            format!(" Its genre tap ({} styles) stayed open {mn:.2}.", tap.n)
        } else {
            format!(" Its genre tap ({} styles) was open {mn:.2}..{mx:.2} (mean {mean:.2}).", tap.n)
        };
        if trig && held > 0 {
            s.push_str(&format!(" The tap held back {held} firing(s) (strength x opening under {}).", genre::MIN_STRENGTH));
        }
        let mut kv: Vec<(&str, Value)> = vec![("styles", json!(tap.n)), ("gain", json!(tap.gain)), ("reading", json!(reading)),
            ("opening", json!({"min": if o.is_empty() { Value::Null } else { r3(mn) }, "max": if o.is_empty() { Value::Null } else { r3(mx) }, "mean": r3(mean)}))];
        if trig {
            kv.push(("held_back", json!(held)));
        }
        (s, serde_json::from_str(&ordered(&kv)).unwrap_or(Value::Null))
    }

    fn watch(&self, slot: &str, secs: f64) -> Reply {
        let Some(sh) = &self.shader else { return err(self.no_shader()) };
        let Some(k) = sh.slots.iter().position(|s| s.name == slot) else { return err(self.unknown_slot(slot)) };
        let s = &sh.slots[k];
        let rt = &self.rt[k];
        let from = self.wall - secs;
        let frames: Vec<&Frame> = rt.frames.iter().filter(|f| f.wall >= from).collect();
        let covered = frames.first().map(|f| self.wall - f.wall).unwrap_or(0.0);
        let changed_ago = self.wall - self.patch_wall;
        let mut notes: Vec<String> = Vec::new();
        if changed_ago < secs {
            notes.push(format!("the patch changed {changed_ago:.1} s ago: only the last {changed_ago:.1} s show the current routes"));
        }
        if covered + 0.5 < secs {
            notes.push(format!("the hub has only {covered:.1} s of history for this slot"));
        }
        match self.mode {
            Mode::None => notes.push("no song is known right now (nothing playing, or no pack and no live beat): every route rests".into()),
            Mode::Live => notes.push("live mode (no pack): only beat.*, bar.start/phase, mix.level and kick/snare/hat hits are known; live hits fire late, without look-ahead".into()),
            Mode::Pack if !self.playing => notes.push("the song is paused: nothing moves".into()),
            _ => {}
        }
        let routes: Vec<&Route> = self.store.patch.routes.iter().filter(|r| r.to == slot).collect();
        if s.is_trigger() {
            let fires: Vec<&FireRec> = rt.fires.iter().filter(|f| f.wall >= from).collect();
            let n = fires.len();
            let (mut mn, mut mx, mut sum) = (f64::INFINITY, 0.0f64, 0.0);
            for f in &fires {
                mn = mn.min(f.strength);
                mx = mx.max(f.strength);
                sum += f.strength;
            }
            let per_route: Vec<Value> = routes
                .iter()
                .map(|r| {
                    let won = fires.iter().filter(|f| f.winner == r.id).count();
                    let took = fires.iter().filter(|f| f.contrib.iter().any(|c| c.0 == r.id)).count();
                    json!({"id": r.id, "from": r.from, "amount": r.amount_word(), "won": won, "took_part": took})
                })
                .collect();
            let span = covered.max(1e-6).min(secs);
            let summary = if n == 0 {
                format!("{slot} did not fire in the last {span:.1} s.{}", if routes.is_empty() { " It has no routes." } else { "" })
            } else {
                let w: Vec<String> = per_route.iter().filter(|p| p["won"].as_u64().unwrap_or(0) > 0).map(|p| format!("{} ({}) won {}", p["from"].as_str().unwrap_or(""), p["id"].as_str().unwrap_or(""), p["won"])).collect();
                format!("{slot} fired {n} times in the last {span:.1} s ({:.2} per s), strength {:.2}..{:.2} (mean {:.2}); {}.", n as f64 / span, mn, mx, sum / n as f64, w.join(", "))
            };
            let (gsum, gjson) = self.watch_tap(k, &frames, from);
            let summary = format!("{summary}{gsum}");
            let o = rt.out;
            ok(ordered(&[("summary", json!(summary)), ("slot", json!(slot)), ("kind", json!("trigger")), ("genre_tap", gjson), ("seconds", json!(secs)), ("notes", json!(notes)), ("firings", json!(n)), ("per_second", r3(n as f64 / span)),
                ("strength", json!({"min": if n > 0 { r3(mn) } else { Value::Null }, "max": r3(mx), "mean": if n > 0 { r3(sum / n as f64) } else { Value::Null }})),
                ("per_route", json!(per_route)), ("now", json!({"next_in_s": r3(o[0] as f64), "next_strength": r3(o[1] as f64), "since_s": r3(o[2] as f64), "last_strength": r3(o[3] as f64)})),
                ("last_firings", json!(fires.iter().rev().take(8).map(|f| json!({"ago_s": r3(self.wall - f.wall), "strength": r3(f.strength), "by": f.winner})).collect::<Vec<_>>()))]))
        } else {
            let n = frames.len();
            let (mut mn, mut mx, mut sum) = (f64::INFINITY, f64::NEG_INFINITY, 0.0);
            for f in &frames {
                let v = f.v[0] as f64;
                mn = mn.min(v);
                mx = mx.max(v);
                sum += v;
            }
            let per_route: Vec<Value> = routes
                .iter()
                .map(|r| {
                    let vals: Vec<f64> = frames.iter().filter_map(|f| f.contrib.iter().find(|c| &*c.0 == r.id.as_str()).map(|c| c.1 as f64)).collect();
                    let m = if vals.is_empty() { 0.0 } else { vals.iter().sum::<f64>() / vals.len() as f64 };
                    let x = vals.iter().cloned().fold(0.0, f64::max);
                    json!({"id": r.id, "from": r.from, "amount": r.amount_word(), "mean": r3(m), "max": r3(x), "frames_active": vals.len()})
                })
                .collect();
            let summary = if n == 0 {
                format!("{slot} has no history yet.")
            } else {
                let parts: Vec<String> = per_route.iter().map(|p| format!("{} ({}) gave mean {} max {}", p["from"].as_str().unwrap_or(""), p["id"].as_str().unwrap_or(""), p["mean"], p["max"])).collect();
                let moved = if mx - mn < 1e-3 { "stayed at".to_string() } else { "moved between".to_string() };
                if moved == "stayed at" {
                    format!("{slot} stayed at {:.3} over the last {:.1} s{}{}.", mn, covered, if parts.is_empty() { " (no routes)".to_string() } else { "; ".to_string() }, parts.join(", "))
                } else {
                    format!("{slot} moved between {:.3} and {:.3} (mean {:.3}) over the last {:.1} s{}{}.", mn, mx, sum / n as f64, covered, if parts.is_empty() { " (no routes)".to_string() } else { "; ".to_string() }, parts.join(", "))
                }
            };
            let (gsum, gjson) = self.watch_tap(k, &frames, from);
            let summary = format!("{summary}{gsum}");
            ok(ordered(&[("summary", json!(summary)), ("slot", json!(slot)), ("kind", json!("level")), ("genre_tap", gjson), ("seconds", json!(secs)), ("notes", json!(notes)), ("range", json!(s.spec())),
                ("min", if n > 0 { r3(mn) } else { Value::Null }), ("max", if n > 0 { r3(mx) } else { Value::Null }), ("mean", if n > 0 { r3(sum / n as f64) } else { Value::Null }),
                ("now", r3(rt.out[0] as f64)), ("per_route", json!(per_route)),
                ("per_route_means", json!("each route's contribution (after shape, amount, when) before the slot's combine rule and range mapping"))]))
        }
    }
}

use crate::sources::Norm;
