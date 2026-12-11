//! Live accents: the drum-row rule on the music as it plays (rhythm.LiveAccents). The shared hit list + `recent` are
//! host-independent; the source is per host: the phone's JDSP bands.bin (crates/orrery-brain rhythm.rs) or the
//! desktop renderer's /dev/shm/shader_bands `onset` field (`spawn_shm_reader` here).
use crate::rhythm::{BASE_S, GAP_S, THR};
use crate::{tclock, Log};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub const LIVE_HIST_S: f64 = 30.0;

pub struct LiveShared {
    /// (heard monotonic s, rise)
    pub hits: Vec<(f64, f64)>,
    pub alive_at: f64,
}

pub struct LiveAccents {
    pub shared: Arc<Mutex<LiveShared>>,
    pub stopped: Arc<AtomicBool>,
}

impl LiveAccents {
    /// no reader thread (the harness fills `shared`; a host starts its own reader on it).
    pub fn idle() -> LiveAccents {
        LiveAccents { shared: Arc::new(Mutex::new(LiveShared { hits: vec![], alive_at: 0.0 })), stopped: Arc::new(AtomicBool::new(false)) }
    }

    /// hits of the last `span` s as (seconds before now, rise); empty when the writer is stale (> 0.5 s).
    pub fn recent(&self, now: f64, span: f64) -> Vec<(f64, f64)> {
        let g = self.shared.lock().unwrap();
        if now - g.alive_at > 0.5 {
            return vec![];
        }
        g.hits.iter().filter(|(t, _)| 0.0 <= now - t && now - t <= span).map(|(t, w)| (now - t, *w)).collect()
    }

    /// LiveAccents.stop(): the reader thread ends at its next poll.
    pub fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
    }
}

/// the desktop rule state (rhythm.LiveAccents.feed): one shared-bands frame at a time.
pub struct ShmRule {
    base: Option<f64>,
    last: f64,
    ts_prev: Option<f64>,
    pub delay: f64,
}

impl ShmRule {
    pub fn new(delay: f64) -> ShmRule {
        ShmRule { base: None, last: -9.0, ts_prev: None, delay }
    }

    /// one frame (writer timestamp ts, monotonic; lvl = its onset); `now` = the reader's monotonic clock.
    pub fn feed(&mut self, sh: &Mutex<LiveShared>, ts: f64, lvl: f64, now: f64) {
        let dt = match self.ts_prev { None => 1.0 / 60.0, Some(p) => (ts - p).max(1e-3).min(0.25) };
        self.ts_prev = Some(ts);
        let a = (-dt / BASE_S).exp();
        let b = match self.base { None => lvl, Some(x) => a * x + (1.0 - a) * lvl };
        self.base = Some(b);
        let ex = lvl - b;
        let t = ts + self.delay;
        let mut g = sh.lock().unwrap();
        if ex > THR && t - self.last > GAP_S {
            self.last = t;
            g.hits.push((t, ex));
        } else if let Some(h) = g.hits.last_mut() {
            if t - h.0 < 4.0 / 60.0 {
                h.1 = h.1.max(ex);
            }
        }
        while !g.hits.is_empty() && now - g.hits[0].0 > LIVE_HIST_S {
            g.hits.remove(0);
        }
        g.alive_at = now;
    }
}

fn expanduser(p: &str) -> String {
    let home = std::env::var("HOME").unwrap_or_default();
    if p == "~" { home } else if let Some(r) = p.strip_prefix("~/") { format!("{home}/{r}") } else { p.to_string() }
}

/// the TOML string / number value of `key` in table `[table]` (the few config.toml keys audio_delay_s reads).
fn toml_get(text: &str, table: &str, key: &str) -> Option<String> {
    let mut cur = String::new();
    for line in text.lines() {
        let l = line.trim();
        if l.starts_with('[') {
            cur = l.trim_matches(|c| c == '[' || c == ']').trim().to_string();
            continue;
        }
        if cur != table || l.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = l.split_once('=') {
            if k.trim() != key {
                continue;
            }
            let v = v.trim();
            if let Some(r) = v.strip_prefix('"') {
                return r.split('"').next().map(|s| s.to_string());
            }
            if let Some(r) = v.strip_prefix('\'') {
                return r.split('\'').next().map(|s| s.to_string());
            }
            return Some(v.split('#').next().unwrap_or("").trim().to_string());
        }
    }
    None
}

/// rhythm.audio_delay_s: the renderer's A/V delay (config.toml [audio] delay_file / delay_ms), 0 when unknown.
pub fn audio_delay_s(config_path: &str) -> f64 {
    let text = match std::fs::read_to_string(config_path) { Ok(t) => t, Err(_) => return 0.0 };
    let file = expanduser(&toml_get(&text, "audio", "delay_file").unwrap_or_default());
    let key = toml_get(&text, "audio", "delay_file_key").unwrap_or_else(|| "VIDEO_DELAY_MS".into());
    if !file.is_empty() {
        if let Ok(f) = std::fs::read_to_string(&file) {
            for line in f.lines() {
                if let Some(v) = line.strip_prefix(&format!("{key}=")) {
                    if let Ok(x) = v.trim().parse::<f64>() {
                        return (x / 1000.0).max(0.0);
                    }
                    break;
                }
            }
        }
    }
    match toml_get(&text, "audio", "delay_ms") {
        None => 0.0,
        Some(v) => v.parse::<f64>().map(|x| (x / 1000.0).max(0.0)).unwrap_or(0.0),
    }
}

const NB: usize = 120;
/// struct "<dII120f11f": ts, gen, n_bands, bands, 11 meta floats; `onset` = the last meta float (index 3 + 120 + 10)
pub const SHM_SIZE: usize = 8 + 4 + 4 + 4 * NB + 4 * 11;
const ONSET_OFF: usize = 16 + 4 * NB + 4 * 10;

/// the desktop reader thread (rhythm.LiveAccents._run): polls the renderer's shared bands at 240 Hz, one rule sample
/// per new even generation from a fresh (< 0.5 s) writer.
pub fn spawn_shm_reader(live: &LiveAccents, path: String, config_path: String, log: Log) {
    let (sh, stop) = (live.shared.clone(), live.stopped.clone());
    let delay0 = audio_delay_s(&config_path);
    std::thread::Builder::new().name("pilot-live-accents".into()).spawn(move || {
        let mut rule = ShmRule::new(delay0);
        let (mut map, mut gen_prev, mut said, mut t_dly): (Option<crate::live::Map>, Option<u32>, bool, f64) = (None, None, false, 0.0);
        while !stop.load(Ordering::SeqCst) {
            let r: Result<(), String> = (|| {
                if map.is_none() {
                    map = Some(Map::open(&path, SHM_SIZE)?);
                }
                let now = tclock::mono();
                if now - t_dly > 1.0 {
                    rule.delay = audio_delay_s(&config_path);
                    t_dly = now;
                }
                let raw = map.as_ref().unwrap().copy();
                let u = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
                let mut tb = [0u8; 8];
                tb.copy_from_slice(&raw[0..8]);
                let ts = f64::from_le_bytes(tb);
                let (gen, n) = (u(8), u(12));
                if n as usize != NB {
                    return Err(format!("ValueError('shader_bands n_bands {n}')"));
                }
                if gen % 2 == 0 && Some(gen) != gen_prev {
                    gen_prev = Some(gen);
                    if now - ts < 0.5 {
                        let o = ONSET_OFF;
                        let lvl = f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]) as f64;
                        rule.feed(&sh, ts, lvl, now);
                    }
                }
                if !said {
                    log(&format!("pilot: live accents reading {path} (A/V delay {:.0} ms)", rule.delay * 1000.0));
                    said = true;
                }
                Ok(())
            })();
            match r {
                Ok(()) => std::thread::sleep(std::time::Duration::from_secs_f64(1.0 / 240.0)),
                Err(e) => {
                    if !said {
                        log(&format!("pilot: live accents unavailable: {e}"));
                        said = true;
                    }
                    map = None;
                    std::thread::sleep(std::time::Duration::from_secs(1));
                }
            }
        }
    }).ok();
}

/// a read-only shared map of the first `len` bytes of a file.
pub struct Map {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for Map {}

impl Map {
    pub fn open(path: &str, len: usize) -> Result<Map, String> {
        use std::os::unix::io::AsRawFd;
        let f = std::fs::File::open(path).map_err(|e| py_oserr(&e, path))?;
        let flen = f.metadata().map(|m| m.len() as usize).unwrap_or(0);
        if flen < len {
            return Err("ValueError('mmap length is greater than file size')".into());
        }
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, f.as_raw_fd(), 0) };
        if p == libc::MAP_FAILED {
            return Err(format!("OSError({:?})", std::io::Error::last_os_error().to_string()));
        }
        Ok(Map { ptr: p as *mut u8, len })
    }

    pub fn copy(&self) -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len).to_vec() }
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.ptr as *mut libc::c_void, self.len) };
    }
}

/// Python's repr of an OSError from open() (FileNotFoundError(2, 'No such file or directory'), ...).
pub fn py_oserr(e: &std::io::Error, _path: &str) -> String {
    let code = e.raw_os_error().unwrap_or(0);
    let cls = match e.kind() {
        std::io::ErrorKind::NotFound => "FileNotFoundError",
        std::io::ErrorKind::PermissionDenied => "PermissionError",
        _ => "OSError",
    };
    let msg = unsafe { std::ffi::CStr::from_ptr(libc::strerror(code)) }.to_string_lossy().into_owned();
    format!("{cls}({code}, '{msg}')")
}
