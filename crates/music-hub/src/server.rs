//! The hub's own thread inside the host process: answers `mhub` on a Unix stream socket and, once a second, finds
//! the active hub shader.
//!
//! WHICH SHADER IS ACTIVE (decided 2026-11-25): ShaderEditor does not publish the wallpaper's file name, but every
//! SIM FEED shader that is drawn writes `~/.shader/feeds/<feed>.in.bin` every frame (magic "RBI1", visible flag at
//! byte 12, CLOCK_MONOTONIC heartbeat at byte 16). So: a feed whose return file is visible and fresh (< 2 s) is on
//! screen; its shader = the newest `~/shaders/*.glsl` with `#define FEED <that name>` AND at least one HUB_SLOT line.
//! Feed names must therefore be unique among hub shaders (use the file name). A feed of another brain (ringbox,
//! orrery) has no HUB_SLOT shader and is never touched. Test aid: a path in `~/.shader/hub/pinned_shader` is used
//! while no hub shader is visible.
//!
//! Protocol: the client sends its words joined by 0x1f, then "\n"; the answer is "0\n<text>" (done) or
//! "1\n<text>" (refused, nothing changed).
use crate::hub::Hub;
use crate::slots::{self, ShaderInfo};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::os::unix::net::UnixListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub fn mono_s() -> f64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 / 1e9
}

pub fn default_sock() -> String {
    if let Ok(s) = std::env::var("MHUB_SOCK") {
        return s;
    }
    if let Ok(p) = std::env::var("PREFIX") {
        if std::path::Path::new(&format!("{p}/tmp")).is_dir() {
            return format!("{p}/tmp/music-hub.sock");
        }
    }
    if cfg!(target_os = "android") {
        return "/data/data/com.termux/files/usr/tmp/music-hub.sock".into();
    }
    format!("{}/music-hub.sock", std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".into()))
}

#[derive(Default)]
pub struct Scanner {
    /// path -> (mtime ns, size, feed name, has HUB_SLOT lines)
    cache: HashMap<String, (i128, u64, Option<String>, bool)>,
    listed: Vec<String>,
    next_list: f64,
}

fn mtime_ns(m: &std::fs::Metadata) -> i128 {
    use std::os::unix::fs::MetadataExt;
    m.mtime() as i128 * 1_000_000_000 + m.mtime_nsec() as i128
}

impl Scanner {
    /// the feeds on screen now (visible flag + heartbeat younger than 2 s)
    pub fn visible_feeds(feeds_dir: &str, now: f64) -> Vec<String> {
        let mut out = Vec::new();
        let Ok(rd) = std::fs::read_dir(feeds_dir) else { return out };
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let Some(feed) = name.strip_suffix(".in.bin") else { continue };
            let mut b = [0u8; 24];
            let ok = std::fs::File::open(e.path()).and_then(|mut f| f.read_exact(&mut b)).is_ok();
            if !ok || &b[0..4] != b"RBI1" {
                continue;
            }
            let visible = u32::from_le_bytes(b[12..16].try_into().unwrap()) == 1;
            let beat = f64::from_le_bytes(b[16..24].try_into().unwrap());
            if visible && (now - beat).abs() < 2.0 {
                out.push(feed.to_string());
            }
        }
        out
    }

    /// the active hub shader, or None
    pub fn active(&mut self, shaders_dir: &str, feeds_dir: &str, pin_file: &str, now: f64) -> Option<ShaderInfo> {
        let feeds = Self::visible_feeds(feeds_dir, now);
        if !feeds.is_empty() {
            if now >= self.next_list {
                self.next_list = now + 2.0;
                self.listed = std::fs::read_dir(shaders_dir).map(|rd| rd.flatten().map(|e| e.path().to_string_lossy().into_owned()).filter(|p| p.ends_with(".glsl")).collect()).unwrap_or_default();
                let keep: std::collections::HashSet<&String> = self.listed.iter().collect();
                self.cache.retain(|k, _| keep.contains(k));
            }
            let mut best: Option<(i128, String)> = None;
            for p in self.listed.clone() {
                let Ok(m) = std::fs::metadata(&p) else { continue };
                let (mt, sz) = (mtime_ns(&m), m.len());
                let fresh = self.cache.get(&p).is_some_and(|c| c.0 == mt && c.1 == sz);
                if !fresh {
                    let src = std::fs::read_to_string(&p).unwrap_or_default();
                    let has = src.contains("HUB_SLOT");
                    self.cache.insert(p.clone(), (mt, sz, slots::feed_name(&src), has));
                }
                let c = &self.cache[&p];
                if c.3 && c.2.as_ref().is_some_and(|f| feeds.contains(f)) && best.as_ref().is_none_or(|b| mt > b.0) {
                    best = Some((mt, p.clone()));
                }
            }
            if let Some((_, p)) = best {
                let src = std::fs::read_to_string(&p).ok()?;
                let info = slots::parse(&p, &src);
                if !info.slots.is_empty() {
                    return Some(info);
                }
            }
        }
        // test aid
        let pinned = std::fs::read_to_string(pin_file).ok()?;
        let p = pinned.trim();
        let src = std::fs::read_to_string(p).ok()?;
        let info = slots::parse(p, &src);
        (info.feed.is_some() && !info.slots.is_empty()).then_some(info)
    }
}

/// Runs until `stop` is set: serves `mhub`, refreshes the active shader every second.
pub fn spawn(hub: Arc<Mutex<Hub>>, sock_path: String, stop: Arc<AtomicBool>) -> std::io::Result<std::thread::JoinHandle<()>> {
    let _ = std::fs::remove_file(&sock_path);
    let l = UnixListener::bind(&sock_path)?;
    l.set_nonblocking(true)?;
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600));
    }
    std::thread::Builder::new().name("music-hub".into()).spawn(move || {
        let (shaders_dir, feeds_dir, state_dir) = {
            let h = hub.lock().unwrap();
            (h.cfg.shaders_dir.clone(), h.cfg.feeds_dir.clone(), h.cfg.state_dir.clone())
        };
        let pin = format!("{state_dir}/pinned_shader");
        let mut scan = Scanner::default();
        let mut next_scan = Instant::now();
        while !stop.load(Ordering::Relaxed) {
            if Instant::now() >= next_scan {
                next_scan = Instant::now() + Duration::from_secs(1);
                let info = scan.active(&shaders_dir, &feeds_dir, &pin, mono_s());
                hub.lock().unwrap().set_shader(info);
            }
            match l.accept() {
                Ok((mut s, _)) => {
                    let _ = s.set_nonblocking(false);
                    let _ = s.set_read_timeout(Some(Duration::from_secs(3)));
                    let _ = s.set_write_timeout(Some(Duration::from_secs(3)));
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 4096];
                    while !buf.contains(&b'\n') && buf.len() < 65536 {
                        match s.read(&mut chunk) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => buf.extend_from_slice(&chunk[..n]),
                        }
                    }
                    let line = String::from_utf8_lossy(&buf).trim_end_matches('\n').to_string();
                    let args: Vec<String> = if line.is_empty() { Vec::new() } else { line.split('\u{1f}').map(str::to_string).collect() };
                    let r = hub.lock().unwrap().command(&args);
                    let _ = s.write_all(format!("{}\n{}\n", if r.ok { 0 } else { 1 }, r.text).as_bytes());
                }
                Err(_) => std::thread::sleep(Duration::from_millis(40)),
            }
        }
        let _ = std::fs::remove_file(&sock_path);
    })
}
