//! Port of the parts of shader-backdrop/nowplaying.py that shader-go-signal uses: what is playing and where we
//! are in it, via MPRIS (`playerctl`), with the whole-second step anchoring for coarse players (LibreWolf).
//! GOTCHA kept from the original: `{{position}}` in a --format string is MICROSECONDS.

use std::io::Read;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const POLL_PERIOD_S: f64 = 1.0;
pub const SEEK_TOL_S: f64 = 1.5;
pub const ANCHOR_TOL_S: f64 = 0.1;
pub const COARSE_EPS: f64 = 0.002;
pub const EDGE_WINDOW_S: f64 = 1.3;
pub const ANCHOR_BACKOFF_MAX_S: f64 = 30.0;
pub const ACCEPT: [&str; 6] = ["firefox", "librewolf", "vlc", "mpv", "chromium", "chrome"];
const FMT: &str = "{{playerName}}\t{{status}}\t{{position}}\t{{mpris:length}}\t{{xesam:url}}\t{{xesam:artist}}\t{{xesam:title}}\t{{xesam:album}}";

/// time.monotonic() (seconds; only differences are used)
pub fn monotonic() -> f64 {
    static BASE: OnceLock<Instant> = OnceLock::new();
    let b = *BASE.get_or_init(Instant::now);
    1000.0 + b.elapsed().as_secs_f64()
}

/// time.time()
pub fn wall() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64()
}

/// One player observation (the dict _parse() returns).
#[derive(Clone, Debug, PartialEq)]
pub struct Obs {
    pub player: String,
    pub status: String,
    pub key: Option<String>,
    pub position: f64,
    pub duration_s: Option<f64>,
    pub title: Option<String>,
    pub artist: Option<String>,
    pub album: Option<String>,
}

fn is_id_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c == b'-'
}

/// identity_key(): the most stable key available for this source
pub fn identity_key(url: &str, artist: &str, title: &str, length_us: &str) -> Option<String> {
    // re.search(r"[?&]v=([A-Za-z0-9_-]{6,})", url)
    let b = url.as_bytes();
    for i in 0..b.len() {
        if (b[i] == b'?' || b[i] == b'&') && b[i + 1..].starts_with(b"v=") {
            let st = i + 3;
            let mut e = st;
            while e < b.len() && is_id_char(b[e]) {
                e += 1;
            }
            if e - st >= 6 {
                return Some(format!("yt:{}", &url[st..e]));
            }
        }
    }
    if let Some(rest) = url.strip_prefix("file://") {
        return Some(format!("file:{rest}"));
    }
    if !title.is_empty() {
        return Some(format!("meta:{artist}|{title}|{length_us}"));
    }
    None
}

/// _parse(): one tab-split metadata line -> Obs, or None if unusable
pub fn parse(fields: &[&str]) -> Option<Obs> {
    if fields.len() < 7 {
        return None;
    }
    let mut f: Vec<&str> = fields.to_vec();
    while f.len() < 8 {
        f.push("");
    }
    let (player, status, pos, length, url, artist, title, album) = (f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
    let position = crate::pyjson::py_float_from_str(pos).map(|p| p / 1e6).unwrap_or(0.0);
    let length_us = if !length.is_empty() && length.chars().all(|c| c.is_ascii_digit()) { length } else { "" };
    let duration_s = if length_us.is_empty() {
        None
    } else {
        // int(length_us) / 1e6 (an int beyond u64 would be a float in Python; not seen)
        Some(length_us.parse::<u128>().map(|v| v as f64).unwrap_or(f64::INFINITY) / 1e6)
    };
    let nz = |s: &str| if s.is_empty() { None } else { Some(s.to_string()) };
    Some(Obs {
        player: player.to_string(),
        status: status.to_string(),
        key: identity_key(url, artist, title, length_us),
        position,
        duration_s,
        title: nz(title),
        artist: nz(artist),
        album: nz(album),
    })
}

/// str.splitlines()
pub fn splitlines(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut st = 0;
    let mut it = s.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        let brk = matches!(c, '\n' | '\r' | '\u{0b}' | '\u{0c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}');
        if brk {
            out.push(&s[st..i]);
            let mut next = i + c.len_utf8();
            if c == '\r' {
                if let Some(&(j, '\n')) = it.peek() {
                    it.next();
                    next = j + 1;
                }
            }
            st = next;
        }
    }
    if st < s.len() {
        out.push(&s[st..]);
    }
    out
}

/// subprocess.run(argv, capture_output=True, text=True, timeout=t): (returncode, stdout), None on OSError / timeout
fn run_capture(argv: &[&str], timeout: f64) -> Option<(i32, String)> {
    let mut child = Command::new(argv[0])
        .args(&argv[1..])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let mut out = child.stdout.take().unwrap();
    let deadline = Instant::now() + Duration::from_secs_f64(timeout);
    let fd = std::os::fd::AsRawFd::as_raw_fd(&out);
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        let mut pfd = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
        let ms = left.as_millis().clamp(1, i32::MAX as u128) as i32;
        let r = unsafe { libc::poll(&mut pfd, 1, ms) };
        if r < 0 {
            if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        if r == 0 {
            continue; // re-check the deadline
        }
        match out.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    // stdout closed: the child is (about to be) done; Python's communicate() waits the rest of the timeout
    loop {
        match child.try_wait() {
            Ok(Some(st)) => {
                let text = String::from_utf8_lossy(&buf).replace("\r\n", "\n").replace('\r', "\n");
                return Some((st.code().unwrap_or(-1), text));
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(_) => return None,
        }
    }
}

/// _query(): the first ACCEPTed player that is actually Playing, or None
pub fn query() -> Option<Obs> {
    let (_, out) = run_capture(&["playerctl", "-a", "metadata", "--format", FMT], 2.0)?;
    for line in splitlines(&out) {
        let fields: Vec<&str> = line.split('\t').collect();
        let obs = match parse(&fields) {
            Some(o) => o,
            None => continue,
        };
        if obs.status != "Playing" {
            continue;
        }
        let pl = obs.player.to_lowercase();
        if !ACCEPT.iter().any(|a| pl.contains(a)) {
            continue;
        }
        if obs.key.as_deref().map(|k| !k.is_empty()).unwrap_or(false) {
            return Some(obs);
        }
    }
    None
}

/// query_player(): same fields for one named player and ANY status; None if the player is gone
pub fn query_player(player: &str) -> Option<Obs> {
    let (rc, out) = run_capture(&["playerctl", "-p", player, "metadata", "--format", FMT], 2.0)?;
    if rc != 0 {
        return None;
    }
    let lines = splitlines(&out);
    let first = lines.first()?;
    let fields: Vec<&str> = first.split('\t').collect();
    parse(&fields)
}

/// is_coarse(): a whole-second reading (LibreWolf), as opposed to a precise one
pub fn is_coarse(position: f64) -> bool {
    let f = py_mod1(position);
    f < COARSE_EPS || f > 1.0 - COARSE_EPS
}

/// Python's x % 1.0 (result has the divisor's sign)
fn py_mod1(x: f64) -> f64 {
    let m = x % 1.0;
    if m != 0.0 && m < 0.0 {
        m + 1.0
    } else if m == 0.0 {
        0.0
    } else {
        m
    }
}

fn pyround(x: f64) -> f64 {
    x.round_ties_even()
}

/// find_song_zero(): monotonic time of song position 0 for a whole-second player, from the step to the next second
pub fn find_song_zero(player: &str, key: &Option<String>, window: f64, stop: Option<&AtomicBool>) -> Option<f64> {
    let mut prev: Option<(f64, f64)> = None;
    let end = monotonic() + window;
    while monotonic() < end {
        if let Some(s) = stop {
            if s.load(Ordering::SeqCst) {
                return None;
            }
        }
        let a = monotonic();
        let obs = query_player(player);
        let b = monotonic();
        let t = 0.5 * (a + b);
        let obs = match obs {
            Some(o) if &o.key == key && o.status == "Playing" => o,
            _ => return None,
        };
        let pos = obs.position;
        if let Some((ppos, pt)) = prev {
            if pyround(pos) != pyround(ppos) {
                if 0.5 < pos - ppos && pos - ppos < 1.5 {
                    return Some(0.5 * (pt + t) - pyround(pos));
                }
                return None; // a seek, not a tick
            }
        }
        prev = Some((pos, t));
    }
    None
}

#[derive(Default, Debug)]
pub struct State {
    pub state: Option<Obs>,
    pub at: f64,
    pub zero: Option<f64>,
    pub paused_at: Option<f64>,
    pub paused_pos: Option<f64>,
    pub events: Vec<(String, Option<String>)>,
}

impl State {
    /// _position_at(now) (the caller holds the lock; state must be Some)
    pub fn position_at(&self, now: f64) -> f64 {
        let st = self.state.as_ref().unwrap();
        let mut pos = match self.zero {
            Some(z) => now - z,
            None => st.position + (now - self.at),
        };
        if let Some(d) = st.duration_s {
            if d != 0.0 {
                pos = if d < pos { d } else { pos }; // min(pos, d)
            }
        }
        pos
    }

    /// _tick(obs, now)
    pub fn tick(&mut self, obs: Option<Obs>, now: f64) {
        let prev = self.state.clone();
        if let (Some(o), Some(p)) = (&obs, &prev) {
            if o.status == "Paused" && p.key == o.key {
                if self.paused_at.is_none() {
                    self.paused_at = Some(now);
                    self.paused_pos = Some(self.position_at(now));
                }
                self.state = obs;
                return;
            }
        }
        let o = match obs {
            Some(o) if o.status != "Stopped" => o,
            _ => {
                if let Some(p) = &prev {
                    self.events.push(("end".into(), p.key.clone()));
                }
                self.state = None;
                self.at = now;
                self.zero = None;
                self.paused_at = None;
                self.paused_pos = None;
                return;
            }
        };
        let resumed = self.paused_at.is_some();
        if resumed {
            if let Some(z) = self.zero {
                self.zero = Some(z + (now - self.paused_at.unwrap()));
            }
            self.paused_at = None;
            self.paused_pos = None;
        }
        match &prev {
            None => {
                self.events.push(("start".into(), o.key.clone()));
                self.zero = None;
            }
            Some(p) if p.key != o.key => {
                self.events.push(("end".into(), p.key.clone()));
                self.events.push(("start".into(), o.key.clone()));
                self.zero = None;
            }
            Some(p) if !resumed => {
                if let Some(z) = self.zero {
                    let expected = now - z;
                    let lag = expected - o.position;
                    let hi = if is_coarse(o.position) { 1.0 } else { 0.0 };
                    if !(-ANCHOR_TOL_S <= lag && lag <= hi + ANCHOR_TOL_S) {
                        if lag.abs() > SEEK_TOL_S {
                            self.events.push(("seek".into(), o.key.clone()));
                        }
                        self.zero = None;
                    }
                } else {
                    let expected = p.position + (now - self.at);
                    if (o.position - expected).abs() > SEEK_TOL_S {
                        self.events.push(("seek".into(), o.key.clone()));
                    }
                }
            }
            _ => {}
        }
        if self.zero.is_none() && !is_coarse(o.position) {
            self.zero = Some(now - o.position);
        }
        self.state = Some(o);
        self.at = now;
    }
}

#[derive(Default)]
struct Anchor {
    key: Option<Option<String>>,
    fails: i32,
    next: f64,
}

/// NowPlaying: polls MPRIS on its own thread; current track + a position exact between polls.
pub struct NowPlaying {
    pub poll_period: f64,
    pub st: Mutex<State>,
    stop: AtomicBool,
    anchor: Mutex<Anchor>,
}

impl NowPlaying {
    pub fn new(poll_period: f64) -> Arc<NowPlaying> {
        Arc::new(NowPlaying { poll_period, st: Mutex::new(State::default()), stop: AtomicBool::new(false), anchor: Mutex::new(Anchor::default()) })
    }

    pub fn start(self: &Arc<Self>) -> Arc<Self> {
        let me = Arc::clone(self);
        std::thread::Builder::new().name("nowplaying".into()).spawn(move || me.run_loop()).expect("thread");
        Arc::clone(self)
    }

    #[allow(dead_code)]
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
    }

    fn run_loop(&self) {
        while !self.stop.load(Ordering::SeqCst) {
            // Never take the caller down over a media-player query (Python: except Exception: pass)
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let a = monotonic();
                let mut obs = query();
                if obs.is_none() {
                    obs = self.query_tracked();
                }
                self.st.lock().unwrap().tick(obs.clone(), 0.5 * (a + monotonic()));
                self.anchor_if_needed(&obs);
            }));
            // self._stop.wait(poll_period)
            let end = Instant::now() + Duration::from_secs_f64(self.poll_period);
            while !self.stop.load(Ordering::SeqCst) {
                let left = end.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break;
                }
                std::thread::sleep(left.min(Duration::from_millis(50)));
            }
        }
    }

    fn query_tracked(&self) -> Option<Obs> {
        let cur = self.st.lock().unwrap().state.clone()?;
        query_player(&cur.player)
    }

    fn anchor_if_needed(&self, obs: &Option<Obs>) {
        let obs = match obs {
            Some(o) if o.status == "Playing" => o,
            _ => return,
        };
        {
            let st = self.st.lock().unwrap();
            if st.zero.is_some() || st.state.as_ref().map(|s| s.key != obs.key).unwrap_or(true) {
                return;
            }
        }
        let now = monotonic();
        let mut an = self.anchor.lock().unwrap();
        if an.key.as_ref() != Some(&obs.key) {
            an.key = Some(obs.key.clone());
            an.fails = 0;
            an.next = 0.0;
        }
        if now < an.next {
            return;
        }
        let zero = find_song_zero(&obs.player, &obs.key, EDGE_WINDOW_S, Some(&self.stop));
        match zero {
            None => {
                an.fails += 1;
                an.next = monotonic() + ANCHOR_BACKOFF_MAX_S.min(2f64.powi(an.fails));
            }
            Some(z) => {
                an.fails = 0;
                an.next = 0.0;
                let mut st = self.st.lock().unwrap();
                if st.state.as_ref().map(|s| s.key == obs.key).unwrap_or(false) {
                    st.zero = Some(z);
                }
            }
        }
    }
}

/// What GoSignal needs from NowPlaying (a stub implements it in the selftest / replay).
pub trait NowPlayingApi {
    fn drain_events(&self) -> Vec<(String, Option<String>)>;
    /// (track, position) at now, or None
    fn current(&self) -> Option<(Obs, f64)>;
    fn anchored(&self) -> bool;
}

impl NowPlayingApi for NowPlaying {
    fn drain_events(&self) -> Vec<(String, Option<String>)> {
        std::mem::take(&mut self.st.lock().unwrap().events)
    }
    fn current(&self) -> Option<(Obs, f64)> {
        let st = self.st.lock().unwrap();
        let s = st.state.clone()?;
        if let Some(p) = st.paused_pos {
            return Some((s, p));
        }
        let pos = st.position_at(monotonic());
        Some((s, pos))
    }
    fn anchored(&self) -> bool {
        self.st.lock().unwrap().zero.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn keys() {
        assert_eq!(identity_key("https://music.youtube.com/watch?v=zDicQfEaSWw&list=LR", "", "", "").as_deref(), Some("yt:zDicQfEaSWw"));
        assert_eq!(identity_key("file:///music/a.flac", "", "", "").as_deref(), Some("file:/music/a.flac"));
        assert_eq!(identity_key("", "Artist", "Title", "101000000").as_deref(), Some("meta:Artist|Title|101000000"));
        assert_eq!(identity_key("", "", "", ""), None);
        assert_eq!(identity_key("x?v=abc&v=abcdefg", "", "", "").as_deref(), Some("yt:abcdefg"));
        assert_eq!(splitlines("a\r\nb\rc\n"), vec!["a", "b", "c"]);
        assert!(is_coarse(-3.0) && is_coarse(12.0005) && !is_coarse(12.5));
    }
}
