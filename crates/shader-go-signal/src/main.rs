//! shader-go-signal -- Rust port of ~/bin/shader-go-signal (Python original: reference/comrade/shader-go-signal).
//!
//! Desktop "go" signal for the phone's ShaderEditor: tells it when the song playing on comrade is HEARD (Oppo
//! delay + phone clock offset), written to the phone's ~/.shader/shader_go.txt over a persistent SSH shell.
//! Payload (one line): `go <heard_start_phone_ms> <duration_s> <key>` | `pause <phone_ms> <pos_s> <key>` |
//! `stop <phone_ms>`. Args: [--once | --dry-run | --selftest]; no args = the service loop.
//! Parity only: --replay <scenarios.json> runs the message / tick / parse / clock maths on scripted inputs.

mod nowplaying;
mod pyjson;
mod replay;

use nowplaying::{NowPlaying, NowPlayingApi, Obs};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

// the phone-side loop: "w <line>" writes the go file, anything else prints the clock
pub const REMOTE: &str = concat!(
    "while IFS= read -r l; do case \"$l\" in ",
    "w\\ *) printf '%s\\n' \"${l#w }\" > ~/.shader/shader_go.txt.tmp ",
    "&& mv ~/.shader/shader_go.txt.tmp ~/.shader/shader_go.txt ",
    "&& { cp ~/.shader/shader_go.txt /data/local/tmp/shaderfx/beat/go.txt.tmp 2>/dev/null ",
    "&& chmod 644 /data/local/tmp/shaderfx/beat/go.txt.tmp ",
    "&& mv /data/local/tmp/shaderfx/beat/go.txt.tmp /data/local/tmp/shaderfx/beat/go.txt; true; } ",
    "&& echo ok || echo fail;; ",
    "*) date +%s%N;; esac; done"
);
pub const PHONE: [&str; 9] = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "-p", "8022", "phone"];   // "phone" = an ssh config Host alias for the phone (Termux sshd)
pub const OFFSET_EVERY_S: f64 = 300.0;
pub const OFFSET_SAMPLES: usize = 9;
pub const OFFSET_MAX_RTT_S: f64 = 0.15;
pub const LOOP_S: f64 = 0.1;

fn delay_file() -> String {
    format!("{}/.config/oppo-av-sync.env", std::env::var("HOME").unwrap_or_default())
}

/// delay_s(): VIDEO_DELAY_MS from ~/.config/oppo-av-sync.env, in seconds (>= 0)
pub fn delay_s() -> f64 {
    if let Ok(text) = std::fs::read_to_string(delay_file()) {
        for line in text.split_inclusive('\n') {
            if let Some(v) = line.strip_prefix("VIDEO_DELAY_MS=") {
                return match pyjson::py_float_from_str(v) {
                    Some(x) => (x / 1000.0).max(0.0),
                    None => 0.0, // ValueError: the whole lookup gives 0.0
                };
            }
        }
    }
    0.0
}

// ------------------------------------------------------------------------------------------ the phone clock

/// The transport under PhoneClock (a persistent ssh shell; scripted in --replay).
pub trait Shell {
    /// proc is not None and proc.poll() is None
    fn alive(&mut self) -> bool;
    fn open(&mut self) -> std::io::Result<()>;
    fn send(&mut self, s: &str) -> std::io::Result<()>;
    /// readline(): "" at EOF
    fn readline(&mut self) -> std::io::Result<String>;
    /// proc.kill(); proc = None
    fn kill(&mut self);
}

pub struct SshShell {
    child: Option<(Child, ChildStdin, BufReader<ChildStdout>)>,
}

impl Shell for SshShell {
    fn alive(&mut self) -> bool {
        match &mut self.child {
            Some((c, _, _)) => matches!(c.try_wait(), Ok(None)),
            None => false,
        }
    }
    fn open(&mut self) -> std::io::Result<()> {
        if let Some((mut c, _, _)) = self.child.take() {
            let _ = c.wait(); // reap the dead one
        }
        let mut c = Command::new(PHONE[0])
            .args(&PHONE[1..])
            .arg(REMOTE)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let i = c.stdin.take().unwrap();
        let o = BufReader::new(c.stdout.take().unwrap());
        self.child = Some((c, i, o));
        Ok(())
    }
    fn send(&mut self, s: &str) -> std::io::Result<()> {
        let (_, i, _) = self.child.as_mut().ok_or_else(|| std::io::Error::other("no proc"))?;
        i.write_all(s.as_bytes())?;
        i.flush()
    }
    fn readline(&mut self) -> std::io::Result<String> {
        let (_, _, o) = self.child.as_mut().ok_or_else(|| std::io::Error::other("no proc"))?;
        let mut l = String::new();
        o.read_line(&mut l)?;
        Ok(l)
    }
    fn kill(&mut self) {
        if let Some((mut c, _, _)) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

pub trait Clock {
    fn offset(&self) -> Option<f64>;
    fn measured(&self) -> f64;
    fn measure(&mut self) -> Option<f64>;
    fn write(&mut self, line: &str) -> bool;
}

/// phone wall clock - comrade wall clock, via a persistent SSH shell
pub struct PhoneClock<S: Shell> {
    pub shell: S,
    pub offset: Option<f64>,
    pub measured: f64,
    pub now: Box<dyn FnMut() -> f64>,
    pub out: Box<dyn FnMut(String)>,
}

/// Python int(str): surrounding whitespace allowed, optional sign, digits (underscores between digits)
fn py_int(s: &str) -> Option<i64> {
    let t = s.trim();
    let (neg, d) = match t.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    if d.is_empty() || d.starts_with('_') || d.ends_with('_') || d.contains("__") || !d.chars().all(|c| c.is_ascii_digit() || c == '_') {
        return None;
    }
    let v: i64 = d.replace('_', "").parse().ok()?;
    Some(if neg { -v } else { v })
}

impl<S: Shell> PhoneClock<S> {
    fn measure_inner(&mut self) -> Result<(), ()> {
        if !self.shell.alive() {
            self.shell.open().map_err(|_| ())?;
        }
        let mut best: Option<(f64, f64)> = None;
        for _ in 0..OFFSET_SAMPLES {
            let t0 = (self.now)();
            self.shell.send("x\n").map_err(|_| ())?;
            let line = self.shell.readline().map_err(|_| ())?;
            let r = py_int(&line).ok_or(())? as f64 / 1e9;
            let t1 = (self.now)();
            if best.map(|b| t1 - t0 < b.0).unwrap_or(true) {
                best = Some((t1 - t0, r - 0.5 * (t0 + t1)));
            }
        }
        if let Some((rtt, off)) = best {
            if rtt <= OFFSET_MAX_RTT_S {
                self.offset = Some(off);
                self.measured = (self.now)();
                (self.out)(format!("clock offset {:+.1} ms (rtt {:.1} ms)", off * 1000.0, rtt * 1000.0));
            }
        }
        Ok(())
    }
}

impl<S: Shell> Clock for PhoneClock<S> {
    fn offset(&self) -> Option<f64> {
        self.offset
    }
    fn measured(&self) -> f64 {
        self.measured
    }
    fn measure(&mut self) -> Option<f64> {
        if self.measure_inner().is_err() {
            self.shell.kill();
        }
        self.offset
    }
    /// Write the go file on the phone; true once it is there.
    fn write(&mut self, line: &str) -> bool {
        let r = (|| -> std::io::Result<bool> {
            if !self.shell.alive() {
                self.shell.open()?;
            }
            self.shell.send(&format!("w {}\n", line.replace('\n', " ")))?;
            Ok(self.shell.readline()?.trim() == "ok")
        })();
        match r {
            Ok(b) => b,
            Err(_) => {
                self.shell.kill();
                false
            }
        }
    }
}

/// --dry-run / --selftest: no SSH; offset 0, every write 'lands' and is printed
pub struct PrintClock {
    pub offset: f64,
    pub measured: f64,
}

impl Clock for PrintClock {
    fn offset(&self) -> Option<f64> {
        Some(self.offset)
    }
    fn measured(&self) -> f64 {
        self.measured
    }
    fn measure(&mut self) -> Option<f64> {
        self.measured = nowplaying::wall();
        Some(self.offset)
    }
    fn write(&mut self, line: &str) -> bool {
        println!("dry-run {line}");
        true
    }
}

// ------------------------------------------------------------------------------------------ the message logic

/// urllib.parse.unquote (UTF-8, errors='replace')
pub fn unquote(s: &str) -> String {
    if !s.contains('%') {
        return s.to_string();
    }
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() && b[i + 1].is_ascii_hexdigit() && b[i + 2].is_ascii_hexdigit() {
            let h = std::str::from_utf8(&b[i + 1..i + 3]).unwrap();
            out.push(u8::from_str_radix(h, 16).unwrap());
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn wire_key(key: &str) -> String {
    match key.strip_prefix("file:") {
        Some(rest) => format!("file:{}", unquote(rest)),
        None => key.to_string(),
    }
}

fn py_opt(s: &Option<String>) -> String {
    s.clone().unwrap_or_else(|| "None".into())
}

/// The message logic, separate from the transport. step() returns the message to send now (or None); the newest
/// message always supersedes an unsent one. Lines it would print go to `log` (the caller prints them).
pub struct GoSignal {
    pub delay_fn: Box<dyn Fn() -> f64>,
    pub now_fn: Box<dyn Fn() -> f64>,
    pub pending: Option<String>,
    pub playing: bool,
    pub paused: bool,
    pub key: Option<String>,
    pub heard_start: Option<f64>,
    pub log: Vec<String>,
}

impl GoSignal {
    pub fn new(delay_fn: Box<dyn Fn() -> f64>, now_fn: Box<dyn Fn() -> f64>) -> GoSignal {
        GoSignal { delay_fn, now_fn, pending: None, playing: false, paused: false, key: None, heard_start: None, log: vec![] }
    }

    fn go(&mut self, track: &Obs, pos: f64, offset: f64) -> String {
        let hs = (self.now_fn)() - pos + (self.delay_fn)();
        self.heard_start = Some(hs);
        self.key = track.key.clone();
        self.playing = true;
        self.paused = false;
        self.pending = None;
        format!(
            "go {} {:.3} {}",
            ((hs + offset) * 1000.0).round_ties_even() as i64,
            track.duration_s.unwrap_or(0.0),
            wire_key(track.key.as_deref().unwrap_or(""))
        )
    }

    pub fn step(&mut self, np: &dyn NowPlayingApi, offset: Option<f64>) -> Option<String> {
        for (kind, key) in np.drain_events() {
            if kind == "start" || kind == "seek" {
                self.pending = key;
            }
        }
        let (track, pos) = match np.current() {
            Some(x) => x,
            None => {
                if self.playing || self.paused {
                    self.playing = false;
                    self.paused = false;
                    self.pending = None;
                    self.key = None;
                    self.heard_start = None;
                    if let Some(off) = offset {
                        return Some(format!("stop {}", (((self.now_fn)() + off) * 1000.0).trunc() as i64));
                    }
                }
                return None;
            }
        };
        let off = offset?;
        if track.status == "Paused" {
            if self.playing && track.key == self.key {
                if let Some(hs) = self.heard_start {
                    self.playing = false;
                    self.paused = true;
                    return Some(format!(
                        "pause {} {:.3} {}",
                        ((hs + pos + off) * 1000.0).round_ties_even() as i64,
                        pos,
                        wire_key(track.key.as_deref().unwrap_or(""))
                    ));
                }
            }
            return None;
        }
        if !np.anchored() {
            return None;
        }
        if track.key.is_some() && self.pending == track.key {
            self.log.push(format!("start   {} - {}", py_opt(&track.artist), py_opt(&track.title)));
            return Some(self.go(&track, pos, off));
        }
        if self.paused && track.key == self.key {
            self.log.push(format!("resume  {} - {}", py_opt(&track.artist), py_opt(&track.title)));
            return Some(self.go(&track, pos, off)); // resume = a fresh go
        }
        None
    }

    pub fn flush_log(&mut self) {
        for l in self.log.drain(..) {
            println!("{l}");
        }
    }
}

// ------------------------------------------------------------------------------------------ main / selftest

fn main_loop(dry: bool, once: bool) {
    let mut clock: Box<dyn Clock> = if dry {
        Box::new(PrintClock { offset: 0.0, measured: 0.0 })
    } else {
        Box::new(PhoneClock {
            shell: SshShell { child: None },
            offset: None,
            measured: 0.0,
            now: Box::new(nowplaying::wall),
            out: Box::new(|s| println!("{s}")),
        })
    };
    if once {
        clock.measure();
        return;
    }
    let mut unsent: Option<String> = None;
    let mut retry_at = 0.0;
    let np = NowPlaying::new(nowplaying::POLL_PERIOD_S).start();
    let mut sig = GoSignal::new(Box::new(delay_s), Box::new(nowplaying::wall));
    println!("shader-go-signal: running{}", if dry { " (dry run: nothing is sent)" } else { "" });
    loop {
        let now = nowplaying::wall();
        if !dry && (clock.offset().is_none() || now - clock.measured() > OFFSET_EVERY_S) {
            clock.measure();
        }
        let msg = sig.step(&*np, clock.offset());
        sig.flush_log();
        if let Some(m) = msg {
            unsent = Some(m);
            retry_at = 0.0;
        }
        if let Some(u) = unsent.clone() {
            if nowplaying::wall() >= retry_at {
                if clock.write(&u) {
                    println!("sent    {u}");
                    unsent = None;
                } else {
                    retry_at = nowplaying::wall() + 5.0;
                }
            }
        }
        std::thread::sleep(std::time::Duration::from_secs_f64(LOOP_S));
    }
}

/// A stubbed NowPlaying (selftest / replay).
pub struct StubNP {
    pub track: std::cell::RefCell<Option<Obs>>,
    pub pos: std::cell::Cell<f64>,
    pub events: std::cell::RefCell<Vec<(String, Option<String>)>>,
    pub anch: std::cell::Cell<bool>,
}

impl StubNP {
    pub fn new() -> StubNP {
        StubNP { track: Default::default(), pos: Default::default(), events: Default::default(), anch: std::cell::Cell::new(true) }
    }
}

impl NowPlayingApi for StubNP {
    fn drain_events(&self) -> Vec<(String, Option<String>)> {
        std::mem::take(&mut *self.events.borrow_mut())
    }
    fn current(&self) -> Option<(Obs, f64)> {
        self.track.borrow().clone().map(|t| (t, self.pos.get()))
    }
    fn anchored(&self) -> bool {
        self.anch.get()
    }
}

pub fn track(key: &str, status: &str, dur: Option<f64>, artist: Option<&str>, title: Option<&str>) -> Obs {
    Obs {
        player: String::new(),
        status: status.into(),
        key: Some(key.into()),
        position: 0.0,
        duration_s: dur,
        title: title.map(String::from),
        artist: artist.map(String::from),
        album: None,
    }
}

fn selftest() -> i32 {
    use std::cell::Cell;
    use std::rc::Rc;
    let clk = Rc::new(Cell::new(1000.0f64));
    let np = StubNP::new();
    let c2 = Rc::clone(&clk);
    let mut sig = GoSignal::new(Box::new(|| 1.1), Box::new(move || c2.get()));
    let tr = track("file:/m/a.flac", "Playing", Some(200.0), Some("a"), Some("t"));
    let mut seq: Vec<String> = Vec::new();
    let mut tick = |dt: f64, status: Option<&str>, pos: Option<f64>, events: Vec<(&str, &str)>| {
        clk.set(clk.get() + dt);
        if let Some(s) = status {
            *np.track.borrow_mut() = if s != "gone" { Some(Obs { status: s.into(), ..tr.clone() }) } else { None };
        }
        if let Some(p) = pos {
            np.pos.set(p);
        }
        np.events.borrow_mut().extend(events.into_iter().map(|(k, v)| (k.to_string(), Some(v.to_string()))));
        let m = sig.step(&np, Some(0.0));
        sig.flush_log();
        if let Some(m) = &m {
            seq.push(m.clone());
        }
    };
    let k = "file:/m/a.flac";
    tick(0.0, Some("Playing"), Some(10.0), vec![("start", k)]);
    tick(0.1, Some("Playing"), Some(10.1), vec![]);
    tick(5.0, Some("Paused"), Some(15.1), vec![]);
    tick(3.0, Some("Paused"), Some(15.1), vec![]);
    tick(2.0, Some("Playing"), Some(15.1), vec![]);
    tick(1.0, Some("Playing"), Some(16.1), vec![("seek", k)]);
    tick(1.0, Some("gone"), None, vec![]);
    let mark = |g: bool| if g { "ok  " } else { "FAIL" };
    let mut ok = true;
    let kinds: Vec<&str> = seq.iter().map(|m| m.split_whitespace().next().unwrap()).collect();
    let good = kinds == ["go", "pause", "go", "go", "stop"];
    ok &= good;
    let kr: Vec<String> = kinds.iter().map(|k| format!("'{k}'")).collect();
    println!("  {} message sequence [{}]", mark(good), kr.join(", "));
    let field = |m: &String, i: usize| m.split_whitespace().nth(i).unwrap_or("").to_string();
    let go_ms: i64 = field(&seq[0], 1).parse().unwrap();
    let pause_ms: i64 = field(&seq[1], 1).parse().unwrap();
    let good = pause_ms - go_ms == 15100 && field(&seq[1], 2) == "15.100";
    ok &= good;
    println!("  {} pause at go + pos: {} ms, pos {}", mark(good), pause_ms - go_ms, field(&seq[1], 2));
    let go2: i64 = field(&seq[2], 1).parse().unwrap();
    let good = go2 == ((1000.0 + 0.1 + 5.0 + 3.0 + 2.0 - 15.1 + 1.1) * 1000.0f64).round_ties_even() as i64;
    ok &= good;
    println!("  {} resume go heard_start {} (shifted by the 5 s pause: {} ms)", mark(good), go2, go2 - go_ms);
    let good = seq[..4].iter().all(|m| m.ends_with(" file:/m/a.flac"));
    ok &= good;
    println!("  {} keys on the wire", mark(good));
    let np2 = StubNP::new();
    let mut s2 = GoSignal::new(Box::new(|| 1.1), Box::new(|| 0.0));
    *np2.track.borrow_mut() = Some(Obs { status: "Paused".into(), ..tr.clone() });
    np2.pos.set(3.0);
    let good = s2.step(&np2, Some(0.0)).is_none();
    s2.flush_log();
    ok &= good;
    println!("  {} pause before any go: nothing sent", mark(good));
    println!("{}", seq.iter().map(|m| format!("    {m}")).collect::<Vec<_>>().join("\n"));
    println!("shader-go-signal selftest {}", if ok { "PASS" } else { "FAIL" });
    if ok {
        0
    } else {
        1
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has = |a: &str| args.iter().any(|x| x == a);
    if let Some(i) = args.iter().position(|x| x == "--replay") {
        let path = args.get(i + 1).expect("--replay FILE");
        std::process::exit(replay::run(path));
    }
    if has("--selftest") {
        std::process::exit(selftest());
    }
    main_loop(has("--dry-run"), has("--once"));
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unq() {
        assert_eq!(wire_key("file:/a%20b/%C3%BC%zz%2"), "file:/a b/\u{fc}%zz%2");
        assert_eq!(wire_key("yt:abc%20"), "yt:abc%20");
        assert_eq!(py_int(" 1795000000123456789\n"), Some(1795000000123456789));
        assert_eq!(py_int(""), None);
    }
}
