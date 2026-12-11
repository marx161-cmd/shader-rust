//! shader-audio: the live music analysis process, one copy per device.
//!
//! DESKTOP (default), next to EasyEffects:
//!   /dev/shm/shader_bands (the band tap, ~187.5 frames/s, one latest frame)  ->  60 rows/s, 108 bands
//!   -> audio-core Engine -> /dev/shm/shader_analysis (one block under a seqlock; its layout is written next to it
//!      as shader_analysis.layout.json, also printed by `shader-audio --layout`)
//! PHONE (`--phone`, default on Android), in the Termux family (UID 1000, like JDSP and ShaderEditor):
//!   /data/data/com.termux.jdsp/files/bands.bin (JDSP's meter: 60 frames/s, 32-frame ring, linear RMS)
//!   -> the same Engine (no speaker delay) -> ~/.shader/analysis.bin (+ .layout.json)
//!   It only works while a reader says `hello` at least every 5 s (the wallpaper is visible); otherwise it sleeps.
//!
//! Events come in as text datagrams (desktop $XDG_RUNTIME_DIR/shader-audio.sock, phone $PREFIX/tmp/shader-audio.sock;
//! times = CLOCK_MONOTONIC ns, i.e. System.nanoTime() on Android):
//!   hello                   a reader is there (phone: keeps the process awake)
//!   touch <action> <pointers> <id> <ns>   a touch event of the hold + tap gesture (Android masked action codes)
//!   taps <ns> <ns> ...      a finished list of tap times: 4+ even taps = tap tempo on, exactly 1 = off
//!   tap_off                 tap tempo off
//!   knock <ns>              a rhythm onset
//!   ref <ns> <count> <tbeat> <bpb> [source]   the playing cached song's beat map at host time <ns>, for the HEARD moment:
//!                           continuous beat index, beat length (s), beats per bar (0 = unknown). Repeat it; it
//!                           expires after 0.5 s.
//!   ref_clear               no cached song
//!   song <wall0_ns> <t0> <playing 0|1> <speed> <anchored 0|1> <source 2|4> <pack path>
//!                           the reader's song clock + which analysed pack: THIS process then does the song layer
//!                           (beat map + bar lock, analysed drum hits, stem levels, sections); `song_clear` = none.
//!                           Repeat it ~20 times a second; it expires after 1 s.
//!   new_track               song-relative scales start over
//!   delay_ms <n>            override the audio delay (-1 = back to the delay file / default)
//! Options: --phone --desktop --bands PATH --out PATH --sock PATH --delay-file PATH --delay-key KEY --delay-ms N
//!          --orders-conf PATH --notes --no-notes (note cleanup: on by default on the desktop, off on the phone) --layout
//!          --song-layer [--db PATH] (desktop: now-playing + the song index + packs in this process: beat map, analysed
//!            drum hits, stem levels, sections; the reader then skips its own song overlays and `ref` is ignored)
//!          --env-attack-ms N --env-release-ms N (phone: the envelope put on JDSP's raw frames; default 30 / 40)
//!          --hub-flag PATH (default ~/.shader/music_hub) --hub-sock PATH (default $PREFIX/tmp/music-hub.sock or
//!            $XDG_RUNTIME_DIR/music-hub.sock)
//! MUSIC HUB (crate music-hub, shader-backdrop docs/2026-11-25-music-hub-spec.md): while the flag file exists (checked
//! once a second) this process also runs the hub: it answers `mhub` on its own socket, finds the visible hub shader,
//! and writes its SIM FEED 60 times a second from the song clock (`song` events) or the live block. Without the flag
//! file nothing of it runs (no socket, no thread, no feed file).
use audio_core::block::{layout, layout_json};
use audio_core::clock::{Event, SongRef, Source};
use audio_core::engine::{Config, Engine, SongFrame};
use audio_core::{filters, N_BANDS};
#[cfg(not(target_os = "android"))]
#[path = "../../shader-go-signal/src/nowplaying.rs"]
#[allow(dead_code)]
mod nowplaying;
#[cfg(not(target_os = "android"))]
#[path = "../../shader-go-signal/src/pyjson.rs"]
#[allow(dead_code)]
mod pyjson;
mod extsong;
#[cfg(not(target_os = "android"))]
mod songlayer;
#[cfg(target_os = "android")]
mod songlayer {
    //! no song layer in this process on the phone yet (ShaderEditor forwards the beat map as `ref`)
    pub struct SongLayer;
    impl SongLayer {
        pub fn start(_db: &str) -> SongLayer {
            SongLayer
        }
        pub fn frame(&mut self, _now_ns: i64, _delay_s: f64) -> (audio_core::engine::SongFrame, bool) {
            (audio_core::engine::SongFrame::default(), false)
        }
    }
}
use std::os::unix::io::AsRawFd;
use std::os::unix::net::UnixDatagram;
use std::sync::atomic::{fence, Ordering};
use std::time::Duration;

const TAP_BANDS: usize = 120;
const TAP_SIZE: usize = 8 + 4 + 4 + TAP_BANDS * 4 + 11 * 4;
const RATE: f64 = 60.0;
/// no new tap frame for this long = nothing playing
const IDLE_S: f64 = 0.5;
/// a 1/60 s slot is published when the next one starts; its content is this old on average by then
const THIN_LATENCY_S: f64 = 0.011;
const REF_STALE_NS: i64 = 500_000_000;

fn mono_ns() -> i64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as i64 * 1_000_000_000 + ts.tv_nsec as i64
}

struct Map {
    ptr: *mut u8,
    len: usize,
}

impl Map {
    fn open(path: &str, len: usize, write: bool) -> std::io::Result<Map> {
        let f = if write { std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path)? } else { std::fs::File::open(path)? };
        if write {
            f.set_len(len as u64)?;
        } else if (f.metadata()?.len() as usize) < len {
            return Err(std::io::Error::other("file too short"));
        }
        let prot = if write { libc::PROT_READ | libc::PROT_WRITE } else { libc::PROT_READ };
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len, prot, libc::MAP_SHARED, f.as_raw_fd(), 0) };
        if p == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Map { ptr: p as *mut u8, len })
    }
}

struct TapFrame {
    ts: f64,
    generation: u32,
    bands: [f32; N_BANDS],
    meta: [f32; 11],
}

/// one consistent frame of the tap (even generation, unchanged across the copy), or None.
fn read_tap(m: &Map) -> Option<TapFrame> {
    let mut buf = [0u8; TAP_SIZE];
    for _ in 0..8 {
        fence(Ordering::SeqCst);
        unsafe { std::ptr::copy_nonoverlapping(m.ptr, buf.as_mut_ptr(), TAP_SIZE) };
        fence(Ordering::SeqCst);
        let g = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        let g2 = unsafe { std::ptr::read_volatile(m.ptr.add(8) as *const u32) };
        if g % 2 == 0 && g == u32::from_le(g2) {
            let f = |o: usize| f32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
            if u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize != TAP_BANDS {
                return None;
            }
            let mut fr = TapFrame { ts: f64::from_le_bytes(buf[0..8].try_into().unwrap()), generation: g, bands: [0.0; N_BANDS], meta: [0.0; 11] };
            for b in 0..N_BANDS {
                let v = f(16 + 4 * b);
                fr.bands[b] = if v.is_finite() { v } else { 0.0 };
            }
            for k in 0..11 {
                let v = f(16 + 4 * TAP_BANDS + 4 * k);
                fr.meta[k] = if v.is_finite() { v } else { 0.0 };
            }
            return Some(fr);
        }
    }
    None
}

// ---- the phone's tap: JDSP bands.bin v2/v3 (docs-consolidated/75-pixel-audio-pipeline.md)
const PH_BANDS: usize = 108;
const PH_HDR: usize = PH_BANDS * 4;
const PH_RING: usize = PH_HDR + 32;
const PH_MAGIC: u32 = 0x3242_444A;
/// the meter's frames stop when playback stops: a stalled seq for this long = nothing playing
const PH_STALL_S: f64 = 0.15;

struct PhoneTap {
    path: String,
    map: Option<Map>,
    last_seq: Option<u64>,
    last_adv_ns: i64,
    pub sample_rate: f64,
    /// envelope on the raw frames' levels (attack, release coefficients per frame) and its state
    env: (f64, f64),
    env_state: [f64; N_BANDS],
    /// audio time of frame 0 on the host clock: frame k is at anchor + k / hz (evenly spaced, never backwards)
    anchor: Option<f64>,
}

impl PhoneTap {
    fn u32_at(m: &Map, off: usize) -> u32 {
        u32::from_le(unsafe { std::ptr::read_volatile(m.ptr.add(off) as *const u32) })
    }
    fn f32_at(m: &Map, off: usize) -> f32 {
        f32::from_bits(Self::u32_at(m, off))
    }

    /// the frames published since the last call, oldest first: (audio time s, levels 0..1, the 11 features).
    fn poll(&mut self, now_ns: i64, out: &mut Vec<(f64, [f32; N_BANDS], [f32; 11])>) {
        if self.map.is_none() {
            let len = std::fs::metadata(&self.path).map(|m| m.len() as usize).unwrap_or(0);
            if len < PH_RING + PH_BANDS * 4 {
                return;
            }
            self.map = Map::open(&self.path, len, false).ok();
        }
        let Some(m) = self.map.as_ref() else { return };
        if Self::u32_at(m, PH_HDR) != PH_MAGIC || Self::u32_at(m, PH_HDR + 16) as usize != PH_BANDS {
            self.map = None;
            return;
        }
        let ver = Self::u32_at(m, PH_HDR + 4);
        let seq = Self::u32_at(m, PH_HDR + 8) as u64;
        let ring = Self::u32_at(m, PH_HDR + 12) as u64;
        let hz = Self::f32_at(m, PH_HDR + 20) as f64;
        if ring == 0 || hz <= 0.0 || m.len < PH_RING + ring as usize * PH_BANDS * 4 {
            return;
        }
        self.sample_rate = Self::f32_at(m, PH_HDR + 24) as f64;
        let start = match self.last_seq {
            Some(l) if seq >= l && seq - l <= ring - 2 => l,
            _ => {
                self.env_state = [0.0; N_BANDS];
                self.anchor = None;
                seq.saturating_sub(1) // start, engine restart, or we fell behind
            }
        };
        if seq == start {
            return;
        }
        // Frame times come from the frame COUNTER, not from when we happened to see a frame: the frames arrive
        // unevenly (12..24 ms apart, sometimes two at once; measured), and times taken from the arrival stepped
        // backwards, which the engine reads as a restart. Re-anchor after a pause in playback (the counter stands
        // still then) or when the two clocks have drifted apart.
        let now_s = now_ns as f64 / 1e9;
        let paused = (now_ns - self.last_adv_ns) as f64 / 1e9 > PH_STALL_S;
        if paused || self.anchor.is_none_or(|a| (a + seq as f64 / hz - now_s).abs() > 0.1) {
            self.anchor = Some(now_s - seq as f64 / hz);
        }
        let anchor = self.anchor.unwrap();
        // v3: the 11 features in the desktop order sit after the cooked frame (latest values only)
        let mut feat = [0f32; 11];
        let foff = PH_RING + ring as usize * PH_BANDS * 4 + PH_BANDS * 4;
        if ver >= 3 && m.len >= foff + 44 {
            for (k, f) in feat.iter_mut().enumerate() {
                let v = Self::f32_at(m, foff + 4 * k);
                *f = if v.is_finite() { v } else { 0.0 };
            }
        }
        for k in start + 1..=seq {
            let off = PH_RING + (k % ring) as usize * PH_BANDS * 4;
            let mut row = [0f32; N_BANDS];
            for (b, r) in row.iter_mut().enumerate() {
                let lin = Self::f32_at(m, off + 4 * b) as f64;
                // raw RMS of one 1/60 s frame -> level -> an envelope (asymmetric one-pole follower). Without one the
                // frame-to-frame jumps read as accents. Default 30 / 40 ms, a compromise forced by JDSP's audio shaping
                // sitting BEFORE its meter (the desktop tap sits before EasyEffects' effects). Measured 2026-11-22:
                //   clean audio in phone-style frames with 20 / 25 ms = desktop quality (MDB kick / snare / hats F
                //   .67 / .60 / .79; a busy song from its file: .69 vs the desktop-style .70) -- the frame format is fine;
                //   the phone's REAL frames (after the shaping: bass +2 dB, top octave -5 dB, low bands moving ~2x more),
                //   kicks vs each song's analysed hits: slow sparse song 20/25 .44, 30/40 .50, 60/70 .73;
                //   busy song 20/25 .51, 30/40 .54, 35/45 .30, 60/70 .00 (slow envelopes lose fast kicks entirely).
                // Tools: mdb_phone_score.py, same_song_compare.py, phone_vs_file.py. The real fix is a tap before the shaping.
                let x = if lin.is_finite() { audio_core::level::to_norm_db(lin.max(0.0)) } else { 0.0 };
                let st = &mut self.env_state[b];
                let c = if x > *st { self.env.0 } else { self.env.1 };
                *st = c * *st + (1.0 - c) * x;
                *r = *st as f32;
            }
            out.push((anchor + k as f64 / hz, row, feat));
        }
        // frames older than seq - ring may have been overwritten while we copied: drop the batch if we were lapped
        if (Self::u32_at(m, PH_HDR + 8) as u64).saturating_sub(start) > ring - 2 {
            out.clear();
            self.last_seq = None;
            return;
        }
        self.last_seq = Some(seq);
        self.last_adv_ns = now_ns;
    }
}

fn read_orders(path: &str) -> [u8; 10] {
    let mut in_filters = false;
    for line in std::fs::read_to_string(path).unwrap_or_default().lines() {
        let l = line.trim();
        if l.starts_with('[') {
            in_filters = l.eq_ignore_ascii_case("[filters]");
        } else if in_filters && l.starts_with("orders") {
            if let Some(v) = l.split_once('=').or_else(|| l.split_once(':')) {
                let vals: Vec<u8> = v.1.split(',').filter_map(|x| x.trim().parse::<u8>().ok()).map(|x| x.clamp(1, 4)).collect();
                if !vals.is_empty() {
                    let mut o = [*vals.last().unwrap(); 10];
                    for (k, x) in vals.iter().take(10).enumerate() {
                        o[k] = *x;
                    }
                    return o;
                }
            }
        }
    }
    filters::DEFAULT_ORDERS
}

fn read_delay_file(path: &str, key: &str) -> Option<f64> {
    let s = std::fs::read_to_string(path).ok()?;
    let pre = format!("{key}=");
    s.lines().find_map(|l| l.strip_prefix(&pre)).and_then(|v| v.trim().parse::<f64>().ok()).map(|ms| (ms / 1000.0).max(0.0))
}

fn expand(p: &str) -> String {
    match p.strip_prefix("~/") {
        Some(rest) => format!("{}/{}", std::env::var("HOME").unwrap_or_default(), rest),
        None => p.to_string(),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--layout") {
        print!("{}", layout_json());
        return;
    }
    let opt = |name: &str, def: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| def.to_string());
    let flag = |name: &str| args.iter().any(|a| a == name);
    let phone = !flag("--desktop") && (flag("--phone") || cfg!(target_os = "android"));
    let home = std::env::var("HOME").unwrap_or_default();
    let run_dir = if phone { format!("{}/tmp", std::env::var("PREFIX").unwrap_or_else(|_| "/data/data/com.termux/files/usr".into())) } else { std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".into()) };
    let bands_path = opt("--bands", if phone { "/data/data/com.termux.jdsp/files/bands.bin" } else { "/dev/shm/shader_bands" });
    let out_path = opt("--out", &if phone { format!("{home}/.shader/analysis.bin") } else { "/dev/shm/shader_analysis".to_string() });
    let sock_path = opt("--sock", &format!("{run_dir}/shader-audio.sock"));
    let delay_file = expand(&opt("--delay-file", ""));
    let delay_key = opt("--delay-key", "VIDEO_DELAY_MS");
    let delay_default = opt("--delay-ms", "0").parse::<f64>().unwrap_or(0.0).max(0.0) / 1000.0;
    let orders = read_orders(&expand(&opt("--orders-conf", "~/.config/easyeffects/shader_bands.conf")));
    let notes = if phone { flag("--notes") } else { !flag("--no-notes") };

    // Android gives background processes a 50 ms timer slack: a 6 ms sleep then lasts ~40 ms (measured on the Pixel:
    // 26 blocks/s instead of 60). Ask for tight timers for this thread.
    #[cfg(any(target_os = "android", target_os = "linux"))]
    unsafe {
        libc::prctl(libc::PR_SET_TIMERSLACK, 50_000 as libc::c_ulong, 0, 0, 0);
    }
    let size = layout().1;
    let out = Map::open(&out_path, size, true).unwrap_or_else(|e| panic!("{out_path}: {e}"));
    // the layout next to the block, so a reader is always in step with the running writer
    let lay_path = format!("{out_path}.layout.json");
    std::fs::write(format!("{lay_path}.tmp"), layout_json()).and_then(|_| std::fs::rename(format!("{lay_path}.tmp"), &lay_path)).unwrap_or_else(|e| panic!("{lay_path}: {e}"));
    let _ = std::fs::remove_file(&sock_path);
    let sock = UnixDatagram::bind(&sock_path).unwrap_or_else(|e| panic!("{sock_path}: {e}"));
    sock.set_nonblocking(true).expect("nonblocking");

    let read_delay = |over: Option<f64>| over.or_else(|| if delay_file.is_empty() { None } else { read_delay_file(&delay_file, &delay_key) }).unwrap_or(delay_default);
    let mut delay_over: Option<f64> = None;
    let mut delay = read_delay(None);
    // desktop: the 1/60 s slots add their own small latency; phone: the meter's frames are already 60/s
    let thin = if phone { 0.0 } else { THIN_LATENCY_S };
    let mut eng = Engine::new(Config { rate_hz: RATE, delay_s: (delay - thin).max(0.0), orders, fs: filters::FS_DEFAULT, band_delay_comp: true, notes });
    let env_ms = |name: &str, def: &str| opt(name, def).parse::<f64>().unwrap_or(20.0).max(0.1);
    let coef = |ms: f64| (-1.0 / (RATE * ms / 1000.0)).exp();
    let mut ptap = PhoneTap { path: bands_path.clone(), map: None, last_seq: None, last_adv_ns: 0, sample_rate: 0.0, env: (coef(env_ms("--env-attack-ms", "30")), coef(env_ms("--env-release-ms", "40"))), env_state: [0.0; N_BANDS], anchor: None };
    let mut pframes: Vec<(f64, [f32; N_BANDS], [f32; 11])> = Vec::new();
    let mut pqueue: std::collections::VecDeque<(f64, [f32; N_BANDS], [f32; 11])> = std::collections::VecDeque::new();
    let mut next_emit_ns = 0i64;
    // phone: asleep until a reader says hello
    let mut hello_ns: i64 = if phone { i64::MIN / 2 } else { i64::MAX / 2 };
    let mut awake = !phone;
    eprintln!("shader-audio[{}]: tap {bands_path} -> {out_path} ({size} bytes), events {sock_path}, orders {orders:?}, delay {:.0} ms (drawn {} rows behind), notes {}", if phone { "phone" } else { "desktop" }, delay * 1000.0, eng.drawn_lag_rows(), if notes { "on" } else { "off" });

    let hub_flag = expand(&opt("--hub-flag", "~/.shader/music_hub"));
    let hub_sock = opt("--hub-sock", &music_hub::server::default_sock());
    let mut hub: Option<(std::sync::Arc<std::sync::Mutex<music_hub::hub::Hub>>, std::sync::Arc<std::sync::atomic::AtomicBool>)> = None;
    let mut next_hub_flag_ns = 0i64;
    let mut next_hub_ns = 0i64;
    let mut hub_live = music_hub::hub::LiveInput::default();

    let mut layer = if flag("--song-layer") && !phone && cfg!(not(target_os = "android")) { Some(songlayer::SongLayer::start(&expand(&opt("--db", "~/.local/share/shader-backdrop/tracks.db")))) } else { None };
    let mut ext = extsong::ExtSong::default();
    let mut tap: Option<Map> = None;
    let mut last_gen: Option<u32> = None;
    let mut last_frame_ns = mono_ns();
    // the 1/60 s slot being filled
    let mut slot: Option<i64> = None;
    let mut acc = [0f32; N_BANDS];
    let mut meta = [0f32; 11];
    let mut song: Option<(i64, f64, f64, u32, Source)> = None;
    let mut next_idle_ns = 0i64;
    let mut next_delay_ns = 0i64;
    let mut next_log_ns = mono_ns() + 10_000_000_000;
    let (mut rows, mut idles) = (0u64, 0u64);
    let mut gen: u32 = 0;
    let mut bytes = Vec::with_capacity(size);
    let mut dbuf = [0u8; 4096];

    loop {
        let now = mono_ns();
        // events
        while let Ok(n) = sock.recv(&mut dbuf) {
            let text = String::from_utf8_lossy(&dbuf[..n]).into_owned();
            for line in text.lines() {
                let p: Vec<&str> = line.split_whitespace().collect();
                let num = |k: usize| p.get(k).and_then(|x| x.parse::<f64>().ok());
                match p.first().copied() {
                    Some("hello") => hello_ns = now,
                    Some("touch") => {
                        if let (Some(a), Some(n), Some(i), Some(t)) = (num(1), num(2), num(3), p.get(4).and_then(|x| x.parse::<i64>().ok())) {
                            eng.event(now, &Event::Touch { action: a as i32, pointers: n as i32, id: i as i32, t_ns: t })
                        }
                    }
                    Some("taps") => eng.event(now, &Event::Taps(p[1..].iter().filter_map(|x| x.parse::<i64>().ok()).collect())),
                    Some("tap_off") => eng.event(now, &Event::TapOff),
                    Some("knock") => {
                        if let Some(t) = num(1) {
                            eng.event(now, &Event::Knock { t_ns: t as i64 })
                        }
                    }
                    Some("ref") => {
                        if let (Some(t), Some(c), Some(tb), Some(bpb)) = (p.get(1).and_then(|x| x.parse::<i64>().ok()), num(2), num(3), num(4)) {
                            if tb > 0.0 {
                                // optional 6th field: the source code (2 = this device's song, 4 = the desktop's, heard here)
                                song = Some((t, c, tb, bpb as u32, if num(5) == Some(4.0) { Source::Desktop } else { Source::Map }));
                            }
                        }
                    }
                    Some("ref_clear") => song = None,
                    Some("song") => {
                        if ext.event(now, line.trim_start().strip_prefix("song ").unwrap_or("")) {
                            eng.new_track();
                        }
                    }
                    Some("song_clear") => ext.clear(),
                    Some("new_track") => eng.new_track(),
                    Some("delay_ms") => {
                        delay_over = num(1).filter(|v| *v >= 0.0).map(|v| v / 1000.0);
                        next_delay_ns = 0;
                    }
                    _ => eprintln!("shader-audio: unknown event {line:?}"),
                }
                if let Some(note) = eng.clock.tap_note.take() {
                    eprintln!("shader-audio: {note}");
                }
            }
        }
        if now >= next_delay_ns {
            next_delay_ns = now + 1_000_000_000;
            let d = read_delay(delay_over);
            if (d - delay).abs() > 1e-4 {
                delay = d;
                eng.set_delay((delay - thin).max(0.0));
                eprintln!("shader-audio: delay {:.0} ms (drawn {} rows behind)", delay * 1000.0, eng.drawn_lag_rows());
            }
        }
        // what the playing known song adds: this process's own song layer, or a beat map forwarded by the reader
        let sframe = match layer.as_mut() {
            Some(l) => {
                let (f, new_track) = l.frame(now, delay);
                if new_track {
                    eng.new_track();
                }
                f
            }
            None if ext.active(now) => ext.frame(now),
            None => SongFrame { beat: song.filter(|s| now - s.0 < REF_STALE_NS).map(|(t, c, tb, bpb, source)| SongRef { count: c + (now - t) as f64 / 1e9 / tb, tbeat: tb, bpb, source }), ..SongFrame::default() },
        };

        // phone: sleep while nobody reads (the wallpaper is hidden)
        if phone {
            let want = now - hello_ns < 5_000_000_000;
            if want != awake {
                awake = want;
                eprintln!("shader-audio: {}", if awake { "awake (a reader said hello)" } else { "asleep (no reader)" });
                if awake {
                    ptap.last_seq = None;
                    last_frame_ns = now;
                }
            }
            if !awake {
                std::thread::sleep(Duration::from_millis(250));
                continue;
            }
        }

        // the tap
        let mut wrote = false;
        if phone {
            // JDSP publishes its 60/s frames in PAIRS (one audio callback = two frames, measured on the Pixel): hand
            // them on one per 1/60 s, so the block moves evenly (the second of a pair goes out half a callback later).
            pframes.clear();
            ptap.poll(now, &mut pframes);
            if !pframes.is_empty() {
                last_frame_ns = now;
                pqueue.extend(pframes.drain(..));
            }
            while pqueue.len() > 3 {
                // fell behind: catch up at once, keep the pacing for the newest
                let (t, row, meta) = pqueue.pop_front().unwrap();
                wrote |= eng.push_row(t, &row, meta, now, &sframe);
                rows += 1;
            }
            if now >= next_emit_ns {
                if let Some((t, row, meta)) = pqueue.pop_front() {
                    wrote |= eng.push_row(t, &row, meta, now, &sframe);
                    rows += 1;
                    next_emit_ns = now + 15_500_000;
                }
            }
        } else {
            if tap.is_none() {
                tap = Map::open(&bands_path, TAP_SIZE, false).ok();
            }
            if let Some(fr) = tap.as_ref().and_then(read_tap) {
                if last_gen != Some(fr.generation) {
                    last_gen = Some(fr.generation);
                    last_frame_ns = now;
                    let s = (fr.ts * RATE).floor() as i64;
                    if slot.is_some_and(|c| s != c) {
                        // the slot is complete: one row
                        let c = slot.unwrap();
                        wrote = eng.push_row((c + 1) as f64 / RATE, &acc, meta, now, &sframe);
                        rows += 1;
                        acc = [0.0; N_BANDS];
                        meta[9] = 0.0;
                        meta[10] = 0.0;
                    }
                    slot = Some(s);
                    for b in 0..N_BANDS {
                        acc[b] = acc[b].max(fr.bands[b]);
                    }
                    let (flux, onset) = (meta[9].max(fr.meta[9]), meta[10].max(fr.meta[10]));
                    meta = fr.meta;
                    meta[9] = flux;
                    meta[10] = onset;
                }
            }
        }
        if !wrote && pqueue.is_empty() && (now - last_frame_ns) as f64 / 1e9 > if phone { PH_STALL_S } else { IDLE_S } && now >= next_idle_ns {
            next_idle_ns = now + (1e9 / RATE) as i64;
            slot = None;
            acc = [0.0; N_BANDS];
            eng.idle(now, &sframe);
            idles += 1;
            wrote = true;
        }
        if wrote {
            eng.block.to_bytes(&mut bytes);
            debug_assert_eq!(bytes.len(), out.len);
            unsafe {
                gen = gen.wrapping_add(1); // odd: mid-write
                std::ptr::write_volatile(out.ptr.add(8) as *mut u32, gen.to_le());
                fence(Ordering::SeqCst);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.ptr, 8);
                std::ptr::copy_nonoverlapping(bytes.as_ptr().add(12), out.ptr.add(12), size - 12);
                fence(Ordering::SeqCst);
                gen = gen.wrapping_add(1); // even: stable
                std::ptr::write_volatile(out.ptr.add(8) as *mut u32, gen.to_le());
            }
        }
        // the music hub (only while its flag file exists)
        if now >= next_hub_flag_ns {
            next_hub_flag_ns = now + 1_000_000_000;
            let want = std::path::Path::new(&hub_flag).exists();
            if want && hub.is_none() {
                let h = std::sync::Arc::new(std::sync::Mutex::new(music_hub::hub::Hub::new(music_hub::hub::HubConfig::phone_default())));
                let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                match music_hub::server::spawn(h.clone(), hub_sock.clone(), stop.clone()) {
                    Ok(_) => {
                        eprintln!("shader-audio: music hub ON ({hub_flag} present), mhub socket {hub_sock}");
                        hub = Some((h, stop));
                    }
                    Err(e) => eprintln!("shader-audio: music hub: socket {hub_sock}: {e}"),
                }
            } else if !want {
                if let Some((_, stop)) = hub.take() {
                    stop.store(true, Ordering::Relaxed);
                    eprintln!("shader-audio: music hub OFF ({hub_flag} removed)");
                }
            }
        }
        if let Some((h, _)) = hub.as_ref() {
            if now >= next_hub_ns {
                next_hub_ns = if now - next_hub_ns > 50_000_000 { now + 16_666_667 } else { next_hub_ns + 16_666_667 };
                if let Ok(mut h) = h.try_lock() {
                    let b = &eng.block;
                    hub_live.valid = ((now - last_frame_ns) as f64 / 1e9) < 1.0;
                    hub_live.beat_count = b.beat_count;
                    hub_live.beat_rate = b.beat_rate;
                    hub_live.bar_phase = b.get("u_beat_bar_phase")[0] as f64;
                    hub_live.bpm = b.get("u_beat_bpm")[0] as f64;
                    hub_live.conf = b.get("u_beat_conf")[0] as f64;
                    hub_live.mix_level = b.meta[0] as f64;
                    hub_live.accent_seq = b.accent_seq;
                    hub_live.accent_t = b.accent_t.to_vec();
                    hub_live.accent_strength = b.accent_strength.to_vec();
                    hub_live.accent_drum = b.accent_drum.to_vec();
                    let song = ext.clock(now).map(|(p, t, rate, anchored)| music_hub::hub::SongIn { path: p.to_string(), t_now: t, rate, anchored });
                    h.tick(now as f64 / 1e9, song.as_ref(), &hub_live);
                    for l in h.log.drain(..) {
                        eprintln!("shader-audio: {l}");
                    }
                }
            }
        }
        if now >= next_log_ns {
            next_log_ns = now + 60_000_000_000;
            let b = &eng.block;
            eprintln!("shader-audio: rows {rows} idle {idles} | bpm {:.1} conf {:.2} source {} mode {} | music score {:.2} | kick {:.2} held {:.2}", b.get("u_beat_bpm")[0], b.get("u_beat_conf")[0], b.get("beat_source")[0], b.get("mode")[0], b.get("music_score")[0], b.get("u_kick")[0], b.get("u_held")[0]);
        }
        std::thread::sleep(Duration::from_millis(if phone { 4 } else { 2 }));
    }
}
