//! pilot/driver.py (class Pilot): the PILOT driver state machine, shared by the phone brain (TCP planner) and the
//! desktop renderer (spawned Unix planner with the ping / respawn watch, state readback, tracking check, flight log,
//! debug status file). Same state machine, same numbers, same log lines as the Python.
use crate::clock::{ease_step, knot_rates, FlownPath, KnotEval, KnotPath, Sample, KNOT_DT, RATE_HI, RATE_LO, SEESAW};
use crate::link::PlannerLink;
use crate::live::LiveAccents;
use crate::np::{dot3, norm3};
use crate::pose::{self, V3};
use crate::rhythm::{self, Hits, RhythmCfg};
use crate::world::World;
use crate::{tclock, Log};
use pywire::{NdArray, Value};
use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::sync::{Arc, Mutex};

const BASE_SLIDER: f64 = 0.5;
const PLL_TAU_S: f64 = 0.5;
const PLL_CLAMP: f64 = 0.3;
const BEAT_WRAP: f64 = 1024.0;
const JUMP_BEATS: f64 = 4.0;
pub const H_S: f64 = 8.0;
const SILENT_BEATS: f64 = 1.5;
const SILENT_BUDGET_X: f64 = 3.0;
const SILENT_MIN_S: f64 = 1.0;
const STARTUP_S: f64 = 60.0;
const RESPAWN_S: f64 = 30.0;
const PING_EVERY_S: f64 = 2.0;
const PING_MIN_S: f64 = 2.0;
const LATE_MAX_S: f64 = 0.5 * 8.0;
const COMMIT_S: f64 = 4.0;
const ON_TIME_KEEP_BEATS: f64 = 2.0;
const LATE_MIN_LEFT_S: f64 = 0.5;
const CLOCK_FADE_S: f64 = 0.3;
const FADE_MAX_S: f64 = 8.0;
const FOLLOW_TAU: f64 = 1.0;
const FOLLOW_EPS: f64 = 2e-3;
const REPEAT_WINDOW_S: f64 = 60.0;
const DEBUG_S: f64 = 0.2;
const TRACK_HIST: usize = 16;
const ACC_MAX: f64 = 0.5;
const ANG_ACC_MAX: f64 = std::f64::consts::PI;

/// Python float % (sign of the divisor).
pub fn py_mod(a: f64, b: f64) -> f64 {
    let m = a % b;
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) { m + b } else { m }
    } else {
        0.0f64.copysign(b)
    }
}

fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    x.max(lo).min(hi)
}

/// row 0 of a state-buffer readback (api.read_buffer_rows(letter, rows)): its shape and the first min(w, 15) pixels.
pub struct Rows {
    pub h: usize,
    pub w: usize,
    pub px: Vec<[f64; 4]>,
}

/// what the driver needs from its renderer: uniforms out, an optional state readback in.
pub trait Host {
    fn render(&mut self, name: &str, v: &[f64]);
    /// None = no readback (no state buffer / an api without read_buffer_rows); Some(Err(repr)) = the readback raised;
    /// Some(Ok(None)) = it returned None.
    fn read_rows(&mut self, _rows: usize) -> Option<Result<Option<Rows>, String>> {
        None
    }
}

/// the inputs the driver reads (api.inputs): the audio thread's beat count / bpm and the song.
pub struct Inputs {
    /// float(audio.get("u_beat_count", -1.0))
    pub beat_count: f64,
    /// float(audio.get("u_beat_bpm", 120.0) or 0.0)
    pub beat_bpm: f64,
    /// (str(features npz), float(song position s)) or None
    pub song: Option<(String, f64)>,
}

/// per-host behaviour switches (what the Python Pilot gets from its constructor args and module constants).
pub struct Cfg {
    /// PILOT_LATE=compress
    pub late_compress: bool,
    /// planner_addr given (TCP planner): link-drop bookkeeping, no process / ping watch
    pub tcp: bool,
    /// load songs on the frame (parity harness) instead of a background thread
    pub sync_load: bool,
    /// PILOT_TRACK_S (0 = off)
    pub track_s: f64,
    /// <dir of E.__file__>/pilot_now.txt (debug=True), None = off
    pub debug_file: Option<String>,
    /// desktop _load: PILOT_RHYTHM set -> log the drum-row source per song (the phone's driver does not)
    pub log_row_source: bool,
    /// (Pilot.REC_PIDF, Pilot.REC_CURF): the flight log while ~/bin/rec-pixel records; None = off
    pub flight_log: Option<(String, String)>,
    pub rhythm: RhythmCfg,
}

pub struct Plan {
    pub id: u64,
    pub t0: f64,
    pub late: bool,
    pub commit_end: f64,
    pub end: f64,
    pub path: FlownPath,
    pub source: String,
    pub score: f64,
    pub hits: i64,
    pub landings: Vec<(i64, i64, f64)>,
}

pub struct Req {
    pub t0: f64,
    pub beat_s: f64,
    pub sent: f64,
    pub stale: bool,
}

pub struct Fade {
    pub plan: u64,
    pub t: f64,
    pub dpos: V3,
    pub look: V3,
    pub droll: f64,
    pub len: f64,
}

pub struct Follow {
    pub plan: u64,
    pub r: f64,
}

struct TrackRec {
    tau: f64,
    pos: V3,
    look: V3,
    plan: Option<(f64, V3, V3)>,
    follow: i64,
    cap: i64,
    fade: i64,
}

struct Flog {
    chk: f64,
    fh: Option<std::fs::File>,
    path: Option<String>,
    landed: Option<Vec<(i64, i64, f64)>>,
}

pub struct State {
    pub auto: bool,
    pub now: f64,
    pub tau: f64,
    pub pos: V3,
    pub look: V3,
    pub roll: f64,
    pub rate: f64,
    raw_prev: Option<f64>,
    raw_u: Option<f64>,
    pub bl: f64,
    pub b_off: f64,
    pub jumps: i64,
    pub bpm: f64,
    pub song_key: Option<String>,
    pub song_s: Option<f64>,
    pub active: Option<Plan>,
    pub pending: Option<Plan>,
    pub out: Vec<Req>,
    pub silent: bool,
    respawn_at: f64,
    pub plans: i64,
    pub late: i64,
    late_log: f64,
    debug_t: f64,
    read_done: bool,
    pub fade: Option<Fade>,
    ping: Option<f64>,
    ping_last: f64,
    pub landed: Vec<(i64, i64, f64)>,
    asked_t0: Option<f64>,
    pub follow: Option<Follow>,
    pub late_comp: Option<i64>,
    pub late_drop: i64,
    late_drop_log: f64,
    pub model_fail: Option<i64>,
    link_seen: Option<u64>,
    link_drops: u64,
    link_obj: Option<u64>,
    link_t: f64,
    link_eofs: u64,
    dead_log: Option<String>,
    track_t: Option<f64>,
    track_hist: VecDeque<TrackRec>,
    flog: Option<Flog>,
    flog_err: bool,
}

#[derive(Clone)]
enum Slot {
    Loading,
    Missing,
    Ready(Arc<Hits>),
}

pub type LinkFactory = Box<dyn FnMut() -> Box<dyn PlannerLink> + Send>;

pub struct Pilot {
    log: Log,
    world: Box<dyn World>,
    cycle_s: f64,
    pub cfg: Cfg,
    pub link: Option<Box<dyn PlannerLink>>,
    factory: LinkFactory,
    link_gen: u64,
    pub link_ready: bool,
    hits: Arc<Mutex<HashMap<String, Slot>>>,
    src: Arc<Mutex<HashMap<String, &'static str>>>,
    rhythm: Option<&'static str>,
    accents: bool,
    pub live: Option<LiveAccents>,
    win_src: Option<&'static str>,
    bodies: Vec<usize>,
    radii: HashMap<usize, f64>,
    next_id: u64,
    pub s: Option<State>,
    /// every message sent to the planner (harness: compared with the Python's)
    pub sent_log: Option<Vec<Value>>,
}

pub struct Cur {
    pub tau: f64,
    pub pos: V3,
    pub look: V3,
    pub roll: f64,
    pub rate: f64,
}

fn f(x: f64, p: usize) -> String {
    crate::pyfmt::f(x, p)
}

impl Pilot {
    /// Pilot(E, tag, ...): `factory` makes the planner link (called by setup, again by each respawn).
    pub fn new(world: Box<dyn World>, cfg: Cfg, log: Log, factory: LinkFactory) -> Pilot {
        let rhythm_m = rhythm::rhythm_mode();
        let accents = rhythm::accents_mode();
        let (rhythm_m, live) = if accents { (Some("v2"), Some(LiveAccents::idle())) } else { (rhythm_m, None) };
        let mut bodies: Vec<usize> = world.visible_bodies().into_iter().filter(|&i| world.body_radius(i) > 0.0).collect();
        bodies.push(world.hole());
        let radii = bodies.iter().map(|&i| (i, world.body_radius(i))).collect();
        let cycle_s = world.cycle_s();
        Pilot {
            log, world, cycle_s, cfg, link: None, factory, link_gen: 0, link_ready: false,
            hits: Arc::new(Mutex::new(HashMap::new())), src: Arc::new(Mutex::new(HashMap::new())), rhythm: rhythm_m,
            accents, live, win_src: None, bodies, radii, next_id: 1, s: None, sent_log: None,
        }
    }

    pub fn accents(&self) -> bool {
        self.accents
    }

    fn send(&mut self, v: Value) {
        if let Some(l) = self.sent_log.as_mut() {
            l.push(v.clone());
        }
        if let Some(l) = self.link.as_mut() {
            l.send(v);
        }
    }

    fn open_link(&mut self) {
        self.link = Some((self.factory)());
        self.link_gen += 1;
        self.send(Value::dict(vec![("kind", Value::str("ping"))]));
        self.link_ready = false;
    }

    /// Pilot.close(): the link (and its planner process) and the live-accents reader.
    pub fn close(&mut self) {
        if let Some(mut l) = self.link.take() {
            l.close();
        }
        if let Some(l) = self.live.as_ref() {
            l.stop();
        }
    }

    /// parity harness: an event on the current link (scripted.rs)
    pub fn harness_event(&mut self, ev: &str) {
        if let Some(l) = self.link.as_mut() {
            l.harness_event(ev);
        }
    }

    pub fn setup(&mut self, host: &mut dyn Host) {
        if self.link.is_none() {
            self.open_link();
        }
        let q0 = self.world.home_quat();
        let d0 = 1.7;
        self.s = Some(State {
            auto: true, now: 0.0, tau: 0.0, pos: pose::cam_pos(q0, d0), look: pose::cam_view(q0), roll: 0.0, rate: 1.0,
            raw_prev: None, raw_u: None, bl: 0.0, b_off: 0.0, jumps: 0, bpm: 120.0, song_key: None, song_s: None,
            active: None, pending: None, out: vec![], silent: false, respawn_at: -1e9, plans: 0, late: 0, late_log: -1e9,
            debug_t: -1e9, read_done: false, fade: None, ping: None, ping_last: -1e9, landed: vec![], asked_t0: None,
            follow: None, late_comp: None, late_drop: 0, late_drop_log: -1e9, model_fail: None, link_seen: None,
            link_drops: 0, link_obj: None, link_t: 0.0, link_eofs: 0, dead_log: None, track_t: None,
            track_hist: VecDeque::new(), flog: None, flog_err: false,
        });
        host.render("u_bh_auto", &[0.0]);
        host.render("u_bh_cam_q", &q0);
        host.render("u_bh_cam_d", &[d0]);
        host.render("u_bh_lock", &[0.0]);
        host.render("u_bh_speed", &[BASE_SLIDER]);
        host.render("u_bh_ctr", &[0.0, 0.0, 0.0]);
    }

    pub fn toggle_auto(&mut self, host: &mut dyn Host) {
        let s = self.s.as_mut().unwrap();
        s.auto = !s.auto;
        (self.log)(&format!("pilot: AUTO {}", if s.auto { "ON" } else { "OFF" }));
        Self::drop_plans(s, "drop");
        if s.auto {
            s.read_done = false;
        } else {
            host.render("u_bh_auto", &[0.0]);
            host.render("u_bh_tset2", &[0.0, 0.0]);
        }
    }

    fn advance_beat(s: &mut State, raw: f64, dt: f64, bpm: f64) -> bool {
        let prev = s.raw_prev;
        let rate = bpm / 60.0;
        let raw = if raw < 0.0 { prev.unwrap_or(0.0) + dt * rate } else { raw };
        let mut jump = false;
        match prev {
            None => {
                s.raw_u = Some(raw);
                s.b_off = raw - s.bl;
            }
            Some(p) => {
                let mut step = raw - p;
                if step < -0.5 * BEAT_WRAP {
                    step += BEAT_WRAP;
                }
                if -0.5 <= step && step < JUMP_BEATS {
                    let ru = match s.raw_u { Some(u) => u + step, None => raw };
                    s.raw_u = Some(ru);
                    let bl_pred = s.bl + dt * rate;
                    let err = ru - (bl_pred + s.b_off);
                    let corr = clip(err / PLL_TAU_S, -PLL_CLAMP * rate, PLL_CLAMP * rate);
                    s.bl = bl_pred + dt * corr;
                } else {
                    jump = true;
                    s.jumps += 1;
                    s.raw_u = Some(raw);
                    s.b_off = raw - s.bl;
                }
            }
        }
        s.raw_prev = Some(raw);
        jump
    }

    // ---------------------------------------------------------------- state readback (once per AUTO on)
    /// world time + camera pose from the shader's state buffer (rows 0, as Director.read_state decodes it).
    fn read_state(&mut self, host: &mut dyn Host) {
        self.s.as_mut().unwrap().read_done = true;
        let rows = match host.read_rows(3) {
            None => return,
            Some(Err(e)) => {
                (self.log)(&format!("pilot: state readback failed: {e}"));
                return;
            }
            Some(Ok(None)) => return,
            Some(Ok(Some(r))) => r,
        };
        if rows.h < 1 {
            return;
        }
        let px = |k: usize| -> Result<[f64; 4], String> {
            rows.px.get(k).copied().ok_or_else(|| format!("IndexError('index {k} is out of bounds for axis 1 with size {}')", rows.w))
        };
        let r: Result<Option<(f64, V3, V3)>, String> = (|| {
            let q = px(0)?;
            if q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] < 1e-6 {
                return Ok(None);
            }
            let q = pose::qnorm(q);
            let d = px(1)?[3].exp().max(0.01).min(self.world.cam_d_max());
            let (clk, w10, w11) = (px(2)?, px(10)?, px(11)?);
            let t = clk[0] * 60.0 + clk[1] + w10[0] * 3600.0 + w10[1] * 60.0 + w10[2] + w10[3] * 1e-3 + w11[0] * 1e-6;
            let ctr = if rows.w > 14 { let c = px(14)?; [c[0], c[1], c[2]] } else { [0.0; 3] };
            let cp = pose::cam_pos(q, d);
            Ok(Some((t, [ctr[0] + cp[0], ctr[1] + cp[1], ctr[2] + cp[2]], pose::cam_view(q))))
        })();
        match r {
            Ok(Some((t, pos, look))) => {
                let s = self.s.as_mut().unwrap();
                s.tau = if t > 0.0 { t } else { 0.0 };
                s.pos = pos;
                s.look = look;
                s.roll = 0.0;
            }
            Ok(None) => {}
            Err(e) => (self.log)(&format!("pilot: state readback failed: {e}")),
        }
    }

    // ---------------------------------------------------------------- song
    fn load_v2_into(hits: &Arc<Mutex<HashMap<String, Slot>>>, src: &Arc<Mutex<HashMap<String, &'static str>>>,
                    cfg: &RhythmCfg, key: String, accents: bool, log: &Log) {
        let (sh, s, why) = if accents { rhythm::load_song_hits_accents(cfg, &key) } else { rhythm::load_song_hits_v2(cfg, &key) };
        src.lock().unwrap().insert(key.clone(), s);
        let tail = if sh.is_none() { if accents { ": live accents, else beat grid" } else { ": beat grid" } } else { "" };
        log(&format!("pilot: rhythm {s} for {} ({why}){tail}", rhythm::basename(&key)));
        hits.lock().unwrap().insert(key, match sh { Some(h) => Slot::Ready(Arc::new(h)), None => Slot::Missing });
    }

    fn load_row(hits: &Arc<Mutex<HashMap<String, Slot>>>, src: &Arc<Mutex<HashMap<String, &'static str>>>, dp: String,
                say: bool, log: &Log) {
        let slot = match rhythm::song_hits_row(&dp) {
            Ok(h) => {
                if say {
                    src.lock().unwrap().insert(dp.clone(), "row");
                    log(&format!("pilot: rhythm row for {} ({} hits {}/s)", rhythm::basename(&dp), h.t.len(), f(h.rate_per_s, 2)));
                }
                Slot::Ready(Arc::new(h))
            }
            Err(e) => {
                log(&format!("pilot: drums file unreadable {dp}: {e}"));
                Slot::Missing
            }
        };
        hits.lock().unwrap().insert(dp, slot);
    }

    /// (key, song position) | None; Err(()) = loading.
    fn song(&mut self, song: &Option<(String, f64)>) -> Result<Option<(String, f64)>, ()> {
        let (npz, pos) = match song { None => return Ok(None), Some(x) => x.clone() };
        let key = if self.rhythm == Some("v2") {
            let key = npz.clone();
            let start = {
                let mut m = self.hits.lock().unwrap();
                if m.contains_key(&key) { false } else { m.insert(key.clone(), Slot::Loading); true }
            };
            if start {
                let (hits, src, cfg, k, acc, log) =
                    (self.hits.clone(), self.src.clone(), self.cfg.rhythm.clone(), key.clone(), self.accents, self.log.clone());
                if self.cfg.sync_load {
                    Self::load_v2_into(&hits, &src, &cfg, k, acc, &log);
                } else {
                    std::thread::spawn(move || Self::load_v2_into(&hits, &src, &cfg, k, acc, &log));
                }
            }
            key
        } else {
            let dp = rhythm::drums_path_for(&self.cfg.rhythm, &npz);
            let start = {
                let mut m = self.hits.lock().unwrap();
                if m.contains_key(&dp) {
                    false
                } else if !rhythm::exists(&dp) {
                    (self.log)(&format!("pilot: no drums file for {}: coasting", rhythm::basename(&npz)));
                    m.insert(dp.clone(), Slot::Missing);
                    false
                } else {
                    m.insert(dp.clone(), Slot::Loading);
                    true
                }
            };
            if start {
                let say = self.cfg.log_row_source && self.rhythm.is_some();
                let (hits, src, k, log) = (self.hits.clone(), self.src.clone(), dp.clone(), self.log.clone());
                if self.cfg.sync_load {
                    Self::load_row(&hits, &src, k, say, &log);
                } else {
                    std::thread::spawn(move || Self::load_row(&hits, &src, k, say, &log));
                }
            }
            dp
        };
        match self.hits.lock().unwrap().get(&key).cloned() {
            Some(Slot::Loading) => Err(()),
            Some(Slot::Ready(_)) => Ok(Some((key, pos))),
            _ => Ok(None),
        }
    }

    fn hits_of_key(&self, key: &str) -> Option<Arc<Hits>> {
        match self.hits.lock().unwrap().get(key) {
            Some(Slot::Ready(h)) => Some(h.clone()),
            _ => None,
        }
    }

    // ---------------------------------------------------------------- plans
    fn commit_beats(beat_s: f64) -> f64 {
        ((COMMIT_S / beat_s.max(1e-3)).round_ties_even() as i64).max(1) as f64
    }

    fn drop_plans(s: &mut State, active: &str) {
        for r in s.out.iter_mut() {
            r.stale = true;
        }
        s.pending = None;
        s.asked_t0 = None;
        if let Some(a) = s.active.as_mut() {
            if active == "commit" {
                a.end = a.end.min(a.commit_end).max(a.t0);
            } else if active == "drop" {
                s.active = None;
            }
        }
    }

    fn eval_active(s: &State, a: &Plan, t: f64) -> Cur {
        let Sample { tau, mut pos, mut look, mut roll, rate } = a.path.at(t - a.t0);
        if let Some(f) = s.fade.as_ref() {
            if f.plan == a.id {
                let u = ((t - f.t).max(0.0) / f.len).min(1.0);
                let w = 1.0 - u * u * (3.0 - 2.0 * u);
                if w > 0.0 {
                    pos = [pos[0] + f.dpos[0] * w, pos[1] + f.dpos[1] * w, pos[2] + f.dpos[2] * w];
                    look = pose::slerp_dir(look, f.look, w);
                    roll += f.droll * w;
                }
            }
        }
        Cur { tau, pos, look, roll, rate: clip(rate, RATE_LO, RATE_HI) }
    }

    fn fade_len(dpos: f64, dang: f64) -> f64 {
        let l = CLOCK_FADE_S.max((6.0 * dpos / ACC_MAX).sqrt()).max((6.0 * dang / ANG_ACC_MAX).sqrt());
        l.min(FADE_MAX_S)
    }

    /// (tau, pos, look, roll, rate, warm) the flown path has at t >= now.
    fn state_at(s: &State, now: f64, t: f64) -> (Cur, Option<Value>) {
        if let Some(a) = s.active.as_ref() {
            if t <= a.end {
                let mut c = Self::eval_active(s, a, t);
                if let Some(fo) = s.follow.as_ref() {
                    if fo.plan == a.id {
                        c.tau = s.tau + fo.r * (t - now);
                        c.rate = fo.r;
                    }
                }
                return (c, Some(a.path.ev.kp.value.clone()));
            }
            if now <= a.end {
                let e = a.path.at(a.end - a.t0);
                return (Cur { tau: e.tau + (t - a.end), pos: e.pos, look: e.look, roll: e.roll, rate: 1.0 }, None);
            }
        }
        (Cur { tau: s.tau + (t - now), pos: s.pos, look: s.look, roll: s.roll, rate: 1.0 }, None)
    }

    fn request(&mut self, now: f64, beat_s: f64, key: &Option<String>, song_s: Option<f64>, force: bool) {
        let s = self.s.as_ref().unwrap();
        let commit_end = s.active.as_ref().map(|a| a.commit_end).unwrap_or(now);
        if !force && s.active.is_some() {
            if let Some(at) = s.asked_t0 {
                if (at - commit_end).abs() < 1e-9 {
                    return;
                }
            }
        }
        let t0 = match s.active.as_ref() {
            Some(a) if !force => {
                if commit_end - now >= 0.5 * beat_s {
                    commit_end
                } else if a.end - now >= 2.0 * beat_s {
                    a.end
                } else {
                    now + beat_s
                }
            }
            _ => now + beat_s,
        };
        let (c0, warm) = Self::state_at(s, now, t0);
        let (cb, _) = Self::state_at(s, now, t0 - KNOT_DT);
        let (vel0, omega0) = knot_rates(cb.pos, cb.look, c0.pos, c0.look);
        let b0 = s.bl + s.b_off + (t0 - now) / beat_s;
        let (mut ht, mut hw) = match (key, song_s) {
            (Some(k), Some(ss)) => {
                let s0 = ss + (t0 - now);
                let (t, w) = self.hits_of_key(k).map(|h| h.between(s0, s0 + H_S)).unwrap_or_default();
                (t.iter().map(|x| x - s0).collect::<Vec<f64>>(), w)
            }
            _ => rhythm::grid_hits(b0, beat_s, H_S),
        };
        let mut kind: &'static str = if key.is_some() { "drums" } else { "grid" };
        if self.accents {
            kind = if key.is_some() { "accents" } else { "grid" };
            if key.is_none() || (ht.len() as f64) < H_S / 2.0 {
                let rec = self.live.as_ref().map(|l| l.recent(tclock::mono(), 8.0 * beat_s)).unwrap_or_default();
                let lv = rhythm::project_live(&rec, beat_s, t0 - now, H_S);
                if !lv.0.is_empty() {
                    ht = lv.0;
                    hw = lv.1;
                    kind = "live";
                } else if key.is_some() {
                    let g = rhythm::grid_hits(b0, beat_s, H_S);
                    ht = g.0;
                    hw = g.1;
                    kind = "grid";
                }
            }
            if Some(kind) != self.win_src {
                (self.log)(&format!("pilot: rhythm window source {kind} ({} hits / {:.0} s)", ht.len(), H_S));
                self.win_src = Some(kind);
            }
        }
        let recent: Vec<Value> = s.landed.iter().filter(|(_, _, t)| t0 - REPEAT_WINDOW_S <= *t && *t < t0)
            .map(|(u, f, t)| Value::Tuple(vec![Value::Int(*u), Value::Int(*f), Value::Float(t - t0)])).collect();
        let v3 = |v: V3| Value::Array(NdArray::from_f64(&v, &[3]));
        let state = Value::dict(vec![
            ("t0", Value::Float(t0)), ("b0", Value::Float(b0)), ("tau0", Value::Float(c0.tau)), ("pos0", v3(c0.pos)),
            ("look0", v3(c0.look)), ("rate0", Value::Float(c0.rate)), ("roll0", Value::Float(c0.roll)),
            ("bpm", Value::Float(60.0 / beat_s)), ("warm", warm.unwrap_or(Value::None)), ("vel0", v3(vel0)),
            ("omega0", v3(omega0)), ("now", Value::Float(now)), ("recent_landings", Value::List(recent)),
        ]);
        let n = ht.len();
        let msg = Value::dict(vec![
            ("kind", Value::str("replan")), ("state", state), ("now", Value::Float(now)), ("bpm", Value::Float(60.0 / beat_s)),
            ("hits_kind", Value::str(kind)),
            ("hits", Value::Tuple(vec![Value::Array(NdArray::from_f64(&ht, &[n])), Value::Array(NdArray::from_f32(&hw, &[n]))])),
        ]);
        self.send(msg);
        let s = self.s.as_mut().unwrap();
        s.out.push(Req { t0, beat_s, sent: now, stale: false });
        s.asked_t0 = Some(commit_end);
    }

    fn note_landings(s: &mut State, p: &Plan, now: f64) {
        let mut hist: Vec<(i64, i64, f64)> =
            s.landed.iter().cloned().filter(|h| h.2 < now && h.2 >= now - REPEAT_WINDOW_S - H_S).collect();
        hist.extend(p.landings.iter().filter(|(_, _, t)| p.t0 + t >= now).map(|(u, f, t)| (*u, *f, p.t0 + t)));
        s.landed = hist;
    }

    fn plan_from(&mut self, msg: &Value, t0: f64, beat_s: f64, now: f64, late: bool) -> Result<Plan, String> {
        let kp = KnotPath::from_value(msg.get("path").ok_or("plan without path")?)?;
        let ev = KnotEval::new(kp);
        let c = Self::commit_beats(beat_s) * beat_s;
        let (path, late_flag, commit_end) = if late {
            let d = now - t0;
            (FlownPath::retimed(ev, d, c), true, t0 + c)
        } else {
            (FlownPath::plain(ev), now > t0, t0 + c)
        };
        let lands: Vec<(i64, i64, f64)> = match msg.get("landings") {
            Some(Value::List(l)) | Some(Value::Tuple(l)) => l.iter().filter_map(|x| {
                let it = match x { Value::List(v) | Value::Tuple(v) => v, _ => return None };
                if it.len() != 3 {
                    return None;
                }
                let (u, f, t) = (it[0].as_f64()?, it[1].as_f64()?, it[2].as_f64()?);
                Some((u.trunc() as i64, f.trunc() as i64, if late { path.real_t(t) } else { t }))
            }).collect(),
            _ => vec![],
        };
        let source = match msg.get("source") { Some(Value::Str(x)) => x.clone(), Some(v) => format!("{v:?}"), None => "?".into() };
        let score = msg.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let hits = msg.get("hits").and_then(|v| v.as_f64()).map(|x| x.trunc() as i64).unwrap_or(0);
        let id = self.next_id;
        self.next_id += 1;
        let end = t0 + path.tt();
        Ok(Plan { id, t0, late: late_flag, commit_end, end, path, source, score, hits, landings: lands })
    }

    fn receive(&mut self, now: f64) {
        if self.cfg.tcp {
            let drops = self.link.as_ref().map(|l| l.drops()).unwrap_or(0);
            let gen = self.link_gen;
            let s = self.s.as_mut().unwrap();
            if s.link_seen != Some(gen) {
                s.link_seen = Some(gen);
                s.link_drops = drops;
            } else if drops != s.link_drops {
                s.link_drops = drops;
                s.out.clear();
                s.asked_t0 = None;
            }
        }
        let msgs = self.link.as_mut().map(|l| l.recv_all()).unwrap_or_default();
        for msg in msgs {
            if !self.link_ready {
                self.link_ready = true;
                for r in self.s.as_mut().unwrap().out.iter_mut() {
                    r.sent = now;
                }
            }
            if let Value::Str(_) = msg {
                self.s.as_mut().unwrap().ping = None;
                continue;
            }
            let (rec, auto) = {
                let s = self.s.as_mut().unwrap();
                if s.out.is_empty() {
                    continue;
                }
                let rec = s.out.remove(0);
                s.silent = false;
                if let Value::Dict(_) = msg {
                    if let Some(mf) = msg.get("model_fail") {
                        s.model_fail = Some(mf.as_f64().map(|x| x.trunc() as i64).unwrap_or(0));
                    }
                }
                (rec, s.auto)
            };
            if rec.stale || !matches!(msg, Value::Dict(_)) || !auto {
                continue;
            }
            if self.cfg.late_compress && now > rec.t0 {
                let d = now - rec.t0;
                let c = Self::commit_beats(rec.beat_s) * rec.beat_s;
                if c - d >= LATE_MIN_LEFT_S {
                    match self.plan_from(&msg, rec.t0, rec.beat_s, now, true) {
                        Ok(p) => {
                            let s = self.s.as_mut().unwrap();
                            let n = s.late_comp.unwrap_or(0) + 1;
                            s.late_comp = Some(n);
                            (self.log)(&format!("pilot: plan late by {:.0} ms, compressed to {:.2} s (x{:.2}, {} so far)",
                                                1000.0 * d, c - d, p.path.k(), n));
                            s.pending = Some(p);
                        }
                        Err(e) => (self.log)(&format!("pilot error: {e}")),
                    }
                    continue;
                }
            }
            {
                let s = self.s.as_mut().unwrap();
                if now > rec.t0 && s.active.as_ref().map(|a| a.end - now >= ON_TIME_KEEP_BEATS * rec.beat_s).unwrap_or(false) {
                    s.late_drop += 1;
                    if now - s.late_drop_log > 5.0 {
                        (self.log)(&format!("pilot: plan late by {:.0} ms, current plan kept ({} so far)",
                                            1000.0 * (now - rec.t0), s.late_drop));
                        s.late_drop_log = now;
                    }
                    s.asked_t0 = None;
                    continue;
                }
                if now - rec.t0 > rec.beat_s.max(LATE_MAX_S) {
                    s.late += 1;
                    if now - s.late_log > 5.0 {
                        (self.log)(&format!("pilot: plan late by {:.0} ms, dropped ({} so far)", 1000.0 * (now - rec.t0), s.late));
                        s.late_log = now;
                    }
                    continue;
                }
            }
            match self.plan_from(&msg, rec.t0, rec.beat_s, now, false) {
                Ok(p) => self.s.as_mut().unwrap().pending = Some(p),
                Err(e) => (self.log)(&format!("pilot error: {e}")),
            }
        }
    }

    fn silent_after(beat_s: f64) -> f64 {
        let budget = 0.35f64.min(0.75 * beat_s);
        (SILENT_BEATS * beat_s).max(SILENT_BUDGET_X * budget).max(SILENT_MIN_S)
    }

    fn ping_after(beat_s: f64) -> f64 {
        PING_MIN_S.max(SILENT_BUDGET_X * 0.35f64.min(0.75 * beat_s))
    }

    fn respawn(&mut self, now: f64, why: &str) {
        self.s.as_mut().unwrap().respawn_at = now;
        (self.log)(&format!("pilot: respawn planner ({why})"));
        self.close();
        self.open_link();
        let (gen, eofs) = (self.link_gen, self.link.as_ref().map(|l| l.eofs()).unwrap_or(0));
        let s = self.s.as_mut().unwrap();
        s.link_obj = Some(gen);
        s.link_t = now;
        s.link_eofs = eofs;
        s.out.clear();
        s.asked_t0 = None;
        s.silent = false;
        s.ping = None;
        s.dead_log = None;
    }

    /// fix wave 2: a planner is DEAD only on evidence (process exited, link closed, ping unanswered, or no first reply
    /// STARTUP_S after start) -> respawn at most once per RESPAWN_S; a SLOW reply is only logged. TCP: only the latter.
    fn watch(&mut self, now: f64, beat_s: f64) {
        let gen = self.link_gen;
        {
            let eofs = self.link.as_ref().map(|l| l.eofs()).unwrap_or(0);
            let s = self.s.as_mut().unwrap();
            if s.link_obj != Some(gen) {
                s.link_obj = Some(gen);
                s.link_t = now;
                s.link_eofs = eofs;
                s.ping = None;
            }
        }
        if !self.cfg.tcp {
            let exit = self.link.as_mut().and_then(|l| l.proc_exit());
            let eofs = self.link.as_ref().map(|l| l.eofs()).unwrap_or(0);
            let ready = self.link_ready;
            let why = {
                let s = self.s.as_ref().unwrap();
                if let Some(rc) = exit {
                    Some(format!("planner process exited ({rc})"))
                } else if eofs != s.link_eofs {
                    Some("planner link closed".to_string())
                } else if !ready {
                    if now - s.link_t > STARTUP_S { Some(format!("no reply {STARTUP_S:.0} s after start")) } else { None }
                } else if let (Some(p), true) = (s.ping, s.out.is_empty()) {
                    if now - p > Self::ping_after(beat_s) { Some(format!("ping unanswered {} s", f(now - p, 1))) } else { None }
                } else {
                    None
                }
            };
            if let Some(why) = why {
                let s = self.s.as_mut().unwrap();
                if now - s.respawn_at >= RESPAWN_S {
                    self.respawn(now, &why);
                } else if s.dead_log.as_deref() != Some(why.as_str()) {
                    (self.log)(&format!("pilot: planner dead ({why}), respawn in {} s", f(RESPAWN_S - (now - s.respawn_at), 0)));
                    s.dead_log = Some(why);
                }
                return;
            }
            let send_ping = {
                let s = self.s.as_ref().unwrap();
                ready && s.ping.is_none() && s.out.is_empty() && now - s.ping_last >= PING_EVERY_S
            };
            if send_ping {
                self.send(Value::dict(vec![("kind", Value::str("ping"))]));
                let s = self.s.as_mut().unwrap();
                s.ping = Some(now);
                s.ping_last = now;
            }
        }
        if !self.link_ready {
            return;
        }
        let s = self.s.as_mut().unwrap();
        let fresh = s.out.iter().find(|r| !r.stale);
        let fr = match fresh { None => return, Some(f) => f };
        if now <= fr.t0.max(fr.sent + Self::silent_after(beat_s)) {
            return;
        }
        if !s.silent {
            s.silent = true;
            (self.log)(&format!("pilot: planner slow (> {:.2} s), flying the last plan out / coasting, still waiting",
                                Self::silent_after(beat_s)));
        }
    }

    // ---------------------------------------------------------------- frame
    pub fn step(&mut self, host: &mut dyn Host, inp: &Inputs, dt: f64) {
        let (now, beat_s, jump) = {
            let s = self.s.as_mut().unwrap();
            s.now += dt;
            let mut bpm = inp.beat_bpm;
            if !(bpm >= 40.0) {
                bpm = 120.0;
            }
            s.bpm = bpm;
            let jump = Self::advance_beat(s, inp.beat_count, dt, bpm);
            (s.now, 60.0 / bpm, jump)
        };
        let (key, song_s, changed, loading) = match self.song(&inp.song) {
            Err(()) => (None, None, false, true),
            Ok(k) => {
                let s = self.s.as_mut().unwrap();
                let (key, ss) = match k { Some((a, b)) => (Some(a), Some(b)), None => (None, None) };
                let changed = key != s.song_key;
                s.song_key = key.clone();
                s.song_s = ss;
                (key, ss, changed, false)
            }
        };
        if self.link.is_none() {
            self.open_link();
        }
        self.receive(now);
        if !self.s.as_ref().unwrap().auto {
            host.render("u_bh_auto", &[0.0]);
            self.debug(now, "off", false);
            return;
        }
        if !self.s.as_ref().unwrap().read_done {
            self.read_state(host);
        }
        let r_max = self.world.cam_r_max();
        let s = self.s.as_mut().unwrap();
        let mut force = false;
        if changed || jump {
            Self::drop_plans(s, if key.is_some() { "keep" } else { "commit" });
            force = key.is_some();
        }
        let prev_tau = s.tau;
        if let Some(a) = s.active.as_ref() {
            if now > a.end {
                let c = Self::eval_active(s, a, a.end);
                s.tau = c.tau + (now - a.end - dt) * c.rate;
                s.pos = c.pos;
                s.look = c.look;
                s.roll = c.roll;
                s.rate = c.rate;
                s.active = None;
            }
        }
        let mut cur = Self::flown(s, now, dt);
        let splice = s.pending.as_ref().map(|p| now >= p.t0).unwrap_or(false);
        if splice {
            let p = s.pending.take().unwrap();
            let e = p.path.at(now - p.t0);
            let dpos = pose::sub(cur.pos, e.pos);
            s.fade = Some(Fade { plan: p.id, t: now, dpos, look: cur.look, droll: cur.roll - e.roll,
                                 len: Self::fade_len(norm3(dpos), pose::angle(cur.look, e.look)) });
            s.plans += 1;
            Self::note_landings(s, &p, now);
            let late = p.late || now - p.t0 > dt + 1e-9;
            if late && ((cur.tau - e.tau).abs() > FOLLOW_EPS || (cur.rate.max(1e-9) / e.rate.max(1e-9)).ln().abs() > 1e-3) {
                s.follow = Some(Follow { plan: p.id, r: clip(cur.rate, RATE_LO, RATE_HI) });
            }
            s.active = Some(p);
            cur = Self::flown(s, now, dt);
        }
        let a_id = s.active.as_ref().map(|a| a.id);
        if s.follow.as_ref().map(|f| Some(f.plan) != a_id).unwrap_or(false) {
            s.follow = None;
        }
        if let Some(fo) = s.follow.as_mut() {
            let gap = cur.tau - (prev_tau + fo.r * dt);
            let r_tgt = clip(cur.rate + gap / FOLLOW_TAU, RATE_LO, RATE_HI);
            let step = SEESAW * dt;
            let lr = fo.r.ln();
            let lr = r_tgt.ln().max(lr - step).min(lr + step);
            let r_pub = clip(lr.exp(), RATE_LO, RATE_HI);
            let tau_f = prev_tau + r_pub * dt;
            fo.r = r_pub;
            if (cur.tau - tau_f).abs() < FOLLOW_EPS * 1f64.max(r_pub) && (r_pub / cur.rate.max(1e-9)).ln().abs() < 0.02 {
                s.follow = None;
            } else {
                cur.tau = tau_f;
                cur.rate = r_pub;
            }
        }
        cur.tau = cur.tau.max(prev_tau + RATE_LO * dt).min(prev_tau + RATE_HI * dt);
        if let Some(r) = r_max {
            cur.pos = Self::cap(cur.pos, r);
        }
        s.tau = cur.tau;
        s.pos = cur.pos;
        s.look = cur.look;
        s.roll = cur.roll;
        s.rate = cur.rate;
        if !loading {
            self.watch(now, beat_s);
            let s = self.s.as_ref().unwrap();
            if s.pending.is_none() && !s.out.iter().any(|r| !r.stale) {
                self.request(now, beat_s, &key, song_s, force);
            }
        }
        self.publish(host);
        self.track(host, now);
        let src = self.s.as_ref().unwrap().active.as_ref().map(|a| a.source.clone());
        self.debug(now, src.as_deref().unwrap_or("coast"), src.is_some());
    }

    /// the camera ceiling around the hole (E.CAM_R_MAX, hole at the origin)
    fn cap(p: V3, r_max: f64) -> V3 {
        let n = norm3(p);
        if n > r_max { [p[0] * (r_max / n), p[1] * (r_max / n), p[2] * (r_max / n)] } else { p }
    }

    fn flown(s: &State, now: f64, dt: f64) -> Cur {
        if let Some(a) = s.active.as_ref() {
            return Self::eval_active(s, a, now);
        }
        let (w, r) = ease_step(clip(s.rate, RATE_LO, RATE_HI), 1.0, dt);
        Cur { tau: s.tau + w, pos: s.pos, look: s.look, roll: s.roll, rate: r }
    }

    fn d_look(&self, pos: V3, look: V3, tau: f64) -> f64 {
        let t = py_mod(tau, self.cycle_s) / self.world.tu_s();
        let cone_cos = 24.0f64.to_radians().cos();
        let mut best: Option<f64> = None;
        for &i in &self.bodies {
            let b = self.world.body_calc(i, t);
            let c = [b[0] - pos[0], b[1] - pos[1], b[2] - pos[2]];
            let dist = norm3(c);
            if dist < 1e-9 {
                continue;
            }
            let along = dot3(c, look);
            if along <= 0.0 || (along < cone_cos * dist && (dist * dist - along * along).max(0.0).sqrt() > self.radii[&i]) {
                continue;
            }
            if best.map(|b| along < b).unwrap_or(true) {
                best = Some(along);
            }
        }
        clip(best.unwrap_or(1.0), 0.011, self.world.cam_d_max())
    }

    fn publish(&mut self, host: &mut dyn Host) {
        let s = self.s.as_ref().unwrap();
        let mut pos = s.pos;
        let look = pose::unit(s.look);
        if let Some(r) = self.world.cam_r_max() {
            pos = Self::cap(pos, r);
        }
        let q = pose::look_at_quat(look, s.roll);
        let d = self.d_look(pos, look, s.tau);
        let ctr = [pos[0] + look[0] * d, pos[1] + look[1] * d, pos[2] + look[2] * d];
        host.render("u_bh_auto", &[1.0]);
        host.render("u_bh_cam_q", &q);
        host.render("u_bh_cam_d", &[d]);
        host.render("u_bh_ctr", &ctr);
        host.render("u_bh_lock", &[0.0]);
        host.render("u_bh_speed", &[BASE_SLIDER]);
        let cyc_us = (self.cycle_s * 1e6).round_ties_even() as i64;
        let mut us = (py_mod(s.tau, self.cycle_s) * 1e6).round_ties_even() as i64;
        if us >= cyc_us {
            us -= cyc_us;
        }
        let (sec, us) = (us.div_euclid(1_000_000), us.rem_euclid(1_000_000));
        let (ms, us) = (us.div_euclid(1000), us.rem_euclid(1000));
        let (mn, sec) = (sec.div_euclid(60), sec.rem_euclid(60));
        let (hr, mn) = (mn.div_euclid(60), mn.rem_euclid(60));
        host.render("u_bh_tset", &[hr as f64, mn as f64, sec as f64, ms as f64]);
        host.render("u_bh_tset2", &[us as f64, 1.0]);
        if self.cfg.flight_log.is_some() {
            self.flight_log(pos, look, d);
        }
    }

    // ---------------------------------------------------------------- flight log (desktop)
    /// while ~/bin/rec-pixel records: <recording>.flight.jsonl, one line per frame + one per change of the landings.
    fn flight_log(&mut self, pos: V3, look: V3, d: f64) {
        let (pidf, curf) = self.cfg.flight_log.clone().unwrap();
        let r: Result<(), String> = (|| {
            let s = self.s.as_mut().unwrap();
            let fl = s.flog.get_or_insert(Flog { chk: 0.0, fh: None, path: None, landed: None });
            let mono = tclock::mono();
            if mono - fl.chk >= 1.0 {
                fl.chk = mono;
                let path: Option<String> = (|| {
                    let pid: i32 = std::fs::read_to_string(&pidf).ok()?.trim().parse().ok()?;
                    if unsafe { libc::kill(pid, 0) } != 0 {
                        return None;
                    }
                    Some(std::fs::read_to_string(&curf).ok()?.trim().to_string() + ".flight.jsonl")
                })();
                if path != fl.path {
                    fl.fh = None;
                    fl.fh = match path.as_ref() {
                        Some(p) => Some(std::fs::OpenOptions::new().create(true).append(true).open(p)
                            .map_err(|e| crate::live::py_oserr(&e, p))?),
                        None => None,
                    };
                    fl.path = path;
                    fl.landed = None;
                }
            }
            if fl.fh.is_none() {
                return Ok(());
            }
            let mut out = String::new();
            if fl.landed.as_ref() != Some(&s.landed) {
                fl.landed = Some(s.landed.clone());
                let rows: Vec<String> = s.landed.iter().map(|(u, f, t)| format!("[{u}, {f}, {}]", pyrepr(*t))).collect();
                out += &format!("{{\"k\": \"landed\", \"now\": {}, \"rows\": [{}]}}\n", pyrepr(s.now), rows.join(", "));
            }
            let v3 = |v: V3| format!("[{}, {}, {}]", pyrepr(v[0]), pyrepr(v[1]), pyrepr(v[2]));
            out += &format!(
                "{{\"k\": \"f\", \"wall\": {}, \"now\": {}, \"song\": {}, \"song_s\": {}, \"tau\": {}, \"rate\": {}, \"pos\": {}, \"look\": {}, \"d\": {}, \"roll\": {}}}\n",
                pyrepr(tclock::wall()), pyrepr(s.now), s.song_key.as_deref().map(json_str).unwrap_or_else(|| "null".into()),
                s.song_s.map(pyrepr).unwrap_or_else(|| "null".into()), pyrepr(s.tau), pyrepr(s.rate), v3(pos), v3(look),
                pyrepr(d), pyrepr(s.roll));
            fl.fh.as_mut().unwrap().write_all(out.as_bytes()).map_err(|e| crate::live::py_oserr(&e, ""))?;
            Ok(())
        })();
        if let Err(e) = r {
            let s = self.s.as_mut().unwrap();
            if !s.flog_err {
                s.flog_err = true;
                (self.log)(&format!("pilot: flight log off ({e})"));
            }
        }
    }

    // ---------------------------------------------------------------- tracking check (desktop)
    fn shader_pose(&self, rows: &Rows) -> Option<(f64, V3, V3)> {
        if rows.h < 1 || rows.w < 15 || rows.px.len() < 15 {
            return None;
        }
        let a = &rows.px;
        let q = a[0];
        if q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] < 1e-6 {
            return None;
        }
        let q = pose::qnorm(q);
        let d = a[1][3].exp().max(0.01).min(self.world.cam_d_max());
        let (clk, w10, w11) = (a[2], a[10], a[11]);
        let t = clk[0] * 60.0 + clk[1] + w10[0] * 3600.0 + w10[1] * 60.0 + w10[2] + w10[3] * 1e-3 + w11[0] * 1e-6;
        let c14 = a[14];
        let ctr = if c14[3] > 0.5 { [c14[0], c14[1], c14[2]] } else { [0.0; 3] };
        let cp = pose::cam_pos(q, d);
        Some((t, [ctr[0] + cp[0], ctr[1] + cp[1], ctr[2] + cp[2]], pose::cam_view(q)))
    }

    /// every TRACK_S: shown (the shader's state readback) vs sent (what was published) vs the plan's own pose / clock.
    fn track(&mut self, host: &mut dyn Host, now: f64) {
        if self.cfg.track_s <= 0.0 {
            return;
        }
        let cyc = self.cycle_s;
        let r_max = self.world.cam_r_max();
        let s = self.s.as_mut().unwrap();
        let mut pos_s = s.pos;
        if let Some(r) = r_max {
            if norm3(pos_s) > r {
                let n = norm3(pos_s);
                pos_s = [pos_s[0] * (r / n), pos_s[1] * (r / n), pos_s[2] * (r / n)];
            }
        }
        let mut rec = TrackRec { tau: py_mod(s.tau, cyc), pos: pos_s, look: pose::unit(s.look), plan: None,
                                 follow: s.follow.is_some() as i64, cap: 0, fade: 0 };
        if let Some(a) = s.active.as_ref() {
            let e = a.path.at(now - a.t0);
            rec.plan = Some((py_mod(e.tau, cyc), e.pos, pose::unit(e.look)));
            rec.cap = r_max.map(|r| norm3(e.pos) > r).unwrap_or(false) as i64;
            rec.fade = s.fade.as_ref().map(|f| f.plan == a.id && now - f.t < f.len).unwrap_or(false) as i64;
        }
        s.track_hist.push_back(rec);
        while s.track_hist.len() > TRACK_HIST {
            s.track_hist.pop_front();
        }
        if now - s.track_t.unwrap_or(-1e9) < self.cfg.track_s {
            return;
        }
        s.track_t = Some(now);
        let rows = match host.read_rows(1) {
            None | Some(Ok(None)) => return,
            Some(Err(e)) => {
                (self.log)(&format!("pilot: track readback failed: {e}"));
                return;
            }
            Some(Ok(Some(r))) => r,
        };
        let (t_sh, pos_sh, look_sh) = match self.shader_pose(&rows) { Some(g) => g, None => return };
        let cdiff = |x: f64, y: f64| { let d = py_mod(x - y, cyc); if d > 0.5 * cyc { d - cyc } else { d } };
        let h = &self.s.as_ref().unwrap().track_hist;
        let mut k = 0;
        for i in 1..h.len() {
            if cdiff(t_sh, h[i].tau).abs() < cdiff(t_sh, h[k].tau).abs() {
                k = i;
            }
        }
        let m = &h[k];
        let lag = h.len() - 1 - k;
        let mut line = format!("pilot: track shown-vs-sent dtau={}s dpos={} dlook={}deg lag={lag}f",
                               fsign(cdiff(t_sh, m.tau), 3), f(norm3(pose::sub(pos_sh, m.pos)), 4),
                               f(pose::angle(look_sh, m.look).to_degrees(), 2));
        match m.plan {
            None => line += " | sent-vs-plan: coasting (no plan)",
            Some((ptau, ppos, plook)) => {
                let (mut shift, mut who) = (0.0f64, -1i64);
                if cdiff(m.tau, ptau).abs() > 1e-6 {
                    let tu = self.world.tu_s();
                    for &i in &self.bodies {
                        let b1 = self.world.body_calc(i, m.tau / tu);
                        let b0 = self.world.body_calc(i, ptau / tu);
                        let r = norm3([b1[0] - b0[0], b1[1] - b0[1], b1[2] - b0[2]]) / self.radii[&i].max(1e-9);
                        if r > shift {
                            shift = r;
                            who = i as i64;
                        }
                    }
                }
                line += &format!(" | sent-vs-plan dtau={}s shift={}R(body {who}) dpos={} dlook={}deg follow={} fade={} cap={}",
                                 fsign(cdiff(m.tau, ptau), 3), f(shift, 2), f(norm3(pose::sub(m.pos, ppos)), 4),
                                 f(pose::angle(m.look, plook).to_degrees(), 2), m.follow, m.fade, m.cap);
            }
        }
        (self.log)(&line);
    }

    // ---------------------------------------------------------------- debug status file (desktop)
    fn debug(&mut self, now: f64, source: &str, with_plan: bool) {
        let path = match self.cfg.debug_file.clone() { Some(p) => p, None => return };
        let s = self.s.as_mut().unwrap();
        if now - s.debug_t < DEBUG_S {
            return;
        }
        s.debug_t = now;
        let a = if with_plan { s.active.as_ref() } else { None };
        let mut line = format!(
            "pilot auto {} src {source} score {} landed {} tau {} rate {} bpm {} plans {} late {} silent {} song {}",
            s.auto as i64, f(a.map(|a| a.score).unwrap_or(0.0), 2), a.map(|a| a.hits).unwrap_or(0), f(s.tau, 3),
            f(s.rate, 3), f(s.bpm, 1), s.plans, s.late, s.silent as i64,
            s.song_key.as_deref().map(rhythm::basename).unwrap_or("-"));
        if self.rhythm.is_some() {
            let r = match s.song_key.as_ref() {
                Some(k) => self.src.lock().unwrap().get(k).copied().unwrap_or("row"),
                None => "grid",
            };
            line += &format!(" rhythm {r}");
        }
        if let Some(mf) = s.model_fail {
            line += &format!(" model_fail {mf}");
        }
        if let Some(lc) = s.late_comp {
            line += &format!(" late_comp {lc}");
        }
        if self.accents {
            if let Some(w) = self.win_src {
                line += &format!(" win {w}");
            }
        }
        line += "\n";
        let _ = std::fs::write(&path, line);
    }
}

/// f"{x:+.Nf}"
fn fsign(x: f64, p: usize) -> String {
    let t = crate::pyfmt::f(x, p);
    if t.starts_with('-') || x.is_nan() { t } else { format!("+{t}") }
}

/// Python repr(float) (json.dumps of a float): shortest round-trip digits, exponent form outside 1e-4 <= |x| < 1e16.
pub fn pyrepr(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let e = format!("{x:e}");
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let (neg, mant) = if let Some(m) = mant.strip_prefix('-') { (true, m) } else { (false, mant) };
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let sign = if neg { "-" } else { "" };
    if exp < -4 || exp >= 16 {
        let m = if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits.clone() };
        return format!("{sign}{m}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    }
    let n = digits.len() as i32;
    if exp >= 0 {
        if n <= exp + 1 {
            format!("{sign}{}{}.0", digits, "0".repeat((exp + 1 - n) as usize))
        } else {
            format!("{sign}{}.{}", &digits[..(exp + 1) as usize], &digits[(exp + 1) as usize..])
        }
    } else {
        format!("{sign}0.{}{}", "0".repeat((-exp - 1) as usize), digits)
    }
}

/// json.dumps of a str (ensure_ascii: non-ASCII as \uXXXX, surrogate pairs above the BMP).
pub fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o += "\\\"",
            '\\' => o += "\\\\",
            '\n' => o += "\\n",
            '\r' => o += "\\r",
            '\t' => o += "\\t",
            '\u{8}' => o += "\\b",
            '\u{c}' => o += "\\f",
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut b = [0u16; 2];
                for u in c.encode_utf16(&mut b) {
                    o += &format!("\\u{:04x}", u);
                }
            }
            c => o.push(c),
        }
    }
    o.push('"');
    o
}
