//! The executor: snapshot + song -> (worker thread) plans -> the virtual pad every frame. Always on; off only in the
//! MANUAL cockpit (snap.manual), back on (replan at once) when the user leaves it. preempt() = RESCUE's hook (step 2):
//! the plan is dropped in the same call, no finishing moves.
use crate::lights::{LightOut, Lights};
use crate::model::*;
use crate::music::Music;
use crate::plan::{self, Budget, ComboMem, Plan, Rep, Req, Seed};
use crate::events::{self as ev_mod, Open};
use crate::snap::Snap;
use pilot_core::live::LiveAccents;
use pilot_core::rhythm::RhythmCfg;
use pilot_core::Log;
use std::io::Write;
use std::sync::mpsc;

fn nose_dbg() -> bool { std::env::var("RINGBOX_PILOT_NOSEDBG").map(|v| v == "1").unwrap_or(false) }

pub struct Cfg {
    pub rhythm: RhythmCfg,
    /// winners log dir (stage-2 labels), None = off
    pub labels_dir: Option<String>,
    pub log: Log,
    /// false = plan inside tick (tests: deterministic)
    pub threaded: bool,
    pub replan_s: f64,
    pub budget: Budget,
    /// silent REPLAY packs (features_v2) when no music is heard; None = off
    pub replay_dir: Option<String>,
}

pub struct Out {
    /// None = the pilot does not fly (manual cockpit / preempted): the host sends no xb_auto
    pub pad: Option<Pad>,
    pub lights: LightOut,
    pub plan_age: f64,
}

struct Worker {
    tx: mpsc::Sender<Req>,
    rx: mpsc::Receiver<Rep>,
}

pub struct Autopilot {
    cfg: Cfg,
    music: Music,
    lights: Lights,
    plan: Option<Plan>,
    seeds: Vec<Seed>,
    worker: Option<Worker>,
    pending: Option<u64>,
    next_id: u64,
    last_req: f64,
    was_manual: bool,
    preempted: bool,
    pub last_summary: String,
    pub plans: u64,
    /// every reply's label (tests read them; the log file gets them too)
    pub keep_labels: bool,
    pub labels: Vec<serde_json::Value>,
    rec: Vec<Frame>,
    fired: Vec<(f64, f64)>,
    last_eval: f64,
    had_ship: bool,
    last_t: f64,
    pub stats: Stats,
    /// COMBO: cumulative thrust delta-v the pilot has given the ship (the pad's thrust x sim time), the last pad's thrust
    dv_cum: f64,
    last_thrust: f64,
    /// the realized CLOSE detector (last 3 frames: t, ship x, nose, bodies) + events waiting for their +-20 ms hits
    near: Vec<(f64, V3, V3, Vec<(V3, f64, bool)>)>,
    pend: Vec<(f64, usize, f64, bool)>,
    recent_hits: Vec<(f64, f64)>,
    /// the combo memory handed to the planner (a star pass flown, its combo still open)
    mem: Option<(ComboMem, f64)>,
    /// star pass times already counted as a PLANNED combo
    counted: Vec<f64>,
    /// FATIGUE memory (realized, frame by frame): one pass detector per body, the passes flown (abs t, body, close_w)
    pass_det: std::collections::HashMap<String, ev_mod::PassDet>,
    passes: Vec<(f64, String, f64)>,
    /// TWO JOBS watching-fatigue memory (look target identity -> s watched), realized frame by frame
    watch: std::collections::BTreeMap<String, f64>,
    last_dt: f64,
}

/// body `name`'s fatigue at abs time t from the realized pass memory
fn mem_fatigue(passes: &[(f64, String, f64)], name: &str, t: f64) -> f64 {
    passes.iter().filter(|p| p.1 == name && p.0 < t - 0.05).map(|p| p.2.min(1.0) * (-(t - p.0) / ev_mod::FATIGUE_COOL_S).exp()).sum()
}

/// one recorded frame of the REAL flight (what the world did, not what the plan said); dv = cumulative thrust delta-v
struct Frame { t: f64, x: V3, fw: V3, dv: f64, bodies: Vec<(String, V3, f64, f64, bool)> }

/// the realized show, scored with the same events + reward as the planner (headless evidence, stage-2 outcome)
#[derive(Default, Debug, Clone)]
pub struct Stats {
    pub flown_s: f64,
    pub manual_s: f64,
    pub hits: usize,
    pub hits_landed: usize,
    pub landed: f64,
    pub wrecks: usize,
    pub kinds: std::collections::BTreeMap<String, usize>,
    /// (hit time, event kind, body, other body, event weight, distance / angle) of every landed hit
    pub log: Vec<(f64, String, String, String, f64, f64)>,
    /// closest surface distance per evaluated span
    pub near: Vec<f64>,
    /// the ship's mean distance from the star per evaluated span (the STAGE fix's evidence)
    pub r_star: Vec<f64>,
    /// every realized event (abs time, kind, weight, body, cumulative thrust delta-v there): a control song's hits can
    /// be scored against the same flight; the combo reachability is read from it
    pub events: Vec<(f64, &'static str, f64, String, f64)>,
    /// COMBO (realized): star CLOSE passes, those on a hit, combos the adopted plans flew into (distinct star passes;
    /// their halves on a hit), combos FLOWN (star time, gap s, link delta-v, q, bonus, halves on a hit), the open one
    pub sun_passes: usize,
    pub sun_landed: usize,
    pub combos_planned: usize,
    pub combos_planned_q: Vec<f64>,
    pub combos_planned_beats: Vec<u32>,
    pub combos: Vec<(f64, f64, f64, f64, f64, u32)>,
    pub combo_bonus: f64,
    real_open: Option<Open>,
    /// FATIGUE (realized): passes per body, the cost those passes booked, the highest fatigue met,
    /// log (t, body, close_w, F before it, worth m)
    pub fat_passes: std::collections::BTreeMap<String, usize>,
    pub fat_cost: f64,
    pub fat_max: f64,
    pub fat_log: Vec<(f64, String, f64, f64, f64)>,
    /// TWO JOBS (realized, s of flight): look time measured, the look factor's integral; rank 1 (team at work) / rank 2
    /// (swap window, alignment) available, in the cockpit cone (team: any member; two-body targets: both), framed
    /// (q >= 0.25); the nose on the sun (the sun in the cockpit cone), all and outside big burns (thrust >= 0.75 su/su^2
    /// or boost)
    pub look: LookStats,
}

#[derive(Default, Debug, Clone)]
pub struct LookStats {
    pub s: f64,
    pub l_sum: f64,
    pub r1_s: f64,
    pub r1_cone_s: f64,
    pub r1_frame_s: f64,
    pub r2_s: f64,
    pub r2_cone_s: f64,
    pub r2_frame_s: f64,
    pub sun_cone_s: f64,
    /// the nose AIMED at the sun (within 10 deg + its radius), all / outside big burns
    pub sun_aim_s: f64,
    pub sun_aim_noburn_s: f64,
    /// the SUN is what the nose looks at: the body nearest the view centre, within 10 deg + its radius (a moon in front
    /// of the sun = the moon), all / outside big burns
    pub sun_front_s: f64,
    pub sun_front_noburn_s: f64,
    pub noburn_s: f64,
    pub sun_cone_noburn_s: f64,
    /// s with the best-framed target of each identity (what the nose spent its time on)
    pub best: std::collections::BTreeMap<String, f64>,
    pub watch_max: f64,
    /// the ship's speed relative to the star per flying frame (su / su: the parking check)
    pub speed: Vec<f64>,
}

impl LookStats {
    pub fn json(&self) -> serde_json::Value {
        let r = |x: f64| (x * 1e4).round() / 1e4;
        let sh = |x: f64, of: f64| if of > 0.0 { r(x / of) } else { f64::NAN };
        serde_json::json!({"s": r(self.s), "factor_mean": sh(self.l_sum, self.s),
            "r1_avail": sh(self.r1_s, self.s), "r1_cone": sh(self.r1_cone_s, self.s), "r1_frame": sh(self.r1_frame_s, self.s),
            "r1_cone_when_avail": sh(self.r1_cone_s, self.r1_s),
            "r2_avail": sh(self.r2_s, self.s), "r2_cone": sh(self.r2_cone_s, self.s), "r2_frame": sh(self.r2_frame_s, self.s),
            "r2_cone_when_avail": sh(self.r2_cone_s, self.r2_s),
            "sun_cone": sh(self.sun_cone_s, self.s), "sun_cone_noburn": sh(self.sun_cone_noburn_s, self.noburn_s),
            "sun_aim": sh(self.sun_aim_s, self.s), "sun_aim_noburn": sh(self.sun_aim_noburn_s, self.noburn_s),
            "sun_front": sh(self.sun_front_s, self.s), "sun_front_noburn": sh(self.sun_front_noburn_s, self.noburn_s),
            "noburn_share": sh(self.noburn_s, self.s), "watch_max": r(self.watch_max),
            "speed_median": r({ let mut v = self.speed.clone(); v.sort_by(|a, b| a.partial_cmp(b).unwrap()); if v.is_empty() { f64::NAN } else { v[v.len() / 2] } }),
            "best": self.best.iter().map(|(k, v)| (k.clone(), serde_json::json!(sh(*v, self.s)))).collect::<serde_json::Map<_, _>>()})
    }
}

/// is a target in the cockpit cone from x along fw (team: any member, two-body: every member; ring: the ray in band)
fn in_cone(tg: &crate::look::Tgt, tr: &crate::predict::Track, x: V3, fw: V3) -> bool {
    if tg.ring { return crate::look::frame(tg, tr, 0, x, fw).1 > 0.5; }
    let one = |m: &crate::look::Member| {
        let p = match &m.pos { crate::look::Pos::Body(k) => tr.p(0, *k), crate::look::Pos::Own(v) => v[0] };
        let to = sub(p, x);
        let rho = (m.r / norm(to).max(m.r)).min(1.0).asin();
        angle(fw, to) <= ev_mod::CONE + rho
    };
    if tg.all { tg.mem.iter().all(one) } else { tg.mem.iter().any(one) }
}

impl Stats {
    pub fn json(&self) -> serde_json::Value {
        let r = |x: f64| (x * 1e4).round() / 1e4;
        let near_min = self.near.iter().cloned().fold(f64::INFINITY, f64::min);
        let mut v = self.near.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let near_med = if v.is_empty() { f64::NAN } else { v[v.len() / 2] };
        let mut rs = self.r_star.clone();
        rs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let r_med = if rs.is_empty() { f64::NAN } else { rs[rs.len() / 2] };
        let r_max = rs.last().copied().unwrap_or(f64::NAN);
        let r_last = self.r_star.last().copied().unwrap_or(f64::NAN);
        serde_json::json!({"flown_s": r(self.flown_s), "manual_s": r(self.manual_s), "hits": self.hits, "hits_landed": self.hits_landed,
            "landed": r(self.landed), "lost": self.wrecks, "kinds": self.kinds,
            "near_min": r(near_min), "near_median": r(near_med),
            "r_median": r(r_med), "r_max": r(r_max), "r_last": r(r_last),
            "events": self.events.iter().map(|(t, k, w, b, dv)| serde_json::json!([r(*t), k, r(*w), b, r(*dv)])).collect::<Vec<_>>(),
            "combo": {"sun_passes": self.sun_passes, "sun_landed": self.sun_landed, "planned": self.combos_planned,
                      "planned_q_mean": r(mean(&self.combos_planned_q)),
                      "planned_on_beat": self.combos_planned_beats.iter().filter(|b| **b > 0).count(),
                      "flown": self.combos.len(), "bonus": r(self.combo_bonus),
                      "flown_on_beat": self.combos.iter().filter(|c| c.5 > 0).count(),
                      "beat_bonus_share": r(if self.combo_bonus > 0.0 { self.combos.iter().map(|c| c.4 * (1.0 - ev_mod::COMBO_BEAT_BONUS.powi(-(c.5 as i32)))).sum::<f64>() / self.combo_bonus } else { 0.0 }),
                      "gap_mean": r(mean(&self.combos.iter().map(|c| c.1).collect::<Vec<_>>())),
                      "link_dv": self.combos.iter().map(|c| r(c.2)).collect::<Vec<_>>(),
                      "flown_log": self.combos.iter().map(|c| serde_json::json!([r(c.0), r(c.1), r(c.2), r(c.3), r(c.4), c.5])).collect::<Vec<_>>()},
            "look": self.look.json(),
            "fatigue": {"passes": self.fat_passes, "cost": r(self.fat_cost), "f_max": r(self.fat_max),
                        "log": self.fat_log.iter().map(|(t, b, w, f, m)| serde_json::json!([r(*t), b, r(*w), r(*f), r(*m)])).collect::<Vec<_>>()},
            "landed_log": self.log.iter().map(|(t, k, a, b, w, d)| serde_json::json!([r(*t), k, a, b, r(*w), r(*d)])).collect::<Vec<_>>()})
    }
}

fn mean(v: &[f64]) -> f64 { if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 } }

fn civil(days: i64) -> (i64, i64, i64) {
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + if m <= 2 { 1 } else { 0 }, m, d)
}

fn write_label(dir: &str, v: &serde_json::Value) {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    let (y, m, d) = civil(secs.div_euclid(86400));
    let _ = std::fs::create_dir_all(dir);
    let p = format!("{dir}/{y:04}{m:02}{d:02}.jsonl");
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
        let mut v = v.clone();
        v["wall"] = serde_json::json!(secs);
        let _ = writeln!(f, "{}", v);
    }
}

impl Autopilot {
    pub fn new(cfg: Cfg, live: Option<LiveAccents>) -> Autopilot {
        let music = Music::new(cfg.rhythm.clone(), live, cfg.log.clone(), !cfg.threaded, cfg.replay_dir.clone());
        let worker = if cfg.threaded {
            let (tx, rx_req) = mpsc::channel::<Req>();
            let (tx_rep, rx) = mpsc::channel::<Rep>();
            let dir = cfg.labels_dir.clone();
            std::thread::Builder::new().name("ringbox-pilot".into()).spawn(move || {
                while let Ok(mut req) = rx_req.recv() {
                    while let Ok(newer) = rx_req.try_recv() { req = newer; }   // only the newest snapshot matters
                    let rep = plan::plan(&req);
                    if let Some(d) = &dir { if !rep.label.is_null() { write_label(d, &rep.label); } }
                    if tx_rep.send(rep).is_err() { break; }
                }
            }).ok();
            Some(Worker { tx, rx })
        } else { None };
        Autopilot {
            cfg, music, lights: Lights::default(), plan: None, seeds: vec![], worker, pending: None, next_id: 1,
            last_req: f64::NEG_INFINITY, was_manual: false, preempted: false, last_summary: String::new(), plans: 0,
            keep_labels: false, labels: vec![], rec: vec![], fired: vec![], last_eval: f64::NAN, had_ship: false, last_t: f64::NAN,
            stats: Stats::default(), dv_cum: 0.0, last_thrust: 0.0, near: vec![], pend: vec![], recent_hits: vec![], mem: None,
            counted: vec![], pass_det: Default::default(), passes: vec![], watch: Default::default(), last_dt: 0.0,
        }
    }

    /// RESCUE (step 2) takes the ship: the plan is gone NOW
    pub fn preempt(&mut self) {
        self.preempted = true;
        self.plan = None;
        self.seeds.clear();
    }

    /// a hot reload's old pilot: stop its live-accents reader (the worker thread ends when this is dropped)
    pub fn close(&self) { self.music.close(); }

    pub fn resume(&mut self) {
        self.preempted = false;
        self.last_req = f64::NEG_INFINITY;
    }

    pub fn src(&self) -> &'static str { self.music.src }

    /// the host's music gate (desktop: false while the synthetic clock runs = speech / silence), None = unknown
    pub fn set_music_hint(&mut self, h: Option<bool>) { self.music.hint = h; }

    fn take(&mut self, rep: Rep) {
        if Some(rep.id) != self.pending { return; }
        self.pending = None;
        self.plans += 1;
        self.last_summary = rep.summary.clone();
        if self.keep_labels { self.labels.push(rep.label.clone()); }
        if !self.preempted && !self.was_manual {
            if let Some(p) = rep.plan {           // None = KEEP: the running plan goes on
                self.plan = Some(p);
                self.seeds = rep.seeds;
                let now = self.last_t;
                self.counted.retain(|t| now - t < 30.0);
                for c in &rep.combos {
                    if !self.counted.iter().any(|t| (t - c.t_star).abs() < 0.25) {
                        self.counted.push(c.t_star);
                        self.stats.combos_planned += 1;
                        self.stats.combos_planned_q.push(c.q);
                        self.stats.combos_planned_beats.push(c.beats);
                    }
                }
            }
        }
    }

    /// score the recorded real flight over [last_eval, now - 0.2] (frames resampled to the planning grid)
    fn evaluate(&mut self, now: f64) {
        let t0 = self.last_eval;
        let t1 = now - 0.2;
        if !(t1 - t0 >= 1.0) || self.rec.len() < 4 { return; }
        let fr: Vec<&Frame> = self.rec.iter().filter(|f| f.t >= t0 - 0.05 && f.t <= t1 + 0.05).collect();
        self.last_eval = t1;
        if fr.len() < 4 { return; }
        let names: Vec<String> = fr[0].bodies.iter().map(|b| b.0.clone()).collect();
        if fr.iter().any(|f| f.bodies.len() != names.len() || f.bodies.iter().zip(names.iter()).any(|(b, n)| &b.0 != n)) { return; }
        let n = ((fr[fr.len() - 1].t - fr[0].t) / DT).floor() as usize;
        if n < 3 { return; }
        let ta = fr[0].t;
        let nb = names.len();
        let (mut pos, mut xs, mut fws, mut cdv) = (Vec::with_capacity((n + 1) * nb), vec![], vec![], vec![]);
        let mut j = 0;
        for i in 0..=n {
            let t = ta + i as f64 * DT;
            while j + 2 < fr.len() && fr[j + 1].t < t { j += 1; }
            let (a, b) = (fr[j], fr[(j + 1).min(fr.len() - 1)]);
            let u = if b.t > a.t { ((t - a.t) / (b.t - a.t)).clamp(0.0, 1.0) } else { 0.0 };
            let l = |p: V3, q: V3| add(sc(p, 1.0 - u), sc(q, u));
            for k in 0..nb { pos.push(l(a.bodies[k].1, b.bodies[k].1)); }
            xs.push(l(a.x, b.x));
            fws.push(unit(l(a.fw, b.fw)));
            cdv.push(a.dv * (1.0 - u) + b.dv * u);
        }
        let b0 = &fr[0].bodies;
        let tr = crate::predict::Track {
            n, nb, h: 0.0, vel: vec![[0.0; 3]; pos.len()], pos, r: b0.iter().map(|b| b.2).collect(), m: b0.iter().map(|b| b.3).collect(),
            star: b0.iter().position(|b| b.4).unwrap_or(0), names: names.clone(),
        };
        let evs = crate::events::events(&tr, &xs, &fws, n);
        let hits: Vec<(f64, f64)> = self.fired.iter().filter(|h| h.0 >= ta && h.0 < ta + n as f64 * DT).map(|h| (h.0 - ta, h.1)).collect();
        let (landed, pairs) = crate::events::landed(&evs, &hits);
        let mut near = f64::INFINITY;
        for (i, x) in xs.iter().enumerate() { for k in 0..nb { near = near.min(norm(sub(*x, tr.p(i, k))) - tr.r[k]); } }
        let st = &mut self.stats;
        st.near.push(near);
        st.r_star.push(xs.iter().enumerate().map(|(i, x)| norm(sub(*x, tr.p(i, tr.star)))).sum::<f64>() / xs.len() as f64);
        let nm0 = |k: usize| if k == usize::MAX { String::new() } else { names[k].clone() };
        for e in &evs {
            let i = ((e.t / DT).floor() as usize).min(n);
            st.events.push((ta + e.t, e.kind.name(), e.w, nm0(e.a), cdv[i]));
            if e.kind == ev_mod::Kind::Close && e.a == tr.star { st.sun_passes += 1; }
        }
        // the realized COMBO (the open one carried across spans: its time re-based on this span's start)
        let open = st.real_open.take().map(|o| Open { t: o.t - ta, ..o });
        let cb = ev_mod::combo(&tr, &xs, &cdv, &evs, &hits, &pairs, n, open);
        st.sun_landed += pairs.iter().filter(|(_, e)| evs[*e].kind == ev_mod::Kind::Close && evs[*e].a == tr.star).count();
        st.combo_bonus += cb.bonus;
        for l in &cb.links { st.combos.push((ta + l.t_star, l.t_moon - l.t_star, l.dv, l.q, l.bonus, l.beats)); }
        st.real_open = cb.open.map(|o| Open { t: o.t + ta, ..o });
        st.hits += hits.len();
        st.hits_landed += pairs.len();
        st.landed += landed;
        let nm = |k: usize| if k == usize::MAX { String::new() } else { names[k].clone() };
        for (hi, ei) in pairs {
            let e = &evs[ei];
            *st.kinds.entry(e.kind.name().to_string()).or_insert(0) += 1;
            st.log.push((ta + hits[hi].0, e.kind.name().to_string(), nm(e.a), nm(e.b), e.w, e.d));
        }
        self.fired.retain(|h| h.0 >= ta + n as f64 * DT - 1.0);
        self.rec.retain(|f| f.t >= t1 - 0.5);
    }

    pub fn tick(&mut self, snap: &Snap, song: &Option<(String, f64)>, bpm: f64) -> Out {
        let o = self.tick_inner(snap, song, bpm);
        self.look_memory(snap, &o);
        // the thrust this pad gives the ship until the next frame (the COMBO's delta-v account)
        self.last_thrust = match (&o.pad, &snap.ship) { (Some(p), Some(s)) => norm(pad_thrust(s, p)), _ => 0.0 };
        o
    }

    /// COMBO memory (realized, frame by frame): a CLOSE pass on the star (local minimum of the surface distance inside
    /// its CLOSE range, seen in the cockpit cone) opens it with its closeness weight (+ whether a hit fell in its
    /// +-20 ms: the beat bonus half); the next moon pass, any other star pass, leaving the moons' region or the sanity
    /// cap close it. The planner gets it with the thrust delta-v spent since, so a replan after the sun pass still
    /// scores the moon swing as the combo's second half.
    fn combo_memory(&mut self, snap: &Snap, fired: &[(f64, f64)], flying: bool) {
        let now = snap.t;
        let Some(s) = snap.ship.as_ref().filter(|_| flying) else {
            self.near.clear(); self.pend.clear(); self.mem = None;
            return;
        };
        self.recent_hits.extend(fired.iter().copied());
        self.recent_hits.retain(|h| now - h.0 < 1.0);
        let si = snap.bodies.iter().position(|b| b.star);
        let bodies: Vec<(V3, f64, bool)> = snap.bodies.iter().map(|b| (b.x, b.r, b.star)).collect();
        if self.near.last().map(|f| f.3.len() != bodies.len()).unwrap_or(false) { self.near.clear(); }
        self.near.push((now, s.x, s.fw, bodies));
        if self.near.len() > 3 { self.near.remove(0); }
        if self.near.len() == 3 {
            let (f0, f1, f2) = (&self.near[0], &self.near[1], &self.near[2]);
            for k in 0..f1.3.len() {
                let d = |f: &(f64, V3, V3, Vec<(V3, f64, bool)>)| norm(sub(f.1, f.3[k].0)) - f.3[k].1;
                let (d0, d1, d2) = (d(f0), d(f1), d(f2));
                let r = f1.3[k].1;
                if !(d1 <= d0 && d1 < d2 && d1 < ev_mod::close_range(r)) { continue; }
                let to = sub(f1.3[k].0, f1.1);
                let rho = (r / norm(to).max(r)).min(1.0).asin();
                // TWO JOBS: a star pass counts seen or not (events.rs star_pass_needs_look), a moon pass in the cone
                if (!f1.3[k].2 || ev_mod::star_pass_needs_look()) && angle(f1.2, to) > ev_mod::CONE + rho { continue; }
                let den = d0 - 2.0 * d1 + d2;
                let fr = if den.abs() < 1e-15 { 0.0 } else { (0.5 * (d0 - d2) / den).clamp(-0.5, 0.5) };
                let t = f1.0 + fr * if fr >= 0.0 { f2.0 - f1.0 } else { f1.0 - f0.0 };
                self.pend.push((t, k, ev_mod::close_w(d1, r), f1.3[k].2));
            }
        }
        let mut ready: Vec<(f64, usize, f64, bool)> = self.pend.iter().copied().filter(|p| now >= p.0 + ev_mod::HIT_WIN).collect();
        self.pend.retain(|p| now < p.0 + ev_mod::HIT_WIN);
        ready.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        for (t, _k, w, star) in ready {
            let pts: f64 = self.recent_hits.iter().filter(|h| (h.0 - t).abs() <= ev_mod::HIT_WIN).map(|h| h.1 * w).sum();
            if star {
                // any star pass opens a combo (trajectory first); on a hit = the beat bonus half; a tired star's pass
                // opens a lesser one (FATIGUE: its worth x max(0, m))
                let f = snap.bodies.get(_k).map(|b| mem_fatigue(&self.passes, &b.name, t)).unwrap_or(0.0);
                let w = w * ev_mod::fatigue_mult(f).max(0.0);
                self.mem = Some((ComboMem { t_abs: t, w, beat: pts > 0.0, dv: 0.0 }, self.dv_cum));
            } else if ev_mod::COMBO_MOONS_ONLY {
                self.mem = None;                         // the moon swing completed it: done (no chains)
            }
        }
        if let (Some((m, _)), Some(si)) = (self.mem, si) {
            let st = snap.bodies[si].x;
            let region = snap.bodies.iter().filter(|b| !b.star).map(|b| norm(sub(b.x, st)) + ev_mod::close_range(b.r)).fold(0.0, f64::max);
            if norm(sub(s.x, st)) > region || now - m.t_abs > ev_mod::COMBO_CAP_S { self.mem = None; }
        }
        if let Some((m, dv0)) = &mut self.mem { m.dv = (self.dv_cum - *dv0).max(0.0); }
    }

    /// FATIGUE memory (realized, frame by frame): every body's pass detector on the real flight (seen or not); a pass
    /// joins the memory every replan gets (Req.passes), FATIGUE_KEEP_S long; the stats book what it cost
    fn fatigue_memory(&mut self, snap: &Snap, flying: bool) {
        let now = snap.t;
        self.passes.retain(|p| now - p.0 < ev_mod::FATIGUE_KEEP_S);
        let Some(s) = snap.ship.as_ref().filter(|_| flying) else { self.pass_det.clear(); return; };
        for b in &snap.bodies {
            let det = self.pass_det.entry(b.name.clone()).or_default();
            if let Some((t, w)) = det.step(now, sub(s.x, b.x), b.r) {
                let f = mem_fatigue(&self.passes, &b.name, t);
                let m = ev_mod::fatigue_mult(f);
                let st = &mut self.stats;
                *st.fat_passes.entry(b.name.clone()).or_insert(0) += 1;
                st.fat_cost += ev_mod::FATIGUE_W * w.min(1.0) * (-m).max(0.0);
                st.fat_max = st.fat_max.max(f);
                st.fat_log.push((t, b.name.clone(), w, f, m));
                self.passes.push((t, b.name.clone(), w));
            }
        }
    }

    /// TWO JOBS (realized, frame by frame while the pilot flies): every look target's framing with the REAL nose ->
    /// the watching-fatigue memory (Req.watch, kept across replans) + the look stats; the nose on the sun
    fn look_memory(&mut self, snap: &Snap, o: &Out) {
        let dt = self.last_dt;
        let flying = !snap.manual && !self.preempted && snap.ship.is_some();
        let Some(s) = snap.ship.as_ref().filter(|_| flying) else { return };
        if dt <= 0.0 { return; }
        let tr = crate::predict::predict(snap, 0);
        let wv: Vec<(String, f64)> = self.watch.iter().map(|(k, v)| (k.clone(), *v)).collect();
        let lk = crate::look::build(snap, &tr, &wv);
        let (x, fw) = (s.x, s.fw);
        let st = &mut self.stats.look;
        st.s += dt;
        let (mut best, mut bid) = (0.0f64, String::new());
        let (mut r1, mut r1c, mut r1f, mut r2, mut r2c, mut r2f) = (false, false, false, false, false, false);
        let mut seen: std::collections::BTreeMap<String, f64> = Default::default();
        for tg in &lk.tg {
            if !tg.on_at(0) { continue; }
            let (q, c) = crate::look::frame(tg, &tr, 0, x, fw);
            let v = q * crate::look::watched_val(tg.val, tg.w0);
            if v > best { best = v; bid = tg.id.clone(); }
            let e = seen.entry(tg.id.clone()).or_insert(0.0);
            *e = e.max(c);
            let cone = in_cone(tg, &tr, x, fw);
            match tg.rank {
                crate::look::Rank::Team => { r1 = true; r1c |= cone; r1f |= q >= 0.25; }
                crate::look::Rank::Event => { r2 = true; r2c |= cone; r2f |= q >= 0.25; }
                _ => {}
            }
        }
        st.l_sum += dt * (crate::look::LOOK_LO + (crate::look::LOOK_HI - crate::look::LOOK_LO) * (best * crate::look::glare(&tr, 0, x, fw)).min(1.0));
        if r1 { st.r1_s += dt; } if r1c { st.r1_cone_s += dt; } if r1f { st.r1_frame_s += dt; }
        if r2 { st.r2_s += dt; } if r2c { st.r2_cone_s += dt; } if r2f { st.r2_frame_s += dt; }
        if !bid.is_empty() { *st.best.entry(bid).or_insert(0.0) += dt; }
        // the watch memory: every identity seen now steps with its centre term, the others recover
        let ids: Vec<String> = self.watch.keys().cloned().chain(seen.keys().cloned()).collect();
        for id in ids {
            let c = seen.get(&id).copied().unwrap_or(0.0);
            let w = crate::look::watch_step(self.watch.get(&id).copied().unwrap_or(0.0), c, dt);
            st.watch_max = st.watch_max.max(w);
            if w <= 0.0 && c <= 0.0 { self.watch.remove(&id); } else { self.watch.insert(id, w); }
        }
        // the nose on the sun (the sun in the cockpit cone), and outside big burns
        if let Some(sun) = snap.bodies.iter().find(|b| b.star) {
            st.speed.push(norm(sub(s.v, sun.v)));
            let to = sub(sun.x, x);
            let rho = (sun.r / norm(to).max(sun.r)).min(1.0).asin();
            let on_sun = angle(fw, to) <= ev_mod::CONE + rho;
            let aim_sun = angle(fw, to) <= 10f64.to_radians() + rho;
            // the body nearest the view centre (angle minus its angular radius) is the sun
            let off = |b: &crate::snap::Body| { let t = sub(b.x, x); angle(fw, t) - (b.r / norm(t).max(b.r)).min(1.0).asin() };
            let front = aim_sun && snap.bodies.iter().filter(|b| !b.star).all(|b| off(b) > off(sun));
            let big = o.pad.map(|p| norm(pad_thrust(s, &p)) >= 0.75 || s.now < s.boost_until || (p.lb && s.now - s.boost_t > BOOST_COOL)).unwrap_or(false);
            if on_sun { st.sun_cone_s += dt; }
            if aim_sun { st.sun_aim_s += dt; }
            if front { st.sun_front_s += dt; }
            if !big { st.noburn_s += dt; if on_sun { st.sun_cone_noburn_s += dt; } if aim_sun { st.sun_aim_noburn_s += dt; } if front { st.sun_front_noburn_s += dt; } }
        }
    }

    fn tick_inner(&mut self, snap: &Snap, song: &Option<(String, f64)>, bpm: f64) -> Out {
        let now = snap.t;
        let (up, fired) = self.music.tick(song, bpm, now, H_S);
        // the realized show (only while the pilot flies: the manual cockpit and wrecks cut the record)
        let flying = !snap.manual && !self.preempted && snap.ship.is_some();
        self.last_dt = if self.last_t.is_nan() { 0.0 } else { (now - self.last_t).clamp(0.0, 0.25) };
        if !self.last_t.is_nan() {
            let dt = (now - self.last_t).clamp(0.0, 0.25);
            if flying { self.dv_cum += self.last_thrust * dt * snap.su_per_s; }
            if flying { self.stats.flown_s += dt; } else if snap.manual { self.stats.manual_s += dt; }
        }
        self.last_t = now;
        if self.had_ship && snap.ship.is_none() && !snap.manual { self.stats.wrecks += 1; }
        self.had_ship = snap.ship.is_some();
        if flying {
            let s = snap.ship.as_ref().unwrap();
            if self.last_eval.is_nan() { self.last_eval = now; }
            self.fired.extend(fired.iter().copied());
            self.rec.push(Frame { t: now, x: s.x, fw: s.fw, dv: self.dv_cum, bodies: snap.bodies.iter().map(|b| (b.name.clone(), b.x, b.r, b.m, b.star)).collect() });
            if now - self.last_eval >= 3.0 { self.evaluate(now); }
        } else if !self.rec.is_empty() {
            self.evaluate(now + 0.2);
            self.rec.clear();
            self.last_eval = f64::NAN;
            self.stats.real_open = None;
        }
        self.fatigue_memory(snap, flying);
        self.combo_memory(snap, &fired, flying);
        let lights = self.lights.update(now, &fired, snap.ship.as_ref().map(|s| s.x), snap.star_mode);
        if let Some(wk) = &self.worker {
            let mut got = vec![];
            while let Ok(r) = wk.rx.try_recv() { got.push(r); }
            for r in got { self.take(r); }
        }
        if snap.manual {
            if !self.was_manual { (self.cfg.log)("autopilot: manual cockpit -- the pilot is off"); }
            self.was_manual = true;
            self.plan = None;
            self.seeds.clear();
            return Out { pad: None, lights, plan_age: -1.0 };
        }
        if self.preempted {
            return Out { pad: None, lights, plan_age: -1.0 };
        }
        let back = self.was_manual;
        if back {
            (self.cfg.log)("autopilot: back from the cockpit -- replanning from here");
            self.was_manual = false;
            self.last_req = f64::NEG_INFINITY;
        }
        let Some(ship) = &snap.ship else {
            self.plan = None;
            return Out { pad: Some(Pad::default()), lights, plan_age: -1.0 };   // zero pad: player_step rebuilds the ship
        };
        if self.pending.is_none() && (self.plan.is_none() || now - self.last_req >= self.cfg.replan_s) {
            let hits: Vec<(f64, f64)> = up.iter().map(|(t, w)| (t - now, *w)).filter(|(t, _)| *t > 0.0 && *t < H_S).collect();
            let req = Req { id: self.next_id, snap: snap.clone(), hits, src: self.music.src, seeds: self.seeds.clone(), budget: self.cfg.budget,
                            keep: self.plan.clone(), combo: self.mem.map(|m| m.0), passes: self.passes.clone(),
                            watch: self.watch.iter().map(|(k, v)| (k.clone(), *v)).collect() };
            self.pending = Some(self.next_id);
            self.next_id += 1;
            self.last_req = now;
            match &self.worker {
                Some(wk) => { let _ = wk.tx.send(req); }
                None => {
                    let rep = plan::plan(&req);
                    if let Some(d) = &self.cfg.labels_dir { if !rep.label.is_null() { write_label(d, &rep.label); } }
                    self.take(rep);
                }
            }
        }
        let Some(p) = &self.plan else { return Out { pad: Some(Pad::default()), lights, plan_age: -1.0 } };
        let f = (now - p.t0) / DT;
        if f < 0.0 || f >= (p.af.len() - 1) as f64 {
            self.plan = None;
            return Out { pad: Some(Pad::default()), lights, plan_age: -1.0 };
        }
        let i = f.floor() as usize;
        let u = f - i as f64;
        let lerp = |a: V3, b: V3| add(sc(a, 1.0 - u), sc(b, u));
        let xr = lerp(p.xs[i], p.xs[i + 1]);
        let vr = lerp(p.vs[i], p.vs[i + 1]);
        let af = p.af[i];
        let aim = Aim::Dir(unit(lerp(p.aim[i], p.aim[(i + 1).min(p.aim.len() - 1)])));
        let (wf, alf) = if plan::nose_ff_on() { aim_rates(&p.aim, i) } else { ([0.0; 3], [0.0; 3]) };
        let pad = track_ff(ship, xr, vr, af, aim, wf, alf, DT);
        if nose_dbg() {
            if let Some(st) = snap.bodies.iter().find(|b| b.star) {
                let to = sub(st.x, ship.x);
                let a = unit(lerp(p.aim[i], p.aim[(i + 1).min(p.aim.len() - 1)]));
                eprintln!("NOSEDBG t {:.3} d {:.3} aim-sun {:.1} fw-sun {:.1} fw-aim {:.1} |om| {:.2} rt {:.2} lt {:.2}", now, norm(to) - st.r,
                          angle(a, to).to_degrees(), angle(ship.fw, to).to_degrees(), angle(ship.fw, a).to_degrees(), norm(ship.om), pad.rt, pad.lt);
            }
        }
        Out { pad: Some(pad), lights, plan_age: now - p.t0 }
    }
}
